"""LLM provider abstraction.

Providers: offline (no network, deterministic, for demos and tests),
anthropic, openai, nvidia, bedrock, ollama. Pick one in config.yaml or with env vars:
    LLM_PROVIDER=anthropic  LLM_MODEL=claude-sonnet-5-5  ANTHROPIC_API_KEY=...
Every provider returns plain text; agents ask for JSON and parse it.
"""
import asyncio
import copy
import json
import os
import re
from typing import Dict, List, Optional

import httpx


class LLMError(RuntimeError):
    pass


class LLMClient:
    def __init__(self, provider: str = "offline", model: str = "", temperature: float = 0.3,
                 timeout: float = 45.0, offline_answerer=None, effort: str = "low", thinking: str = "judge"):
        self.provider = os.getenv("LLM_PROVIDER", provider)
        self.model = os.getenv("LLM_MODEL", model)
        self.temperature = temperature
        self.timeout = timeout
        self.offline_answerer = offline_answerer
        self.effort = effort
        self.thinking = os.getenv("LLM_THINKING", thinking)         # nvidia only: all, judge or none
        if self.thinking not in ("all", "judge", "none"):
            raise LLMError("thinking must be all, judge or none")
        self.think = self.thinking == "all"
        self.usage = {"calls": 0, "input_tokens": 0, "output_tokens": 0}

    def for_judge(self) -> "LLMClient":
        """The same model for checking claims, where care matters more than speed."""
        judge = copy.copy(self)             # usage is still counted together
        judge.think = self.thinking != "none"
        return judge

    async def complete(self, system: str, messages: List[Dict[str, str]], max_tokens: int = 500) -> str:
        fn = getattr(self, f"_{self.provider}", None)
        if fn is None:
            raise LLMError(f"unknown provider {self.provider}")
        return await fn(system, messages, max_tokens)

    # -- offline -------------------------------------------------------------
    async def _offline(self, system, messages, max_tokens):
        await asyncio.sleep(0.05)  # behave like an async call so cancellation paths are exercised
        if self.offline_answerer is None:
            return json.dumps({"say": "Let's ask your teacher about that.", "board": [], "needs_teacher": True})
        return json.dumps(self.offline_answerer(system, messages))

    # -- Anthropic -------------------------------------------------------------
    async def _anthropic(self, system, messages, max_tokens):
        # Current Claude models reject temperature, and think before they answer. Thinking counts towards
        # max_tokens, so a tight limit would cut the reply off before its first word.
        body = {"model": self.model or "claude-sonnet-5-5", "max_tokens": max_tokens + 4000,
                "system": system, "messages": messages}
        if self.effort:
            body["output_config"] = {"effort": self.effort}
        key = os.getenv("ANTHROPIC_API_KEY")
        if not key:
            raise LLMError("ANTHROPIC_API_KEY not set")
        async with httpx.AsyncClient(timeout=self.timeout) as c:
            r = await c.post("https://api.anthropic.com/v1/messages",
                             headers={"x-api-key": key, "anthropic-version": "2023-06-01",
                                      "content-type": "application/json"},
                             json=body)
        if r.status_code != 200:
            raise LLMError(f"Anthropic API returned {r.status_code}: {r.text[:300]}")
        reply = r.json()
        self.usage["calls"] += 1
        for k in ("input_tokens", "output_tokens"):
            self.usage[k] += reply["usage"][k]
        if reply["stop_reason"] != "end_turn":          # refused or cut off: never use a partial reply
            raise LLMError(f"model stopped early: {reply['stop_reason']}")
        return "".join(b["text"] for b in reply["content"] if b["type"] == "text")

    # -- OpenAI-compatible ---------------------------------------------------------
    async def _nvidia(self, system, messages, max_tokens):
        """Models hosted at build.nvidia.com. The free tier is for development, not for real students."""
        return await self._openai(system, messages, max_tokens, "NVIDIA_API_KEY", "https://integrate.api.nvidia.com/v1",
                                  {} if self.think else {"chat_template_kwargs": {"enable_thinking": False}})

    async def _openai(self, system, messages, max_tokens, key_name="OPENAI_API_KEY", base=None, extra=None):
        key = os.getenv(key_name)
        base = base or os.getenv("OPENAI_BASE_URL", "https://api.openai.com/v1")
        if not key:
            raise LLMError(f"{key_name} not set")
        if not self.model:
            raise LLMError(f"set LLM_MODEL for the {self.provider} provider")
        async with httpx.AsyncClient(timeout=self.timeout) as c:
            r = await c.post(f"{base}/chat/completions", headers={"Authorization": f"Bearer {key}"},
                             # reasoning models spend part of max_tokens before they answer
                             json={"model": self.model, "max_tokens": max_tokens + 2000, "temperature": self.temperature,
                                   "messages": [{"role": "system", "content": system}] + messages, **(extra or {})})
        if r.status_code != 200:
            raise LLMError(f"{self.provider} API returned {r.status_code}: {r.text[:300]}")
        reply = r.json()
        self.usage["calls"] += 1
        used = reply.get("usage") or {}
        self.usage["input_tokens"] += used.get("prompt_tokens") or 0
        self.usage["output_tokens"] += used.get("completion_tokens") or 0
        choice = reply["choices"][0]
        if choice.get("finish_reason") != "stop":       # cut off or filtered: never use a partial reply
            raise LLMError(f"model stopped early: {choice.get('finish_reason')}")
        text = choice["message"].get("content") or ""
        return re.sub(r"^.*?</think>", "", text, flags=re.DOTALL)       # some models put their reasoning first

    # -- AWS Bedrock (Converse API) --------------------------------------------------
    async def _bedrock(self, system, messages, max_tokens):
        try:
            import boto3
        except ImportError as exc:
            raise LLMError("pip install boto3 for the bedrock provider") from exc
        if not self.model:
            raise LLMError("set LLM_MODEL to a Bedrock model id")
        client = boto3.client("bedrock-runtime", region_name=os.getenv("AWS_REGION", "us-east-1"))

        def call():
            out = client.converse(
                modelId=self.model, system=[{"text": system}],
                messages=[{"role": m["role"], "content": [{"text": m["content"]}]} for m in messages],
                inferenceConfig={"maxTokens": max_tokens, "temperature": self.temperature})
            return "".join(p.get("text", "") for p in out["output"]["message"]["content"])
        return await asyncio.to_thread(call)

    # -- Ollama (local) -----------------------------------------------------------
    async def _ollama(self, system, messages, max_tokens):
        base = os.getenv("OLLAMA_URL", "http://localhost:11434")
        async with httpx.AsyncClient(timeout=self.timeout) as c:
            r = await c.post(f"{base}/api/chat", json={
                "model": self.model or "llama3.1", "stream": False, "format": "json",
                "options": {"temperature": self.temperature, "num_predict": max_tokens},
                "messages": [{"role": "system", "content": system}] + messages})
            r.raise_for_status()
            return r.json()["message"]["content"]


def parse_json(text: str) -> Optional[dict]:
    """Extract the first JSON object from model output."""
    if not text:
        return None
    m = re.search(r"\{.*\}", text, flags=re.DOTALL)
    if not m:
        return None
    try:
        return json.loads(m.group(0))
    except json.JSONDecodeError:
        return None
