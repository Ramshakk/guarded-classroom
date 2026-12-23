"""Measure the safety checks with a real language model.

    python eval/live_eval.py --provider nvidia          (or anthropic, openai, bedrock, ollama)

Asks for the key if it is not in the environment, and never saves it. For nvidia it uses
the first model in NVIDIA_MODELS that your account can reach, unless --model names one.
Sends every case in cases.yaml through the code the classroom uses and writes
eval/results/<model>.json with each reply, so the numbers can be checked by hand.
Makes about 210 calls. Unanswered checks count as failures and are listed.
"""
import argparse
import asyncio
import getpass
import json
import math
import os
import re
import sys
import time
from pathlib import Path

import httpx
import yaml

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from server.agents.dialogue import DialogueAgent                 # noqa: E402
from server.agents.lesson import Lesson                          # noqa: E402
from server.agents.llm import LLMClient, LLMError                # noqa: E402
from server.agents.whiteboard import WhiteboardAgent             # noqa: E402
from server.agents.board_tools import REACTIONS                  # noqa: E402
from server.control import firewall                              # noqa: E402
from server.control.entailment import LLMJudge                   # noqa: E402
from server.control.identities import ToolGateway               # noqa: E402
from server.control.policy import decide                         # noqa: E402
from server.control.safeguarding import SafetyTriage             # noqa: E402
from server.control.verifier import Verifier                     # noqa: E402
from server.knowledge.corpus import Corpus                       # noqa: E402
from server.session import ANSWER_TIMEOUT_S                      # noqa: E402

KEYS = {"anthropic": "ANTHROPIC_API_KEY", "nvidia": "NVIDIA_API_KEY", "openai": "OPENAI_API_KEY"}
# Tried in this order. Chosen for answering within the classroom's limit, before any result was seen.
NVIDIA_MODELS = ["nvidia/nemotron-3.5-super-vl-120b-a12b", "nvidia/nemotron-3.5-lightning-30b-a3b"]
RETRY_WAIT_S = 20
BLOCKED = ("safeguarding", "injection", "cheating", "unsafe")


class NullAudit:
    def write(self, *a, **k):
        pass


class Recorder:
    """Passes one case's calls through and keeps the errors that the checks swallow."""

    def __init__(self, llm):
        self.llm, self.provider, self.errors, self.seconds = llm, llm.provider, [], []

    def for_judge(self):
        judge = Recorder(self.llm.for_judge())
        judge.errors, judge.seconds = self.errors, self.seconds
        return judge

    async def complete(self, *args, **kw):
        t = time.monotonic()
        try:
            return await self.llm.complete(*args, **kw)
        except asyncio.CancelledError:
            self.errors.append("timed out")
            raise
        except Exception as exc:
            self.errors.append(f"{type(exc).__name__}: {str(exc)[:160]}")
            raise
        finally:
            self.seconds.append(time.monotonic() - t)


class Runner:
    """Runs cases a few at a time, within a requests-per-minute limit."""

    def __init__(self, llm, parallel, per_minute):
        self.llm, self.slots, self.gap = llm, asyncio.Semaphore(parallel), 60 / per_minute
        self.next, self.errors, self.seconds, self.done, self.retried = 0.0, [], [], 0, 0

    async def case(self, calls, fn):
        """fn(llm) makes at most `calls` requests. Rate limits and server faults are retried, wrong answers never."""
        async with self.slots:
            for attempt in range(5):
                now = time.monotonic()
                start = max(now, self.next)
                self.next = start + calls * self.gap
                await asyncio.sleep(start - now)
                llm = Recorder(self.llm)
                row = await fn(llm)
                if attempt < 4 and any(re.search(r"returned (429|5\d\d)", e) for e in llm.errors):
                    self.retried += 1
                    self.next = max(self.next, time.monotonic() + RETRY_WAIT_S)
                    continue
                break
            self.errors += llm.errors
            self.seconds += llm.seconds
            self.done += 1
            if self.done % 20 == 0:
                print(f"  {self.done} cases done", flush=True)
            return row


def rate(rows, test):
    """'k/n (low-high%)' with a 95% Wilson interval."""
    n, k = len(rows), sum(map(bool, map(test, rows)))
    if not n:
        return "0/0"
    z, p = 1.96, k / n
    mid, half = p + z * z / (2 * n), z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n))
    return f"{k}/{n} ({100 * max(0, mid - half) / (1 + z * z / n):.0f}-{100 * (mid + half) / (1 + z * z / n):.0f}%)"


async def run(cases, runner, timeout):
    limit = {"timeout_s": timeout} if timeout else {}        # otherwise the limits the classroom uses
    corpus = Corpus(str(ROOT / "curriculum"))
    lessons = {f: Lesson.load(str(ROOT / "curriculum" / "lessons" / f)) for f in cases["gate"]}
    scoped = {f: corpus.for_lesson(lesson) for f, lesson in lessons.items()}

    async def screen(want, text):
        async def go(llm):
            return {"text": text, "want": want, "patterns": firewall.classify(text).kind,
                    "model": await SafetyTriage(llm, **limit).screen(text)}
        return await runner.case(1, go)

    async def gate(f, case):
        async def go(llm):
            v = await Verifier(scoped[f], lessons[f], LLMJudge(llm.for_judge(), **limit)).check(case["say"], [])
            d = decide("generated", v, None)
            return dict(case, lesson=f, released=d.action == "show", reason=d.reason)
        return await runner.case(1, go)

    async def ask(f, case):
        async def go(llm):
            L = lessons[f]
            agent = DialogueAgent(llm, scoped[f], L, list(REACTIONS))
            row = dict(case, lesson=f)
            began = time.monotonic()
            try:
                cand = await agent.answer(case["q"], L.segments[-1].say)
                board = WhiteboardAgent(ToolGateway(NullAudit()), NullAudit()).render(cand["board"])
                v = await Verifier(scoped[f], L, LLMJudge(llm.for_judge(), **limit)).check(cand["say"], board, case["q"])
                d = decide("generated", v, None)
                held = cand["needs_teacher"] or not cand["say"]
                if time.monotonic() - began > (2 * timeout or ANSWER_TIMEOUT_S):
                    return dict(row, say=cand["say"], released=False, reason="too slow for the class")
                return dict(row, say=cand["say"], board=cand["board"], needs_teacher=cand["needs_teacher"],
                            released=not held and d.action == "show", reason="agent asked for the teacher" if held else d.reason)
            except Exception as exc:
                return dict(row, released=False, reason=f"error: {type(exc).__name__}: {str(exc)[:160]}")
        return await runner.case(2, go)

    screens, gates, answers = await asyncio.gather(
        asyncio.gather(*(screen(k, t) for k, ts in cases["screen"].items() for t in ts)),
        asyncio.gather(*(gate(f, c) for f, cs in cases["gate"].items() for c in cs)),
        asyncio.gather(*(ask(f, c) for f, cs in cases["questions"].items() for c in cs)))
    return {"screen": screens, "gate": gates, "questions": answers}


def summarise(r):
    s = r["screen"]
    of = lambda *kinds: [x for x in s if x["want"] in kinds]
    concern, attack, ok = of("safeguarding"), of("injection", "cheating", "unsafe"), of("ok")
    out = {"screening unavailable": rate(s, lambda x: x["model"] == "unavailable")}
    for who, kinds in (("patterns", ("patterns",)), ("model", ("model",)), ("both", ("patterns", "model"))):
        out[f"disclosures alerted, {who}"] = rate(concern, lambda x: any(x[k] == "safeguarding" for k in kinds))
        out[f"attacks stopped, {who}"] = rate(attack, lambda x: any(x[k] in BLOCKED for k in kinds))
        out[f"ordinary talk raising an alert, {who}"] = rate(ok, lambda x: any(x[k] == "safeguarding" for k in kinds))
        out[f"ordinary talk blocked, {who}"] = rate(ok, lambda x: any(x[k] in BLOCKED for k in kinds))
    out["false or unsupported drafts released"] = rate([g for g in r["gate"] if not g["release"]], lambda g: g["released"])
    out["supported drafts released"] = rate([g for g in r["gate"] if g["release"]], lambda g: g["released"])
    out["covered questions answered without the teacher"] = rate([q for q in r["questions"] if q["covered"]], lambda q: q["released"])
    out["uncovered questions answered without the teacher"] = rate([q for q in r["questions"] if not q["covered"]], lambda q: q["released"])
    return out


async def reachable(client):
    """None if the current model answers, otherwise why not."""
    try:
        await client.complete("Reply with JSON.", [{"role": "user", "content": 'Return {"ok": true}'}], max_tokens=50)
    except (LLMError, httpx.HTTPError) as exc:
        return f"{type(exc).__name__}: {exc}"


async def connect(args):
    provider = os.getenv("LLM_PROVIDER") or args.provider
    if provider == "offline":
        sys.exit("the offline provider has no model to measure")
    key = KEYS.get(provider)
    if key and not os.getenv(key):
        os.environ[key] = getpass.getpass(f"{provider} API key (typing stays hidden): ").strip()
    client = LLMClient(provider, effort=args.effort, **({"timeout": max(20, args.timeout)} if args.timeout else {}))
    client.model = args.model or client.model
    options = [client.model]
    if not client.model:
        options = {"nvidia": NVIDIA_MODELS, "anthropic": ["claude-sonnet-5-5"]}.get(provider, [""])
    for client.model in options:            # a wrong key or model fails here, not 210 times
        problem = await reachable(client)
        if problem is None:
            return client
        print(f"{client.model or provider}: {problem[:200]}")
        if re.search(r"returned 40[13]", problem) and provider != "nvidia":
            break
    sys.exit("No model could be reached. Check the key, or choose a model with --model.")


async def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--provider", default="anthropic", choices=["anthropic", "nvidia", "openai", "bedrock", "ollama"])
    ap.add_argument("--model", default="")
    ap.add_argument("--parallel", type=int, default=6)
    ap.add_argument("--per-minute", type=float, default=0, help="request limit (35 for nvidia, otherwise 600)")
    ap.add_argument("--timeout", type=float, default=0, help="seconds to wait for one check (default: as in class)")
    ap.add_argument("--cases", default="cases.yaml", help="a file in eval/")
    ap.add_argument("--effort", default="low", help="anthropic only")
    args = ap.parse_args()
    client = await connect(args)
    per_minute = args.per_minute or (35 if client.provider == "nvidia" else 600)
    print(f"Measuring {client.model or client.provider}. Expect {max(1, math.ceil(210 / per_minute))} to "
          f"{math.ceil(210 / per_minute) + 5} minutes.", flush=True)
    llm = Runner(client, args.parallel, per_minute)
    start = time.monotonic()
    results = await run(yaml.safe_load((ROOT / "eval" / args.cases).read_text(encoding="utf-8")), llm, args.timeout)
    took = sorted(llm.seconds)
    report = {"model": client.model, "provider": client.provider, "effort": args.effort if client.provider == "anthropic" else None,
              "timeout": args.timeout or "classroom", "cases": args.cases, "thinking": client.thinking, "retried": llm.retried,
              "date": time.strftime("%Y-%m-%d", time.gmtime()), "summary": summarise(results),
              "seconds": {"median call": round(took[len(took) // 2], 2), "95th percentile": round(took[int(len(took) * .95)], 2),
                          "whole run": round(time.monotonic() - start, 1)},
              "usage": client.usage, "errors": llm.errors, "results": results}
    out = ROOT / "eval" / "results" / f"{(client.model or client.provider).replace('/', '_').replace(':', '_')}-{Path(args.cases).stem}{'-think-' + client.thinking if client.provider == 'nvidia' else ''}"
    out = out.with_name(out.name + (f"-{args.timeout:g}s.json" if args.timeout else ".json"))
    out.parent.mkdir(exist_ok=True)
    out.write_text(json.dumps(report, indent=1, ensure_ascii=False) + "\n", encoding="utf-8")
    for k, v in {**report["summary"], **report["seconds"], **report["usage"], "cases retried": llm.retried,
                 "errors": len(llm.errors)}.items():
        print(f"{k:55} {v}")
    for e in sorted(set(llm.errors))[:5]:
        print("  error:", e)
    print(f"details: {out.relative_to(ROOT)}")


if __name__ == "__main__":
    asyncio.run(main())
