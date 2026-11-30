"""Guarded Classroom server.

    uvicorn server.main:app --host 0.0.0.0 --port 8000

Endpoints
  GET  /                      classroom screen (3D teacher + whiteboard)
  GET  /console               teacher console
  GET  /api/lessons           approved lessons
  POST /api/stop              hardware stop button hook (freezes the class)
  GET  /api/audit/verify      checks the audit hash chain
  WS   /ws/classroom          classroom screen events (JSON) + optional PCM audio (binary)
  WS   /ws/console            teacher console events
"""
import asyncio
import json
import os
from pathlib import Path
from typing import Optional, Set

import yaml
from fastapi import FastAPI, WebSocket, WebSocketDisconnect
from fastapi.responses import FileResponse, JSONResponse
from fastapi.middleware.gzip import GZipMiddleware
from fastapi.staticfiles import StaticFiles

from .agents.dialogue import make_offline_answerer
from .agents.lesson import Lesson, list_lessons
from .agents.llm import LLMClient
from .control.audit import AuditLog, verify_chain
from .control.policy import PolicyConfig
from .knowledge.corpus import Corpus
from .session import ClassSession

ROOT = Path(__file__).resolve().parent.parent
CFG = yaml.safe_load((ROOT / os.getenv("GC_CONFIG", "config.yaml")).read_text(encoding="utf-8"))

app = FastAPI(title="Guarded Classroom")
app.add_middleware(GZipMiddleware, minimum_size=2048)     # teacher GLBs shrink by about half
app.mount("/web", StaticFiles(directory=ROOT / "web"), name="web")

audit = AuditLog(str(ROOT / CFG["audit"]["path"]))
corpus = Corpus(str(ROOT / "curriculum"), audit)


class Hub:
    """One active class per server process (one classroom screen + any number of consoles)."""

    def __init__(self):
        self.classroom: Optional[WebSocket] = None
        self.consoles: Set[WebSocket] = set()
        self.session: Optional[ClassSession] = None
        self.speech = None

    async def send_class(self, msg):
        if msg.get("type") == "speak" and self.speech is not None:
            tts = await asyncio.to_thread(self.speech.synth, msg["text"])
            if tts:
                msg = dict(msg, **tts)
        if self.classroom is not None:
            try:
                await self.classroom.send_text(json.dumps(msg))
            except Exception:
                pass

    async def send_console(self, msg):
        dead = []
        for ws in list(self.consoles):
            try:
                await ws.send_text(json.dumps(msg))
            except Exception:
                dead.append(ws)
        for ws in dead:
            self.consoles.discard(ws)

    def new_session(self, lesson_file: str) -> ClassSession:
        lesson = Lesson.load(str(ROOT / "curriculum" / "lessons" / lesson_file))
        llm_cfg = CFG["llm"]
        llm = LLMClient(llm_cfg.get("provider", "offline"), llm_cfg.get("model", ""),
                        temperature=llm_cfg.get("temperature", 0.3),
                        offline_answerer=make_offline_answerer(lesson, corpus))
        ctl = CFG["control"]
        self.session = ClassSession(
            lesson, corpus, llm, audit, self.send_class, self.send_console,
            barge_timeout_s=CFG["speech"].get("barge_timeout_s", 6.0),
            policy=PolicyConfig(ctl.get("min_grounding", 0.45), ctl.get("min_on_objective", 0.10)),
            confusion_threshold=ctl.get("confusion_threshold", 0.8))
        if CFG["speech"]["mode"] == "server":
            from .speech.server_speech import ServerSpeech
            self.speech = ServerSpeech(self.session.on_barge_in, self.session.on_utterance,
                                       CFG["speech"].get("asr_model", "small.en"), CFG["speech"].get("tts_voice"))
        return self.session


hub = Hub()
audit.subscribe(lambda rec: asyncio.get_event_loop().create_task(hub.send_console({"type": "audit", "record": rec}))
                if hub.consoles else None)


@app.get("/")
async def index():
    return FileResponse(ROOT / "web" / "index.html")


@app.get("/console")
async def console_page():
    return FileResponse(ROOT / "web" / "console.html")


@app.get("/api/config")
async def public_config():
    return {"speech_mode": CFG["speech"]["mode"], "echo_guard": CFG["speech"].get("echo_guard", True),
            "vad": CFG["speech"].get("browser_vad", {}), "llm_provider": CFG["llm"]["provider"]}


@app.get("/api/lessons")
async def lessons():
    return list_lessons(str(ROOT / "curriculum" / "lessons"))


@app.post("/api/stop")
async def hardware_stop():
    if hub.session:
        await hub.session.teacher("stop")
    return {"ok": True}


@app.get("/api/audit/verify")
async def audit_verify():
    ok, line = verify_chain(str(ROOT / CFG["audit"]["path"]))
    return {"ok": ok, "first_break_line": line, "quarantined_notes": len(corpus.quarantined)}


@app.get("/api/audit/tail")
async def audit_tail(n: int = 50):
    return JSONResponse(audit.tail(n))


@app.websocket("/ws/classroom")
async def ws_classroom(ws: WebSocket):
    await ws.accept()
    hub.classroom = ws
    try:
        while True:
            msg = await ws.receive()
            if msg.get("bytes") is not None:
                if hub.speech is not None:
                    await hub.speech.feed(msg["bytes"])
                continue
            if msg.get("text") is None:
                if msg.get("type") == "websocket.disconnect":
                    break
                continue
            data = json.loads(msg["text"])
            t = data.get("type")
            s = hub.session
            if t == "start":
                s = hub.new_session(data.get("lesson", CFG["classroom"]["default_lesson"]))
                s.log("teacher", "teacher.selected", {"teacher": data.get("teacher", "")})
                await hub.send_console({"type": "session", "id": s.id, "lesson": s.lesson.title,
                                        "teacher": data.get("teacher", "")})
                asyncio.create_task(s.start())
            elif s is None:
                continue
            elif t == "speech_done":
                asyncio.create_task(s.on_speech_done(int(data["id"])))
            elif t == "barge_in":
                asyncio.create_task(s.on_barge_in())
            elif t == "utterance" and data.get("final", True):
                asyncio.create_task(s.on_utterance(data.get("text", "")))
            elif t == "lost":
                asyncio.create_task(s.on_lost_button())
    except WebSocketDisconnect:
        pass
    finally:
        if hub.classroom is ws:
            hub.classroom = None


@app.websocket("/ws/console")
async def ws_console(ws: WebSocket):
    await ws.accept()
    hub.consoles.add(ws)
    if hub.session:
        await ws.send_text(json.dumps({"type": "session", "id": hub.session.id, "lesson": hub.session.lesson.title}))
        await ws.send_text(json.dumps({"type": "state", "state": hub.session.state.value}))
    try:
        while True:
            data = json.loads(await ws.receive_text())
            if hub.session:
                await hub.session.teacher(data.get("type", ""), data.get("hold_id", ""), data.get("text", ""))
    except WebSocketDisconnect:
        hub.consoles.discard(ws)
