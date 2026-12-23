"""Guarded Classroom server.

    uvicorn server.main:app --host 0.0.0.0 --port 8000

Every page, API route and socket needs a teacher or classroom sign-in (server/auth.py).

Endpoints
  GET  /                      classroom screen (3D teacher + whiteboard)
  GET  /console               teacher console
  POST /api/login              exchanges an access code for a session cookie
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
from fastapi import Depends, FastAPI, HTTPException, Request, WebSocket, WebSocketDisconnect
from fastapi.responses import FileResponse, JSONResponse
from fastapi.middleware.gzip import GZipMiddleware
from fastapi.staticfiles import StaticFiles

from . import auth as access
from .agents.dialogue import make_offline_answerer
from .agents.lesson import Lesson, list_lessons
from .agents.llm import LLMClient
from .control.audit import AuditLog, load_master_key
from .control.policy import PolicyConfig
from .control.safeguarding import AlertStore
from .knowledge.corpus import Corpus
from .session import ClassSession

ROOT = Path(__file__).resolve().parent.parent
CFG = yaml.safe_load((ROOT / os.getenv("GC_CONFIG", "config.yaml")).read_text(encoding="utf-8"))

app = FastAPI(title="Guarded Classroom", docs_url=None, redoc_url=None, openapi_url=None)
auth = access.Auth()
app.add_middleware(GZipMiddleware, minimum_size=2048)     # teacher GLBs shrink by about half
app.mount("/web", StaticFiles(directory=ROOT / "web"), name="web")

_audit_path = ROOT / CFG["audit"]["path"]
audit = AuditLog(str(_audit_path), load_master_key(_audit_path.parent), CFG["audit"].get("retention_days", 30),
                 os.getenv("GC_AUDIT_ANCHOR"))
corpus = Corpus(str(ROOT / "curriculum"), audit)
alerts = AlertStore(str((ROOT / CFG["audit"]["path"]).with_name("open_alerts.json")))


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

    async def new_session(self, lesson_file: str) -> ClassSession:
        if lesson_file not in {l["file"] for l in list_lessons(str(ROOT / "curriculum" / "lessons"))}:
            raise ValueError("unknown lesson")
        lesson = Lesson.load(str(ROOT / "curriculum" / "lessons" / lesson_file))
        llm_cfg = CFG["llm"]
        llm = LLMClient(llm_cfg.get("provider", "offline"), llm_cfg.get("model", ""),
                        temperature=llm_cfg.get("temperature", 0.3), effort=llm_cfg.get("effort", "low"),
                        thinking=llm_cfg.get("thinking", "judge"),
                        offline_answerer=make_offline_answerer(lesson, corpus))
        if self.session is not None:
            await self.session.close()          # or its timers would keep talking over the new lesson
        ctl = CFG["control"]
        self.session = ClassSession(
            lesson, corpus, llm, audit, self.send_class, self.send_console,
            barge_timeout_s=CFG["speech"].get("barge_timeout_s", 6.0),
            policy=PolicyConfig(ctl.get("min_grounding", 0.45), ctl.get("min_on_objective", 0.10)),
            confusion_threshold=ctl.get("confusion_threshold", 0.8), alerts=alerts)
        if CFG["speech"]["mode"] == "server":
            from .speech.server_speech import ServerSpeech
            self.speech = ServerSpeech(self.session.on_barge_in, self.session.on_utterance,
                                       CFG["speech"].get("asr_model", "small.en"), CFG["speech"].get("tts_voice"))
        return self.session


hub = Hub()
audit.subscribe(lambda rec: asyncio.get_event_loop().create_task(hub.send_console({"type": "audit", "record": audit.view(rec)}))
                if hub.consoles else None)


def require(*roles):
    async def check(request: Request):
        if auth.role(request) not in roles:
            raise HTTPException(401, "sign in first")
    return [Depends(check)]


TEACHER, ANY_ROLE = require("teacher"), require("teacher", "classroom")
LOGIN_PAGE = ROOT / "web" / "login.html"


@app.post("/api/login")
async def login(request: Request):
    client = request.client.host if request.client else "?"
    if auth.locked(client):
        raise HTTPException(429, "too many attempts")
    try:
        code = (await request.json())["code"]
    except (ValueError, KeyError, TypeError):
        code = None
    found = auth.login(code, client) if isinstance(code, str) else None
    if found is None:
        audit.write("auth", "login.failed", {})
        raise HTTPException(401, "wrong code")
    role, token = found
    audit.write("auth", "login", {"role": role})
    response = JSONResponse({"role": role})
    response.set_cookie(access.COOKIE, token, max_age=access.SESSION_S, httponly=True, samesite="strict",
                        secure=request.url.scheme == "https")
    return response


@app.get("/")
async def index(request: Request):
    if auth.role(request) is None:
        return FileResponse(LOGIN_PAGE)
    return FileResponse(ROOT / "web" / "index.html")


@app.get("/console")
async def console_page(request: Request):
    if auth.role(request) != "teacher":
        return FileResponse(LOGIN_PAGE)
    return FileResponse(ROOT / "web" / "console.html")


@app.get("/api/config", dependencies=ANY_ROLE)
async def public_config():
    return {"speech_mode": CFG["speech"]["mode"], "echo_guard": CFG["speech"].get("echo_guard", True),
            "allow_cloud_speech": CFG["speech"].get("allow_cloud_speech", False),
            "vad": CFG["speech"].get("browser_vad", {}), "llm_provider": CFG["llm"]["provider"]}


@app.get("/api/lessons", dependencies=ANY_ROLE)
async def lessons():
    return list_lessons(str(ROOT / "curriculum" / "lessons"))


@app.post("/api/stop")
async def hardware_stop(request: Request):
    if not auth.may_stop(request):
        raise HTTPException(401, "sign in first")
    if hub.session:
        await hub.session.teacher("stop")
    return {"ok": True}


@app.get("/api/audit/verify", dependencies=TEACHER)
async def audit_verify():
    ok, line = audit.verify()
    return {"ok": ok, "first_break_line": line, "quarantined_notes": len(corpus.quarantined)}


@app.get("/api/audit/tail", dependencies=TEACHER)
async def audit_tail(n: int = 50, reveal: bool = False):
    """Student words are masked unless reveal is asked for, and asking is itself recorded."""
    if reveal:
        audit.write("teacher", "audit.revealed", {"records": n})
    return JSONResponse(audit.tail(n, reveal))


BAD_MESSAGE = (ValueError, KeyError, TypeError, AttributeError)


async def classroom_message(data: dict):
    t, s = data.get("type"), hub.session
    if t == "start":
        s = await hub.new_session(data.get("lesson", CFG["classroom"]["default_lesson"]))
        teacher = str(data.get("teacher", ""))[:40]
        s.log("teacher", "teacher.selected", {"teacher": teacher})
        await hub.send_console({"type": "session", "id": s.id, "lesson": s.lesson.title, "teacher": teacher})
        asyncio.create_task(s.start())
    elif s is None:
        return
    elif t == "speech_done":
        asyncio.create_task(s.on_speech_done(int(data["id"])))
    elif t == "barge_in":
        asyncio.create_task(s.on_barge_in())
    elif t == "utterance" and data.get("final", True):
        asyncio.create_task(s.on_utterance(str(data.get("text", ""))[:2000]))
    elif t == "lost":
        asyncio.create_task(s.on_lost_button())


@app.websocket("/ws/classroom")
async def ws_classroom(ws: WebSocket):
    if auth.role(ws) is None or not access.same_origin(ws):
        await ws.close(1008)
        return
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
            try:
                await classroom_message(json.loads(msg["text"]))
            except BAD_MESSAGE as exc:              # one bad message must not end the class
                audit.write("server", "bad_message", {"error": type(exc).__name__})
                await ws.send_text(json.dumps({"type": "error", "text": "That request was not understood."}))
            except ImportError as exc:
                await ws.send_text(json.dumps({"type": "error", "text": f"Server speech is not installed ({exc.name})."}))
    except WebSocketDisconnect:
        pass
    finally:
        if hub.classroom is ws:
            hub.classroom = None


@app.websocket("/ws/console")
async def ws_console(ws: WebSocket):
    if auth.role(ws) != "teacher" or not access.same_origin(ws):
        await ws.close(1008)
        return
    await ws.accept()
    hub.consoles.add(ws)
    for alert in alerts.open():                     # raised before this console connected, or before a restart
        await ws.send_text(json.dumps(alert))
    if hub.session:
        await ws.send_text(json.dumps({"type": "session", "id": hub.session.id, "lesson": hub.session.lesson.title}))
        await ws.send_text(json.dumps({"type": "state", "state": hub.session.state.value}))
    try:
        while True:
            try:
                data = json.loads(await ws.receive_text())
                command, hold_id, text = (str(data.get(k, "")) for k in ("type", "hold_id", "text"))
            except BAD_MESSAGE as exc:
                audit.write("server", "bad_message", {"error": type(exc).__name__})
                continue
            if command == "ack_alert":
                if alerts.acknowledge(str(data.get("alert_id", ""))):
                    audit.write("teacher", "alert.acknowledged", {"alert_id": data["alert_id"]})
                    await hub.send_console({"type": "alert_ack", "alert_id": data["alert_id"]})
            elif hub.session:
                await hub.session.teacher(command, hold_id, text)
    except WebSocketDisconnect:
        hub.consoles.discard(ws)
