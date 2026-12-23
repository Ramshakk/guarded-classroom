"""Access control: two roles, each with its own code.

  teacher    console, stop, audit log (and the classroom screen)
  classroom  the classroom screen only

Codes come from GC_TEACHER_CODE and GC_CLASSROOM_CODE. If one is not set, a random
code is made at startup and printed in the server terminal. A physical stop button
sends "Authorization: Bearer <GC_STOP_TOKEN>" and can do nothing else.
"""
import hmac
import os
import secrets
import sys
import time
from typing import Dict, List, Optional, Tuple
from urllib.parse import urlsplit

COOKIE = "gc_session"
SESSION_S = 12 * 3600
MAX_FAILURES = 5
LOCKOUT_S = 60


class Auth:
    def __init__(self, env=os.environ):
        self.codes: Dict[str, str] = {}
        for role in ("teacher", "classroom"):
            code = env.get(f"GC_{role.upper()}_CODE", "")
            if not code:
                code = secrets.token_hex(5)
                print(f"[guarded-classroom] {role} code: {code}", file=sys.stderr, flush=True)
            self.codes[role] = code
        if hmac.compare_digest(self.codes["teacher"].encode(), self.codes["classroom"].encode()):
            raise RuntimeError("GC_TEACHER_CODE and GC_CLASSROOM_CODE must be different")
        self.stop_token = env.get("GC_STOP_TOKEN", "")
        self._sessions: Dict[str, Tuple[str, float]] = {}
        self._failures: Dict[str, List[float]] = {}

    def locked(self, client: str) -> bool:
        now = time.monotonic()
        recent = [t for t in self._failures.get(client, []) if now - t < LOCKOUT_S]
        if recent:
            self._failures[client] = recent
        else:
            self._failures.pop(client, None)
        return len(recent) >= MAX_FAILURES

    def login(self, code: str, client: str) -> Optional[Tuple[str, str]]:
        """Return (role, session token), or None for a wrong code."""
        for role, expected in self.codes.items():
            if hmac.compare_digest(code.encode(), expected.encode()):
                self._failures.pop(client, None)
                now = time.time()
                self._sessions = {k: v for k, v in self._sessions.items() if v[1] > now}
                token = secrets.token_urlsafe(32)
                self._sessions[token] = (role, now + SESSION_S)
                return role, token
        self._failures.setdefault(client, []).append(time.monotonic())
        return None

    def role(self, conn) -> Optional[str]:
        """Role of an HTTP request or WebSocket, from its session cookie."""
        role, expires = self._sessions.get(conn.cookies.get(COOKIE, ""), (None, 0.0))
        return role if expires > time.time() else None

    def may_stop(self, request) -> bool:
        if self.role(request) == "teacher":
            return True
        sent = request.headers.get("authorization", "")
        return bool(self.stop_token) and hmac.compare_digest(sent.encode(), f"Bearer {self.stop_token}".encode())


def same_origin(ws) -> bool:
    """Browsers always send Origin on a WebSocket; another site must not ride on our cookie."""
    origin = ws.headers.get("origin")
    return origin is not None and urlsplit(origin).netloc.lower() == ws.headers.get("host", "").lower()
