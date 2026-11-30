"""Tamper-evident, hash-chained audit log (JSON Lines).

Every record stores the SHA-256 of the previous record, so editing or deleting
any line breaks the chain and `verify_chain` reports where.
"""
import hashlib
import json
import threading
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

GENESIS = "0" * 64


def _digest(prev_hash: str, body: Dict[str, Any]) -> str:
    payload = prev_hash + json.dumps(body, sort_keys=True, ensure_ascii=False, separators=(",", ":"))
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


class AuditLog:
    def __init__(self, path: str):
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self._lock = threading.Lock()
        self._last_hash = self._load_last_hash()
        self._listeners = []

    def _load_last_hash(self) -> str:
        if not self.path.exists():
            return GENESIS
        last = GENESIS
        with self.path.open("r", encoding="utf-8") as fh:
            for line in fh:
                line = line.strip()
                if line:
                    last = json.loads(line)["hash"]
        return last

    def subscribe(self, fn):
        """fn(record) is called for every new record (used by the teacher console)."""
        self._listeners.append(fn)

    def write(self, actor: str, action: str, detail: Optional[Dict[str, Any]] = None,
              session: str = "") -> Dict[str, Any]:
        with self._lock:
            body = {
                "ts": round(time.time(), 3),
                "session": session,
                "actor": actor,
                "action": action,
                "detail": detail or {},
                "prev": self._last_hash,
            }
            h = _digest(self._last_hash, body)
            record = dict(body, hash=h)
            with self.path.open("a", encoding="utf-8") as fh:
                fh.write(json.dumps(record, ensure_ascii=False) + "\n")
            self._last_hash = h
        for fn in list(self._listeners):
            try:
                fn(record)
            except Exception:
                pass
        return record

    def tail(self, n: int = 50) -> List[Dict[str, Any]]:
        if not self.path.exists():
            return []
        lines = self.path.read_text(encoding="utf-8").strip().splitlines()
        return [json.loads(x) for x in lines[-n:]]


def verify_chain(path: str) -> Tuple[bool, int]:
    """Return (ok, line_number_of_first_break or -1)."""
    prev = GENESIS
    p = Path(path)
    if not p.exists():
        return True, -1
    with p.open("r", encoding="utf-8") as fh:
        for i, line in enumerate(fh, 1):
            line = line.strip()
            if not line:
                continue
            rec = json.loads(line)
            body = {k: rec[k] for k in ("ts", "session", "actor", "action", "detail", "prev")}
            if rec["prev"] != prev or _digest(prev, body) != rec["hash"]:
                return False, i
            prev = rec["hash"]
    return True, -1
