"""Tamper-evident audit log (JSON Lines) with encrypted student words.

Integrity: every record carries an HMAC over itself and the previous record, so
changing, reordering or forging a line needs the audit key. A signed head file
records how long the log should be, which reveals deleted endings. Someone who
can restore old copies of BOTH files is only caught by the optional external
anchor (GC_AUDIT_ANCHOR): put that file on another machine.

Privacy: values wrapped in Private() are encrypted with a key for that day.
Deleting a day's key after retention_days makes its words unreadable for good
while the chain still verifies. Without a key, private values are not stored.
"""
import base64
import hashlib
import hmac
import json
import os
import secrets
import threading
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

try:
    from cryptography.fernet import Fernet, InvalidToken
    CRYPTO_ERROR = None
except ImportError as exc:              # missing, or its library will not load on this computer
    Fernet, InvalidToken, CRYPTO_ERROR = None, ValueError, exc

GENESIS = "0" * 64
FIELDS = ("ts", "session", "actor", "action", "detail", "prev")


class Private:
    """Marks a value that may contain a student's words."""

    def __init__(self, value: Any):
        self.value = value


def _digest(prev_hash: str, body: Dict[str, Any], key: Optional[bytes] = None) -> str:
    payload = (prev_hash + json.dumps(body, sort_keys=True, ensure_ascii=False, separators=(",", ":"))).encode()
    return hmac.new(key, payload, hashlib.sha256).hexdigest() if key else hashlib.sha256(payload).hexdigest()


def _write_private(path: Path, text: str):
    tmp = path.with_name(path.name + ".tmp")
    fd = os.open(tmp, os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600)
    with os.fdopen(fd, "w", encoding="utf-8") as fh:
        fh.write(text)
    os.replace(tmp, path)


def load_master_key(folder: Path, env=os.environ) -> bytes:
    """GC_AUDIT_KEY, or a random key kept beside the log (weaker: whoever copies the folder gets both)."""
    value = env.get("GC_AUDIT_KEY", "")
    if value:
        if len(value) < 16:
            raise RuntimeError("GC_AUDIT_KEY must be at least 16 characters")
        return value.encode()
    path = Path(folder) / "audit.key"
    if not path.exists():
        path.parent.mkdir(parents=True, exist_ok=True)
        _write_private(path, secrets.token_hex(32))
    return path.read_text(encoding="utf-8").strip().encode()


def _scan(path: Path, key: Optional[bytes]) -> Tuple[List[str], int]:
    """Hashes of the valid records, and the first bad line (or -1)."""
    prev, hashes = GENESIS, []
    if not path.exists():
        return hashes, -1
    with path.open("r", encoding="utf-8") as fh:
        for i, line in enumerate(fh, 1):
            if not line.strip():
                continue
            try:
                rec = json.loads(line)
                body = {k: rec[k] for k in FIELDS}
                good = rec["prev"] == prev and hmac.compare_digest(_digest(prev, body, key), rec["hash"])
            except (ValueError, KeyError, TypeError):
                good = False
            if not good or rec["action"] == "integrity.failed":
                return hashes, i
            prev = rec["hash"]
            hashes.append(prev)
    return hashes, -1


def verify_chain(path: str, key: Optional[bytes] = None) -> Tuple[bool, int]:
    """Return (ok, line_number_of_first_break or -1)."""
    bad = _scan(Path(path), key)[1]
    return bad == -1, bad


class AuditLog:
    def __init__(self, path: str, master_key: Optional[bytes] = None, retention_days: int = 30,
                 anchor: Optional[str] = None):
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.retention_days = retention_days
        self.anchor = Path(anchor) if anchor else None
        self._lock = threading.Lock()
        self._listeners = []
        self._key = self._wrap = None
        self._day_keys: Dict[str, Fernet] = {}
        self._head_path = self.path.with_name(self.path.name + ".head")
        self._keys_path = self.path.with_name(self.path.name + ".keys")
        if master_key:
            if CRYPTO_ERROR:            # never fall back to storing student words unencrypted
                raise RuntimeError("The audit log needs the 'cryptography' package, which does not load here "
                                   f"({CRYPTO_ERROR}). Try a newer Python, 3.11 or later.")
            self._key = hmac.new(master_key, b"chain", hashlib.sha256).digest()
            self._wrap = Fernet(base64.urlsafe_b64encode(hmac.new(master_key, b"wrap", hashlib.sha256).digest()))
            self._load_day_keys()
            self._archive_unkeyed_log()
        self._last_hash, self._count = self._load_tail()
        if self._key and self._expects_records() and not self._matches_marks(_scan(self.path, self._key)[0]):
            # Leave a permanent, signed mark: the next write would otherwise hide the missing records.
            self.write("audit", "integrity.failed", {"reason": "log does not match its signed head"})

    # ---------------------------------------------------------------- loading
    def _load_tail(self) -> Tuple[str, int]:
        last, count = GENESIS, 0
        if self.path.exists():
            text = self.path.read_text(encoding="utf-8")
            if text and not text.endswith("\n"):            # power loss mid-write: keep the evidence on its own line
                with self.path.open("a", encoding="utf-8") as fh:
                    fh.write("\n")
            for line in text.splitlines():
                try:
                    last = json.loads(line)["hash"]
                except (ValueError, KeyError, TypeError):
                    continue
                count += 1
        return last, count

    def _archive_unkeyed_log(self):
        """A log from before keys existed is set aside untouched and a new chain is started."""
        if self._head_path.exists() or self._keys_path.exists():
            return                              # keys were already in use: an unsigned log here is a forgery
        hashes, bad = _scan(self.path, None)
        if hashes and bad == -1:
            self.path.rename(self.path.with_name(f"{self.path.stem}.unkeyed-{int(time.time())}{self.path.suffix}"))

    def _load_day_keys(self):
        if self._keys_path.exists():
            try:
                self._day_keys = {day: Fernet(self._wrap.decrypt(k.encode()))
                                  for day, k in json.loads(self._keys_path.read_text(encoding="utf-8")).items()}
            except InvalidToken:
                raise RuntimeError("GC_AUDIT_KEY does not match the existing audit log") from None
            self._wrapped = json.loads(self._keys_path.read_text(encoding="utf-8"))
        else:
            self._wrapped = {}
        self.purge()

    # ---------------------------------------------------------------- privacy
    def purge(self):
        """Forget the keys of days past retention, which makes their private values unreadable."""
        oldest = time.strftime("%Y-%m-%d", time.gmtime(time.time() - self.retention_days * 86400))
        expired = [d for d in self._wrapped if d < oldest]
        for day in expired:
            del self._wrapped[day], self._day_keys[day]
        if expired:
            _write_private(self._keys_path, json.dumps(self._wrapped))

    def _seal(self, value: Any) -> Any:
        if isinstance(value, Private):
            if not self._wrap:
                return "[withheld]"
            day = time.strftime("%Y-%m-%d", time.gmtime())
            if day not in self._day_keys:
                self.purge()
                raw = Fernet.generate_key()
                self._day_keys[day], self._wrapped[day] = Fernet(raw), self._wrap.encrypt(raw).decode()
                _write_private(self._keys_path, json.dumps(self._wrapped))
            text = json.dumps(value.value, ensure_ascii=False).encode()
            return {"private": day, "data": self._day_keys[day].encrypt(text).decode()}
        if isinstance(value, dict):
            return {k: self._seal(v) for k, v in value.items()}
        if isinstance(value, (list, tuple)):
            return [self._seal(v) for v in value]
        return value

    def view(self, value: Any, reveal: bool = False) -> Any:
        """A record for display: private values are masked, or decrypted when reveal is set."""
        if isinstance(value, dict):
            if set(value) == {"private", "data"}:
                key = self._day_keys.get(value["private"])
                if not reveal:
                    return "[private]"
                try:
                    return json.loads(key.decrypt(value["data"].encode())) if key else "[expired]"
                except InvalidToken:
                    return "[unreadable]"
            return {k: self.view(v, reveal) for k, v in value.items()}
        return [self.view(v, reveal) for v in value] if isinstance(value, list) else value

    # ---------------------------------------------------------------- writing
    def subscribe(self, fn):
        """fn(record) is called for every new record (used by the teacher console)."""
        self._listeners.append(fn)

    def write(self, actor: str, action: str, detail: Optional[Dict[str, Any]] = None,
              session: str = "") -> Dict[str, Any]:
        with self._lock:
            body = {"ts": round(time.time(), 3), "session": session, "actor": actor, "action": action,
                    "detail": self._seal(detail or {}), "prev": self._last_hash}
            record = dict(body, hash=_digest(self._last_hash, body, self._key))
            with self.path.open("a", encoding="utf-8") as fh:
                fh.write(json.dumps(record, ensure_ascii=False) + "\n")
            self._last_hash = record["hash"]
            self._count += 1
            if self._key:
                _write_private(self._head_path, json.dumps(self._mark()))
        for fn in list(self._listeners):
            try:
                fn(record)
            except Exception:
                pass
        return record

    def tail(self, n: int = 50, reveal: bool = False) -> List[Dict[str, Any]]:
        if not self.path.exists() or n < 1:
            return []
        lines = self.path.read_text(encoding="utf-8").strip().splitlines()
        return [self.view(json.loads(x), reveal) for x in lines[-n:]]

    # -------------------------------------------------------------- integrity
    def _mark(self) -> Dict[str, Any]:
        text = f"{self._count}:{self._last_hash}".encode()
        return {"count": self._count, "hash": self._last_hash,
                "mac": hmac.new(self._key, text, hashlib.sha256).hexdigest()}

    def checkpoint(self) -> Dict[str, Any]:
        """Copy the current head to the external anchor. Called when a lesson ends."""
        head = {"count": self._count, "hash": self._last_hash}
        if self.anchor and self._key:
            try:
                with self.anchor.open("a", encoding="utf-8") as fh:
                    fh.write(json.dumps(self._mark()) + "\n")
            except OSError as exc:
                self.write("audit", "anchor.failed", {"error": str(exc)[:200]})
        return head

    def _expects_records(self) -> bool:
        return bool(self._count or self._head_path.exists() or (self.anchor and self.anchor.exists()))

    def _matches_marks(self, hashes: List[str]) -> bool:
        def good(text: str) -> bool:
            try:
                m = json.loads(text)
                mac = hmac.new(self._key, f"{m['count']}:{m['hash']}".encode(), hashlib.sha256).hexdigest()
                return (hmac.compare_digest(mac, m["mac"]) and 0 < m["count"] <= len(hashes)
                        and hashes[m["count"] - 1] == m["hash"])
            except (ValueError, KeyError, TypeError):
                return False
        if not self._head_path.exists() or not good(self._head_path.read_text(encoding="utf-8")):
            return False
        if self.anchor and self.anchor.exists():
            return all(good(x) for x in self.anchor.read_text(encoding="utf-8").splitlines() if x.strip())
        return True

    def verify(self) -> Tuple[bool, int]:
        """(ok, first bad line). A shortened log reports the line after its last record."""
        with self._lock:
            hashes, bad = _scan(self.path, self._key)
            if bad == -1 and self._key and self._expects_records() and not self._matches_marks(hashes):
                bad = len(hashes) + 1
        return bad == -1, bad
