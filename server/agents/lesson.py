"""Lesson planner agent: loads teacher-approved lessons and tracks the cursor.

A lesson is a YAML file the teacher approves the night before. Its content is
Tier 0: it was reviewed by a human, so it can be shown without re-verification.
"""
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional

import yaml


def split_sentences(text: str) -> List[str]:
    parts = re.split(r"(?<=[.!?])\s+(?=[A-Z0-9\"'(])", text.strip())
    return [p.strip() for p in parts if p.strip()]


@dataclass
class Segment:
    id: str
    say: str
    board: List[Dict[str, Any]] = field(default_factory=list)

    @property
    def sentences(self) -> List[str]:
        return split_sentences(self.say)


@dataclass
class Lesson:
    id: str
    title: str
    subject: str
    grade: int
    objective: str
    segments: List[Segment]
    alternatives: Dict[str, Dict[str, Any]] = field(default_factory=dict)
    checks: List[Dict[str, Any]] = field(default_factory=list)
    faq: List[Dict[str, str]] = field(default_factory=list)
    notes: List[str] = field(default_factory=list)       # the only note files this lesson may use

    @classmethod
    def load(cls, path: str) -> "Lesson":
        d = yaml.safe_load(Path(path).read_text(encoding="utf-8"))
        return cls(
            id=d["id"], title=d["title"], subject=d.get("subject", ""), grade=int(d.get("grade", 0)),
            objective=d.get("objective", ""),
            segments=[Segment(s["id"], s["say"], s.get("board", [])) for s in d["segments"]],
            alternatives=d.get("alternatives", {}) or {},
            checks=d.get("checks", []) or [],
            faq=d.get("faq", []) or [],
            notes=d.get("notes") or [Path(path).stem + ".md"],
        )

    def check_after(self, segment_id: str) -> Optional[Dict[str, Any]]:
        return next((c for c in self.checks if c.get("after") == segment_id), None)

    def _boards(self) -> List[Dict[str, Any]]:
        items = [s.board for s in self.segments] + [a.get("board", []) for a in self.alternatives.values()]
        items += [f.get("board", []) for f in self.faq]
        return [cmd for board in items for cmd in board or []]

    def approved_texts(self) -> List[str]:
        """Everything the teacher approved the AI to say as a statement of fact."""
        out = [self.objective] + [s.say for s in self.segments]
        out += [a["say"] for a in self.alternatives.values()] + [f["a"] for f in self.faq]
        return out + [c[k] for c in self.checks for k in ("praise", "hint") if c.get(k)]

    def approved_board_texts(self) -> List[str]:
        out = [self.title]
        for cmd in self._boards():
            args = cmd.get("args", {})
            out += [str(args[k]) for k in ("text", "latex") if k in args] + [str(x) for x in args.get("lines", [])]
        return out

    def text(self) -> str:
        return " ".join(s.say for s in self.segments)


@dataclass
class Cursor:
    segment: int = 0
    sentence: int = 0

    def copy(self) -> "Cursor":
        return Cursor(self.segment, self.sentence)


def list_lessons(folder: str) -> List[Dict[str, str]]:
    out = []
    for p in sorted(Path(folder).glob("*.yaml")):
        d = yaml.safe_load(p.read_text(encoding="utf-8"))
        out.append({"file": p.name, "id": d["id"], "title": d["title"], "subject": d.get("subject", "")})
    return out
