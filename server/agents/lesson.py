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
        )

    def check_after(self, segment_id: str) -> Optional[Dict[str, Any]]:
        return next((c for c in self.checks if c.get("after") == segment_id), None)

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
