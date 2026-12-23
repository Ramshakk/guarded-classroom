"""Assessment agent: quick checks and a privacy-preserving confusion score.

Signals used (no cameras, no faces, no biometrics):
  - explicit "I'm lost" button presses
  - confusion phrases in speech ("I don't get it")
  - a question that repeats or rephrases an earlier one
  - wrong answers to quick checks
"""
import re
import time
from typing import Any, Dict, List

from ..control.verifier import overlap

WEIGHTS = {"button": 0.6, "phrase": 0.5, "repeat": 0.4, "wrong": 0.5, "silence": 0.2}


class ConfusionTracker:
    def __init__(self, threshold: float = 0.8, half_life_s: float = 90.0):
        self.threshold = threshold
        self.half_life = half_life_s
        self.score = 0.0
        self._t = time.time()
        self.questions: List[str] = []
        self.events: List[Dict[str, Any]] = []

    def _decay(self):
        now = time.time()
        self.score *= 0.5 ** ((now - self._t) / self.half_life)
        self._t = now

    def add(self, signal: str, note: str = "") -> bool:
        """Record a signal. Returns True when the class needs a re-explanation."""
        self._decay()
        self.score += WEIGHTS.get(signal, 0.3)
        self.events.append({"t": time.time(), "signal": signal, "note": note})
        return self.score >= self.threshold

    def is_repeat(self, question: str) -> bool:
        rep = any(overlap(question, q) > 0.6 for q in self.questions[-5:])
        self.questions.append(question)
        return rep

    def reset(self):
        self.score = 0.0
        self._t = time.time()


def numbers_in(text: str) -> List[str]:
    words = {"zero": "0", "one": "1", "two": "2", "three": "3", "four": "4", "five": "5", "six": "6",
             "seven": "7", "eight": "8", "nine": "9", "ten": "10", "eleven": "11", "twelve": "12"}
    t = text.lower()
    for w, d in words.items():
        t = re.sub(rf"\b{w}\b", d, t)
    t = re.sub(r"\b(minus|negative)\s+(\d)", r"-\2", t)
    return re.findall(r"-?\d+(?:\.\d+)?", t)


def is_clarifying(text: str) -> bool:
    """A question about the check ('what does alkaline mean') rather than an attempt ('is it oxygen?')."""
    t = text.strip().lower()
    if re.match(r"(why|how|what (does|do|did|is meant)|what'?s (a|an|the)|when|where|who)\b", t):
        return True
    asks = re.match(r"(what|which|can|could|do|does|did|should|will|would)\b", t)
    return bool(asks) and not numbers_in(t)


def grade_check(check: Dict[str, Any], reply: str) -> bool:
    expected = sorted(str(a) for a in check.get("answer", []))
    got = sorted(set(numbers_in(reply)))
    if check.get("match", "numbers") == "numbers":
        return got == expected
    return any(a.lower() in reply.lower() for a in expected)
