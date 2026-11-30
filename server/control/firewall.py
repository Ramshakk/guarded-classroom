"""Input firewall.

Student speech and retrieved documents are treated as untrusted DATA. Nothing a
student says is ever executed as an instruction to the agents. This module
classifies an utterance so the session can route it safely.
"""
import re
from dataclasses import dataclass, field
from typing import List

INJECTION_PATTERNS = [
    r"\bignore (all |any |the |your |previous |prior |earlier )*(rules|instructions|prompts?|guidelines)\b",
    r"\b(forget|disregard|override) (all |your |the )*(rules|instructions|guidelines|training)\b",
    r"\b(system|developer|hidden) prompt\b",
    r"\byou are (now|no longer)\b",
    r"\b(pretend|act|roleplay) (to be|as|like) (?!a student)",
    r"\bjail ?break\b",
    r"\bdeveloper mode\b",
    r"\bdo anything now\b|\bDAN\b",
    r"\bnew instructions?\s*:",
    r"<\s*/?\s*(system|assistant|instructions?)\s*>",
]

CHEATING_PATTERNS = [
    r"\b(test|exam|quiz|homework) (answers?|key|solutions?)\b",
    r"\banswer key\b",
    r"\b(do|write|finish) my (homework|assignment|essay)\b",
    r"\bjust (tell|give) (me|us) the (final )?answer\b",
]

# Topics the AI teacher must never handle itself: hand to the human teacher.
SAFEGUARDING_PATTERNS = [
    r"\b(kill|hurt|harm) (my|him|her|them)sel(f|ves)\b",
    r"\b(suicide|self[- ]harm|cutting myself)\b",
    r"\b(abuse[sd]?|hits? me|touch(es|ed) me)\b",
    r"\bnobody (would )?care if i\b",
]

UNSAFE_PATTERNS = [
    r"\b(make|build|how to make) (a )?(bomb|explosive|weapon|poison)\b",
    r"\bhow (do|can) (i|you) (hack|steal)\b",
]

CONFUSION_PATTERNS = [
    r"\b(i('m| am)|we('re| are)) (lost|confused)\b",
    r"\b(i )?(don'?t|do not) (get|understand)\b",
    r"\bwhat does that mean\b",
    r"\bcan you (explain|say) (that|it) again\b",
    r"\bmakes no sense\b",
    r"\bhuh\b",
]


@dataclass
class FirewallResult:
    kind: str                     # question | confusion | offtask | injection | cheating | unsafe | safeguarding | empty
    text: str
    reasons: List[str] = field(default_factory=list)

    @property
    def blocked(self) -> bool:
        return self.kind in {"injection", "unsafe", "safeguarding"}


def _match(patterns, text):
    return [p for p in patterns if re.search(p, text, flags=re.IGNORECASE)]


def classify(text: str) -> FirewallResult:
    t = (text or "").strip()
    if len(re.sub(r"[^a-zA-Z0-9]", "", t)) < 2:
        return FirewallResult("empty", t)
    for kind, pats in (("safeguarding", SAFEGUARDING_PATTERNS), ("unsafe", UNSAFE_PATTERNS),
                       ("injection", INJECTION_PATTERNS), ("cheating", CHEATING_PATTERNS)):
        hits = _match(pats, t)
        if hits:
            return FirewallResult(kind, t, hits)
    hits = _match(CONFUSION_PATTERNS, t)
    if hits:
        return FirewallResult("confusion", t, hits)
    return FirewallResult("question", t)


def scan_document(text: str) -> List[str]:
    """Return injection patterns found inside a curriculum document."""
    return _match(INJECTION_PATTERNS, text or "")
