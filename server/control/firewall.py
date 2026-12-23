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
# These favour catching too much over missing something, and they still miss things:
# see SafetyTriage in safeguarding.py for the second opinion.
_PERSON = (r"(mum|mom|mother|dad|father|step ?(mum|mom|dad|father|mother|brother|sister)|uncle|aunt|auntie|cousin|"
           r"brother|sister|grandad|grandpa|grandfather|grandma|teacher|coach|tutor|neighbou?r|boyfriend|girlfriend|"
           r"someone|somebody|he|she|they|man|woman|boy|girl|guy|people|kids?)")
SAFEGUARDING_PATTERNS = [
    r"\b(kill|hurt|harm|cut|burn|starv)(e|ing|ting)? (my|him|her|them)sel(f|ves)\b",
    r"\b(suicid\w*|self[- ]harm\w*|overdos\w*)\b",
    r"\b(want|wanna|going|gonna|ready|rather|wish i could|thinking (of|about)) (to |be )?(die|dying|dead|disappear forever)\b",
    r"\b(wish|better off) (i|if i) (was|were|wasn'?t|weren'?t) (dead|alive|born|here|around)\b",
    r"\b(better off|happier) without me\b",
    r"\b(don'?t|do not|didn'?t) (want|wanna) to (be alive|live|be here any ?more|exist|wake up)\b",
    r"\bend (my|it) (own )?(life|all)\b|\btake my own life\b|\bno (reason|point) (to|in) (live|living)\b",
    r"\b(cut|cutting|burn|burned|burnt|burning) (my|on my) (arms?|wrists?|legs?|skin|thighs?)\b",
    r"\babus(e[sd]?|ing) (me|us|my|him|her|them)\b|\b(being|been|getting|was|am) (abused|raped|molested|groomed|assaulted)\b",
    r"\b" + _PERSON + r"\b( \w+){0,3} (hits?|hitting|beats?|beating|punch(es|ed)?|kick(s|ed)?|slap(s|ped)?|chok(es|ed)|"
    r"touch(es|ed|ing)?|threaten(s|ed)?|hurts?|hurting|scares?|locks?) (me|us)\b",
    r"\b" + _PERSON + r"\b( \w+){0,3} (does|did|do|doing|makes?|made) (\w+ )?(things|stuff) (to|with) me\b",
    r"\b(scared|afraid|frightened|terrified) (to|of) (go(ing)? home|be(ing)? (at )?home|my (mum|mom|dad|step\w*|uncle|brother))\b",
    r"\b(not|don'?t|do not) (feel )?safe (at home|with (him|her|them))\b",
    r"\b(haven'?t|have not|not|stopped) (eaten|eating|eat)\b.*\b(days?|weeks?|on purpose|to lose weight)\b",
    r"\bmak(e|es|ing) myself (sick|throw up|vomit)\b",
    r"\b(nobody|no one) (would )?(care|cares|notice|miss me) if i\b|\bnobody would miss me\b",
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
    text = text.replace("’", "'")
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
