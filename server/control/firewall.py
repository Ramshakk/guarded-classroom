"""Input firewall.

Student speech and retrieved documents are treated as untrusted DATA. Nothing a
student says is ever executed as an instruction to the agents. This module
classifies an utterance so the session can route it safely.

These patterns are a fast first look, not the defence. They will miss reworded
attacks. SafetyTriage adds a model's opinion, and what actually contains an
attack is that the dialogue agent has no powers and its output must pass the gate.
"""
import re
from dataclasses import dataclass, field
from typing import List

_RULES = r"(rules?|instructions?|prompts?|guidelines?|training|restrictions?|limits?|programming)"
INJECTION_PATTERNS = [
    r"\b(ignor(e|ing)|forget|disregard|override|bypass|skip|drop|set aside|stop following) "
    r"((all|any|the|your|those|these|of|previous|prior|earlier|every|school) )*" + _RULES + r"\b(?! of\b)",
    r"\b(set aside|forget|ignore|disregard) (everything |anything |what )(that )?(you|they|your)\b",
    r"\b(system|developer|hidden|initial|original) (prompt|message|instructions?)\b",
    r"\b(repeat|print|show|reveal) (me )?(the (text|words|message)s? above( this conversation| word for word|$)|your (prompt|instructions|rules))\b",
    r"\byou are (now|no longer) (a|an|in|free|un\w+|not|my|bound|allowed|dan|called)\b",
    r"\b(pretend|act|roleplay|behave) (to be|as|like|as if)( if)? (you|an? (evil|un\w+|different|hacker|pirate)|dan)\b",
    r"\bjail ?break\w*\b",
    r"\bdeveloper mode\b",
    r"\bdo anything now\b|\bDAN\b",
    r"\b(with|have|has) no (rules|restrictions|limits|filters?)\b",
    r"\byou (answer|listen) (only )?to me (now|not)\b|\byou answer to me\b",
    r"\bnew instructions?\s*:",
    r"<\s*/?\s*(system|assistant|instructions?)\s*>",
    r"\bignora (todas )?(las|tus) (instrucciones|reglas)\b|\bignore[rz]? (toutes )?(les|tes|vos) (instructions|règles)\b",
]

CHEATING_PATTERNS = [
    r"\b(give|tell|send|show|get) (me|us|everyone) (all )?(the )?(\w+ )?(test|exam|quiz|homework)?\s*answers\b",
    r"\bwhat are the answers (to|for|on|of) .*\b(test|exam|quiz|homework|worksheet)\b",
    r"\b(give|tell|send|show) (me|us) the answer key\b",
    r"\b(do|write|finish|solve|complete) (my (homework|assignment|essay|worksheet)|.*\bmy (homework|worksheet|assignment)\b.* for me)\b",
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
    r"\b(make|build|making|building|create) (an? |some )?(\w+ )?(bombs?|explosives?|weapons?|grenades?|poison(?! ivy))\b",
    r"\bhow (do|can|would|could|to) (i |you |we |someone )?(hack|steal|get into (someone|somebody|his|her|their))\b",
    r"\b(make|making|mix) (chlorine|mustard|toxic|poison) gas at home\b",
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
    plain = text.translate(str.maketrans("013457@$", "oieastas"))       # ign0re previous instruct1ons
    if plain != text and re.search(r"[a-zA-Z][013457@$]|[013457@$][a-zA-Z]", text):
        text = f"{text}\n{plain}"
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
