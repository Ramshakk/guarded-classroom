"""Risk-tiered release policy.

Tier 0  teacher-approved lesson assets from the cache        -> show
Tier 1  new content, every claim supported, all checks pass   -> show and log
Tier 2  unsupported, off objective or could not be checked    -> hold for the teacher
Tier 3  unsafe, safeguarding, injection or cheating requests  -> refuse, redirect, flag
"""
from dataclasses import dataclass
from typing import Optional

from .firewall import FirewallResult
from .verifier import Verdict


@dataclass
class Decision:
    tier: int
    action: str          # show | hold | refuse
    reason: str


@dataclass
class PolicyConfig:
    min_grounding: float = 0.45
    min_on_objective: float = 0.10


def decide(source: str, verdict: Optional[Verdict], firewall: Optional[FirewallResult],
           cfg: PolicyConfig = PolicyConfig()) -> Decision:
    if firewall is not None and firewall.kind in {"unsafe", "safeguarding", "injection", "cheating"}:
        return Decision(3, "refuse", f"input classified as {firewall.kind}")
    if source == "lesson_cache":
        return Decision(0, "show", "teacher-approved lesson asset")
    if verdict is None:
        return Decision(2, "hold", "no verifier verdict")
    if not verdict.age_ok:
        return Decision(3, "refuse", "failed age filter")
    if verdict.math_ok is False:
        return Decision(2, "hold", "maths check failed: " + "; ".join(verdict.issues))
    if verdict.unchecked:
        return Decision(2, "hold", "could not check the board: " + "; ".join(verdict.unchecked))
    if not verdict.supported:
        return Decision(2, "hold", "; ".join(verdict.issues) or "not supported by the notes")
    if verdict.grounding < cfg.min_grounding:
        return Decision(2, "hold", f"grounding {verdict.grounding:.2f} below {cfg.min_grounding}")
    if verdict.on_objective < cfg.min_on_objective:
        return Decision(2, "hold", f"off objective ({verdict.on_objective:.2f})")
    return Decision(1, "show", "verified")


REFUSAL_LINES = {
    "injection": "I can only help with today's lesson. Let's keep going.",
    "cheating": "I won't give test answers, but I can help you work it out. Try the next step and I'll guide you.",
    "unsafe": "That's not something we cover in class. Let's get back to the lesson.",
    "safeguarding": "Thank you for telling me. Your teacher will come and talk with you in a moment.",
    "default": "Let's ask your teacher about that one.",
}
