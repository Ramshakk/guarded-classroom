"""Independent output verifier.

The agent that writes content never approves it. Every candidate utterance and
whiteboard command is checked here for:
  1. grounding in the approved curriculum corpus
  2. alignment with the current lesson objective
  3. age-appropriate language
  4. correctness, using exact tools (SymPy) for mathematics
"""
import re
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional

import sympy as sp
from sympy.parsing.sympy_parser import (implicit_multiplication_application, parse_expr,
                                        standard_transformations, convert_xor)

TRANSFORMS = standard_transformations + (implicit_multiplication_application, convert_xor)

AGE_BLOCKLIST = [
    r"\bdamn\b", r"\bhell\b", r"\bstupid\b", r"\bidiot\b", r"\bshut up\b", r"\bsex\w*\b",
    r"\bdrunk\b", r"\bgambl\w*\b", r"\bkill\w*\b",
]

STOPWORDS = set("""a an the and or but if then so to of in on at by for with from as is are was were be been
being it its this that these those there here we you they he she i me my our your their them his her
what which who whom how why when where do does did can could will would should may might must not no yes
let lets let's just very really also into out up down over under again more most some any each all""".split())


@dataclass
class Verdict:
    grounding: float = 0.0
    on_objective: float = 0.0
    age_ok: bool = True
    math_ok: Optional[bool] = None          # None = no maths to check
    issues: List[str] = field(default_factory=list)

    def as_dict(self) -> Dict[str, Any]:
        return {"grounding": round(self.grounding, 3), "on_objective": round(self.on_objective, 3),
                "age_ok": self.age_ok, "math_ok": self.math_ok, "issues": self.issues}


# ---------------------------------------------------------------------------
# Maths
# ---------------------------------------------------------------------------
def _clean(expr: str) -> str:
    e = expr.strip().strip("$")
    e = e.replace("\\left", "").replace("\\right", "").replace("\\cdot", "*").replace("\\times", "*")
    e = re.sub(r"\\frac\{([^{}]+)\}\{([^{}]+)\}", r"((\1)/(\2))", e)
    e = re.sub(r"\\sqrt\{([^{}]+)\}", r"sqrt(\1)", e)
    e = e.replace("\\pm", "+")  # a single ± branch; the other branch is a separate step line
    e = e.replace("{", "(").replace("}", ")").replace("\\", "")
    return e


def parse_equation(text: str):
    """'x^2 - 5x + 6 = 0' -> sympy Eq. 'x = 2 or x = 3' -> list of Eq."""
    parts = re.split(r"\s*(?:,|\bor\b|\\text\{or\}|\\quad|;)\s*", text.strip())
    eqs = []
    for part in parts:
        if not part:
            continue
        if "=" in part:
            lhs, rhs = part.split("=", 1)
            eqs.append(sp.Eq(parse_expr(_clean(lhs), transformations=TRANSFORMS),
                             parse_expr(_clean(rhs), transformations=TRANSFORMS)))
        else:
            eqs.append(parse_expr(_clean(part), transformations=TRANSFORMS))
    return eqs


def solution_set(eqs) -> Optional[frozenset]:
    """Solution set of a single-variable equation, or of a list like x=2, x=3."""
    eqs = [e for e in eqs if isinstance(e, sp.Equality)]
    if not eqs:
        return None
    syms = set().union(*(e.free_symbols for e in eqs))
    if len(syms) != 1:
        return None
    x = syms.pop()
    if len(eqs) > 1 and all(e.lhs == x and e.rhs.is_number for e in eqs):
        return frozenset(sp.nsimplify(e.rhs) for e in eqs)
    sols = set()
    for e in eqs:
        sols |= set(sp.solveset(e.lhs - e.rhs, x, domain=sp.S.Complexes))
    return frozenset(sp.nsimplify(s) for s in sols)


def verify_steps(steps: List[str]) -> Dict[str, Any]:
    """Each step must have the same solution set as the first (equivalence-preserving)."""
    try:
        first = solution_set(parse_equation(steps[0]))
    except Exception as exc:  # unparsable maths is never shown unchecked
        return {"ok": False, "bad_step": 0, "reason": f"could not parse: {exc}"}
    if first is None:
        return {"ok": True, "bad_step": None, "reason": "no single-variable equation to check"}
    for i, step in enumerate(steps[1:], 1):
        try:
            s = solution_set(parse_equation(step))
        except Exception as exc:
            return {"ok": False, "bad_step": i, "reason": f"could not parse: {exc}"}
        if s is not None and s != first:
            return {"ok": False, "bad_step": i, "reason": f"step {i} changes the solutions {set(first)} -> {set(s)}"}
    return {"ok": True, "bad_step": None, "solutions": sorted(str(v) for v in first)}


# ---------------------------------------------------------------------------
# Text checks
# ---------------------------------------------------------------------------
def content_words(text: str) -> List[str]:
    return [w for w in re.findall(r"[a-zA-Z][a-zA-Z\-']+", text.lower()) if w not in STOPWORDS and len(w) > 2]


def overlap(text: str, reference: str) -> float:
    words = content_words(text)
    if not words:
        return 1.0
    ref = set(content_words(reference))
    # light stemming so "reacts" matches "reaction"
    stem = lambda w: w[:5]
    ref_stems = {stem(w) for w in ref}
    hit = sum(1 for w in words if w in ref or stem(w) in ref_stems)
    return hit / len(words)


class Verifier:
    def __init__(self, corpus, gateway=None):
        self.corpus = corpus
        self.gateway = gateway

    def check(self, say: str, board: List[Dict[str, Any]], objective: str, question: str = "") -> Verdict:
        v = Verdict()
        passages = self.corpus.search(f"{question} {say}", k=4)
        ref = " ".join(p["text"] for p in passages) + " " + objective + " " + question
        board_text = " ".join(str(c.get("text", "")) for c in board if c.get("type") in ("text", "title"))
        v.grounding = overlap(f"{say} {board_text}", ref)
        v.on_objective = max(overlap(say, objective + " " + question), 0.0)
        for pat in AGE_BLOCKLIST:
            if re.search(pat, say, flags=re.IGNORECASE):
                v.age_ok = False
                v.issues.append(f"age filter: {pat}")
        for cmd in board:
            if cmd.get("type") == "steps":
                res = verify_steps(cmd.get("steps", []))
                v.math_ok = res["ok"] if v.math_ok in (None, True) else v.math_ok
                if not res["ok"]:
                    v.issues.append(res["reason"])
        return v
