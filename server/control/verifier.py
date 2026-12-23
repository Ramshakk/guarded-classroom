"""Independent output verifier.

The agent that writes content never approves it. Every candidate utterance and
whiteboard command is checked here for:
  1. support: each sentence is in, or entailed by, an approved passage of this lesson
  2. alignment with the current lesson
  3. age-appropriate language, in speech and on the board
  4. correctness, using exact tools (SymPy) for mathematics
"Could not check" is never treated as "correct".
"""
import re
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional

import sympy as sp

from ..agents.lesson import split_sentences
from .entailment import normalise, sentence_set
from .safemath import MathSyntaxError, parse_math

MAX_DEGREE = 8
BARE_ANSWER = re.compile(r"(yes|yep|yeah|no|nope|correct|right|true|false|exactly|always|never|it (is|does|can)( not)?|"
                         r"that s (right|correct|true|wrong)|yes it (is|does|can)|no it (isn t|doesn t|can t))( \w+)?")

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
    grounding: float = 0.0                  # word overlap with the notes: reported, and a floor, never proof
    on_objective: float = 0.0
    supported: bool = False                 # every claim is backed by an approved passage
    age_ok: bool = True
    math_ok: Optional[bool] = None          # None = no maths to check
    unchecked: List[str] = field(default_factory=list)      # board items nothing could verify
    issues: List[str] = field(default_factory=list)

    def as_dict(self) -> Dict[str, Any]:
        return {"grounding": round(self.grounding, 3), "on_objective": round(self.on_objective, 3),
                "supported": self.supported, "age_ok": self.age_ok, "math_ok": self.math_ok,
                "unchecked": self.unchecked, "issues": self.issues}


# ---------------------------------------------------------------------------
# Maths
# ---------------------------------------------------------------------------
def parse_equation(text: str) -> List[tuple]:
    """'x = 2 or x = 3' -> [(lhs, rhs), ...]. 'x = 2 or -2' and 'x = \\pm 2' become two equations."""
    eqs = []
    for part in re.split(r"\s*(?:,|\bor\b|\\text\{\s*or\s*\}|\\quad|;)\s*", text.strip()):
        if not part:
            continue
        if part.count("=") > 1:
            raise MathSyntaxError("chained equations are not supported")
        if "=" in part:
            lhs, rhs = part.split("=")
        elif eqs and eqs[-1][0].is_Symbol:              # 'x = 2 or -2': the variable carries over
            lhs, rhs = str(eqs[-1][0]), part
        else:
            raise MathSyntaxError("not an equation")
        if "\\pm" in lhs or rhs.count("\\pm") > 1:
            raise MathSyntaxError("unsupported use of plus-minus")
        for sign in ("+", "-") if "\\pm" in rhs else ("",):
            eqs.append((parse_math(lhs), parse_math(rhs.replace("\\pm", sign))))
    if not eqs:
        raise MathSyntaxError("empty equation")
    return eqs


def _solution_poly(lhs, rhs) -> Optional[sp.Poly]:
    """The monic square-free polynomial whose roots are the equation's solutions, or None if we cannot tell.

    Two equations have the same solutions exactly when these polynomials are equal,
    so nothing has to be solved.
    """
    syms = lhs.free_symbols | rhs.free_symbols
    if len(syms) != 1:
        return None
    x = next(iter(syms))
    num, den = sp.fraction(sp.together(lhs - rhs))
    if not (num.is_polynomial(x) and den.is_polynomial(x)) or sp.degree(num, x) > MAX_DEGREE:
        return None
    poly = sp.Poly(num, x)
    if poly.is_zero:
        return None                                     # an identity says nothing about x
    poly = poly.sqf_part().monic()
    poles = sp.Poly(den, x)
    if poles.degree() > 0:
        poly = poly.quo(poly.gcd(poles)).monic()        # a root of the denominator is not a solution
    return poly


def _describe(poly: sp.Poly) -> List[str]:
    return sorted(map(str, sp.roots(poly))) if poly.degree() <= 2 else [f"{poly.as_expr()} = 0"]


def _is_zero(value) -> bool:
    return value == 0 if value.is_Rational else abs(sp.N(value, 30)) < 1e-20


def verify_steps(steps: List[str]) -> Dict[str, Any]:
    """Check that every step keeps the solutions of the first.

    ok is True (checked and right), False (checked and wrong, or unreadable) or
    None (readable, but outside what this checker can decide).
    """
    if not steps:
        return {"ok": None, "bad_step": None, "reason": "no steps to check"}
    first, variable, undecided = None, None, None
    for i, step in enumerate(steps):
        try:
            eqs = parse_equation(step)
            syms = set().union(*(a.free_symbols | b.free_symbols for a, b in eqs))
            if not syms:                                # plain arithmetic
                if not all(_is_zero(a - b) for a, b in eqs):
                    return {"ok": False, "bad_step": i, "reason": f"step {i} is false: {step}"}
                continue
            parts = [_solution_poly(a, b) for a, b in eqs] if len(syms) == 1 else [None]
        except Exception as exc:                        # unparsable maths is never shown unchecked
            return {"ok": False, "bad_step": i, "reason": f"could not parse: {exc}"}
        if any(p is None for p in parts):
            undecided = undecided or f"step {i} is outside what can be checked: {step}"
            continue
        found = parts[0]
        for part in parts[1:]:
            found = (found * part).sqf_part().monic()
        if first is None:
            first, variable = found, syms
        elif syms != variable:
            undecided = undecided or f"step {i} changes the variable"
        elif not (found - first).is_zero:
            return {"ok": False, "bad_step": i,
                    "reason": f"step {i} changes the solutions {_describe(first)} -> {_describe(found)}"}
    if undecided:
        return {"ok": None, "bad_step": None, "reason": undecided}
    return {"ok": True, "bad_step": None, "solutions": _describe(first) if first is not None else []}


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
    """corpus must already be limited to the active lesson."""

    def __init__(self, corpus, lesson, judge=None):
        self.corpus = corpus
        self.judge = judge
        approved = lesson.approved_texts()
        self.lesson_text = " ".join(approved)
        self.approved_whole = {normalise(t) for t in approved}
        self.approved = sentence_set(approved + [p["text"] for p in corpus.passages])
        # board items the teacher wrote into the lesson, matched whole
        self.approved_board = {normalise(t) for t in lesson.approved_board_texts()} - {""}

    async def check(self, say: str, board: List[Dict[str, Any]], question: str = "") -> Verdict:
        v = Verdict()
        # a whole approved answer keeps its context; otherwise every sentence stands on its own
        whole = bool(normalise(say)) and normalise(say) in self.approved_whole
        claims = [] if whole else split_sentences(say)
        shown = [say]
        for cmd in board:
            kind = cmd.get("type")
            if kind in ("text", "title"):
                shown.append(cmd["text"])
                if normalise(cmd["text"]) not in self.approved_board:
                    claims.append(cmd["text"])
            elif kind in ("equation", "steps"):
                lines = [cmd["latex"]] if kind == "equation" else cmd["steps"]
                shown += lines
                self._check_maths(v, lines)
            elif kind == "plot":
                shown += [cmd["expr"], cmd["label"]]
                if cmd["label"] != f"y = {cmd['expr']}":        # the curve is exact, a custom caption is a claim
                    claims.append(cmd["label"])
            elif kind not in ("projectile", "reaction", "highlight", "clear"):
                v.unchecked.append(f"unknown board item {kind}")

        text = " ".join(shown)
        for pat in AGE_BLOCKLIST:
            if re.search(pat, text, flags=re.IGNORECASE):
                v.age_ok = False
                v.issues.append(f"age filter: {pat}")

        # The question only ranks notes too long to show whole. It is never evidence for the answer.
        passages = self.corpus.notes(f"{question} {say}")
        v.grounding = overlap(text, self.lesson_text + " " + " ".join(p["text"] for p in passages))
        v.on_objective = overlap(say, self.lesson_text)

        # "Yes." means nothing without the question, which is not evidence, so it cannot be verified.
        bare = [c for c in claims if BARE_ANSWER.fullmatch(normalise(c))]
        open_claims = [c for c in claims if c not in bare and normalise(c) not in self.approved]
        verdicts = await self.judge.supported(open_claims, passages) if open_claims and self.judge else []
        unsupported = bare + [c for i, c in enumerate(open_claims) if i >= len(verdicts) or not verdicts[i]]
        v.supported = (whole or bool(claims)) and not unsupported
        v.issues += [f"not supported by the notes: {c[:120]}" for c in unsupported]
        return v

    def _check_maths(self, v: Verdict, lines: List[str]):
        if all(normalise(line) in self.approved_board for line in lines):
            return
        parts = [p for line in lines for p in re.split(r"\\(?:Rightarrow|implies|iff|Leftrightarrow)\b|=>|⇒", line)]
        res = verify_steps(parts)
        if res["ok"] is False:
            v.math_ok = False
            v.issues.append(res["reason"])
        elif res["ok"] is None or (len(parts) == 1 and res["solutions"]):
            # a lone 'x = 99' is consistent with itself and proves nothing
            v.unchecked.append(res.get("reason") or f"nothing to check this against: {parts[0]}")
        elif v.math_ok is None:
            v.math_ok = True
