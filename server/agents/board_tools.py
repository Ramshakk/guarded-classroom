"""Exact whiteboard tools.

The whiteboard agent never generates images. It calls these tools, which turn
a request into precise drawing commands for the web client:
  text, title, equation (LaTeX), steps (verified maths), plot (sampled from SymPy),
  projectile (closed-form physics), reaction (curated molecule animation), highlight, clear
"""
import math
from typing import Any, Dict, List

import numpy as np
import sympy as sp

from ..control.safemath import MathSyntaxError, parse_math
from ..control.verifier import verify_steps

# Curated reactions: atoms, bonds before/after and a one-line caption.
# Coordinates are in board units (0..1). Only reactions listed here can be shown.
REACTIONS: Dict[str, Dict[str, Any]] = {
    "sodium_water": {
        "equation": r"2\,\mathrm{Na} + 2\,\mathrm{H_2O} \rightarrow 2\,\mathrm{NaOH} + \mathrm{H_2}",
        "caption": "Sodium gives its outer electron to water: hydrogen gas bubbles off and heat is released.",
        "before": [
            {"el": "Na", "x": 0.15, "y": 0.55}, {"el": "O", "x": 0.42, "y": 0.55},
            {"el": "H", "x": 0.37, "y": 0.42}, {"el": "H", "x": 0.47, "y": 0.42},
        ],
        "after": [
            {"el": "Na", "x": 0.62, "y": 0.55}, {"el": "O", "x": 0.72, "y": 0.55},
            {"el": "H", "x": 0.80, "y": 0.47}, {"el": "H", "x": 0.88, "y": 0.30},
        ],
        "bonds_before": [[1, 2], [1, 3]],
        "bonds_after": [[0, 1], [1, 2]],
        "effects": ["bubbles", "heat"],
    },
    "hydrogen_oxygen": {
        "equation": r"2\,\mathrm{H_2} + \mathrm{O_2} \rightarrow 2\,\mathrm{H_2O}",
        "caption": "Hydrogen and oxygen molecules break apart and rebuild as water, releasing energy.",
        "before": [
            {"el": "H", "x": 0.12, "y": 0.45}, {"el": "H", "x": 0.18, "y": 0.45},
            {"el": "O", "x": 0.30, "y": 0.55}, {"el": "O", "x": 0.38, "y": 0.55},
        ],
        "after": [
            {"el": "H", "x": 0.66, "y": 0.45}, {"el": "O", "x": 0.72, "y": 0.55},
            {"el": "H", "x": 0.78, "y": 0.45}, {"el": "O", "x": 0.88, "y": 0.55},
        ],
        "bonds_before": [[0, 1], [2, 3]],
        "bonds_after": [[0, 1], [1, 2]],
        "effects": ["flash"],
    },
}


def _finite(value: Any, low: float, high: float) -> float:
    """Numbers reach these tools from a model, so bound them before doing any work."""
    v = float(value)
    if not low <= v <= high:                    # also rejects nan
        raise ValueError(f"{v} is outside {low}..{high}")
    return v


def text(text: str, x: float = 0.05, y: float = 0.1, size: float = 0.06, color: str = "#1f2a44") -> Dict[str, Any]:
    return {"type": "text", "text": str(text)[:160], "x": x, "y": y, "size": size, "color": color}


def title(text: str) -> Dict[str, Any]:
    return {"type": "title", "text": str(text)[:80]}


def equation(latex: str, x: float = 0.05, y: float = 0.3, size: float = 0.08) -> Dict[str, Any]:
    return {"type": "equation", "latex": str(latex)[:200], "x": x, "y": y, "size": size}


def steps(lines: List[str], x: float = 0.05, y: float = 0.22) -> Dict[str, Any]:
    lines = [str(s) for s in lines][:8]
    check = verify_steps(lines)
    return {"type": "steps", "steps": lines, "x": x, "y": y, "verified": check["ok"] is True, "check": check}


def plot(expr: str, xmin: float = -5, xmax: float = 5, label: str = "") -> Dict[str, Any]:
    x = sp.Symbol("x")
    expr = str(expr)
    f = parse_math(expr)
    if f.free_symbols - {x}:
        raise MathSyntaxError("a plot may only use x")
    xmin, xmax = _finite(xmin, -1000, 1000), _finite(xmax, -1000, 1000)
    if xmin >= xmax:
        raise ValueError("xmin must be below xmax")
    fn = sp.lambdify(x, f, "numpy")             # safe: f is built by our own parser, not from Python source
    xs = np.linspace(xmin, xmax, 200)
    with np.errstate(all="ignore"):
        ys = np.asarray(fn(xs), dtype=float) * np.ones_like(xs)
    pts = [[round(float(a), 4), round(float(b), 4)] for a, b in zip(xs, ys) if math.isfinite(b)]
    roots = []
    if f.is_polynomial(x) and f.has(x) and sp.degree(f, x) <= 8:
        roots = sorted({float(r) for r in sp.Poly(f, x).nroots() if r.is_real and xmin <= r <= xmax})
    return {"type": "plot", "expr": expr, "label": str(label)[:80] or f"y = {expr}", "points": pts,
            "xmin": xmin, "xmax": xmax, "roots": roots}


def projectile(speed: float = 20.0, angle_deg: float = 45.0) -> Dict[str, Any]:
    """Closed-form trajectory: x = v cos(a) t, y = v sin(a) t - g t^2 / 2."""
    g = 9.81
    angle_deg = _finite(angle_deg, 1, 90)
    a = math.radians(angle_deg)
    v = _finite(speed, 0.1, 1000)
    t_flight = 2 * v * math.sin(a) / g
    ts = np.linspace(0, t_flight, 60)
    pts = [[round(v * math.cos(a) * t, 3), round(v * math.sin(a) * t - 0.5 * g * t * t, 3)] for t in ts]
    return {"type": "projectile", "points": pts, "speed": v, "angle": angle_deg,
            "range": round(v * v * math.sin(2 * a) / g, 2), "max_height": round((v * math.sin(a)) ** 2 / (2 * g), 2),
            "flight_time": round(t_flight, 2)}


def reaction(name: str) -> Dict[str, Any]:
    if name not in REACTIONS:
        raise KeyError(f"reaction '{name}' is not in the curated library")
    return dict(REACTIONS[name], type="reaction", name=name)


def highlight(index: int) -> Dict[str, Any]:
    return {"type": "highlight", "index": int(index)}


def clear() -> Dict[str, Any]:
    return {"type": "clear"}


TOOLS = {
    "board.text": text, "board.title": title, "board.equation": equation, "board.steps": steps,
    "board.plot": plot, "board.projectile": projectile, "board.reaction": reaction,
    "board.highlight": highlight, "board.clear": clear,
}
