"""MakeHuman base mesh loader and morph engine (numpy only, no Blender needed).

Uses the CC0 MakeHuman 1.x assets in blender/makehuman_data:
  base.obj                   base mesh with helper geometry (eyes, teeth, lashes, hair/tights/skirt shells)
  targets/**/*.target        morph targets ("index dx dy dz", decimetres)
  default.mhskel / .mhw      163-bone rig and skin weights

Coordinates returned by `to_blender` are metres, Blender Z-up, facing -Y.
"""
import json
import math
import random
from functools import lru_cache
from pathlib import Path

import numpy as np

DATA = Path(__file__).resolve().parent / "makehuman_data"


# ---------------------------------------------------------------- base mesh
@lru_cache(maxsize=1)
def load_base():
    verts, uvs, faces, face_uvs, face_groups = [], [], [], [], []
    group = "body"
    groups = []
    with open(DATA / "base.obj", encoding="utf-8") as fh:
        for line in fh:
            if line.startswith("v "):
                verts.append([float(x) for x in line.split()[1:4]])
            elif line.startswith("vt "):
                uvs.append([float(x) for x in line.split()[1:3]])
            elif line.startswith("g "):
                group = line.split(maxsplit=1)[1].strip()
                if group not in groups:
                    groups.append(group)
            elif line.startswith("f "):
                vi, ti = [], []
                for tok in line.split()[1:]:
                    p = tok.split("/")
                    vi.append(int(p[0]) - 1)
                    ti.append(int(p[1]) - 1 if len(p) > 1 and p[1] else -1)
                faces.append(vi)
                face_uvs.append(ti)
                face_groups.append(group)
    return {
        "verts": np.array(verts, dtype=np.float64),
        "uvs": np.array(uvs, dtype=np.float64),
        "faces": faces,
        "face_uvs": face_uvs,
        "face_groups": face_groups,
        "groups": groups,
    }


def group_vertices(group_prefix):
    base = load_base()
    vs = set()
    for f, g in zip(base["faces"], base["face_groups"]):
        if g.startswith(group_prefix):
            vs.update(f)
    return np.array(sorted(vs), dtype=np.int64)


# ---------------------------------------------------------------- targets
@lru_cache(maxsize=4096)
def load_target(rel):
    """Returns (indices, deltas) for a target path relative to targets/."""
    path = DATA / "targets" / rel
    idx, d = [], []
    with open(path, encoding="utf-8") as fh:
        for line in fh:
            if not line.strip() or line.startswith("#"):
                continue
            p = line.split()
            idx.append(int(p[0]))
            d.append([float(p[1]), float(p[2]), float(p[3])])
    return np.array(idx, dtype=np.int64), np.array(d, dtype=np.float64).reshape(-1, 3)


def apply_target(verts, rel, weight):
    if abs(weight) < 1e-6:
        return
    idx, d = load_target(rel)
    verts[idx] += d * weight


def target_delta(rel, n):
    """Full (n,3) delta array for a target."""
    out = np.zeros((n, 3))
    idx, d = load_target(rel)
    out[idx] = d
    return out


# ---------------------------------------------------------------- macro modifiers
def _knots(value, knots, names):
    """Piecewise-linear weights between named knots."""
    w = {n: 0.0 for n in names}
    value = min(max(value, knots[0]), knots[-1])
    for i in range(len(knots) - 1):
        a, b = knots[i], knots[i + 1]
        if a <= value <= b:
            t = 0.0 if b == a else (value - a) / (b - a)
            w[names[i]] += 1 - t
            w[names[i + 1]] += t
            break
    return w


def age_value(years):
    if years < 11:
        return (years - 1) / (11 - 1) * 0.1875
    if years < 25:
        return 0.1875 + (years - 11) / (25 - 11) * (0.5 - 0.1875)
    return 0.5 + (years - 25) / (90 - 25) * 0.5


def macro_targets(gender, age_years, muscle, weight, height, race):
    """List of (target_rel_path, weight) for MakeHuman's macro system.

    gender 0 = female .. 1 = male; muscle/weight 0..1 (0.5 average);
    height -1..1; race = {"african": a, "asian": b, "caucasian": c} (sums to 1).
    """
    g = {"female": 1 - gender, "male": gender}
    a = _knots(age_value(age_years), [0, 0.1875, 0.5, 1], ["baby", "child", "young", "old"])
    m = _knots(muscle, [0, 0.5, 1], ["minmuscle", "averagemuscle", "maxmuscle"])
    w = _knots(weight, [0, 0.5, 1], ["minweight", "averageweight", "maxweight"])
    out = []
    for gk, gv in g.items():
        for ak, av in a.items():
            if gv * av < 1e-6:
                continue
            for mk, mv in m.items():
                for wk, wv in w.items():
                    k = gv * av * mv * wv
                    if k < 1e-6:
                        continue
                    out.append((f"macrodetails/universal-{gk}-{ak}-{mk}-{wk}.target", k))
                    if abs(height) > 1e-3:
                        hk = "maxheight" if height > 0 else "minheight"
                        out.append((f"macrodetails/height/{gk}-{ak}-{mk}-{wk}-{hk}.target", k * abs(height)))
            for rk, rv in race.items():
                if rv * gv * av > 1e-6:
                    out.append((f"macrodetails/{rk}-{gk}-{ak}.target", rv * gv * av))
    return out


# Face detail targets used to give every teacher an individual face.
DETAIL_PAIRS = [
    ("nose/nose-trans-up|down", 0.4), ("nose/nose-scale-horiz-incr|decr", 0.45),
    ("nose/nose-scale-vert-incr|decr", 0.35), ("nose/nose-point-width-incr|decr", 0.4),
    ("mouth/mouth-scale-horiz-incr|decr", 0.4), ("mouth/mouth-lowerlip-volume-incr|decr", 0.5),
    ("mouth/mouth-upperlip-volume-incr|decr", 0.45), ("chin/chin-width-incr|decr", 0.4),
    ("chin/chin-prominent-incr|decr", 0.35), ("cheek/l-cheek-bones-incr|decr", 0.4),
    ("eyes/l-eye-scale-incr|decr", 0.25), ("eyebrows/eyebrows-trans-up|down", 0.3),
    ("head/head-age-incr|decr", 0.25), ("forehead/forehead-trans-forward|backward", 0.3),
]


def detail_targets(seed, strength=1.0, extra=None):
    """Deterministic small random facial variations, mirrored left/right."""
    rnd = random.Random(seed)
    out = []
    for spec, amp in DETAIL_PAIRS:
        folder_file, alt = spec.split("|")
        folder, name = folder_file.split("/")
        incr_suffix = name.rsplit("-", 1)[1]
        v = rnd.uniform(-amp, amp) * strength
        name_pos = name
        name_neg = name.rsplit("-", 1)[0] + "-" + alt
        chosen = name_pos if v > 0 else name_neg
        for side in (["l-", "r-"] if name.startswith("l-") else [""]):
            fname = chosen.replace("l-", side, 1) if side else chosen
            rel = f"{folder}/{fname}.target"
            if (DATA / "targets" / rel).exists():
                out.append((rel, abs(v)))
    for rel, v in (extra or {}).items():
        out.append((rel, v))
    return out


def morph(params):
    """Return morphed base vertices (decimetres, MakeHuman Y-up)."""
    base = load_base()
    v = base["verts"].copy()
    race = params["race"]
    for rel, w in macro_targets(params["gender"], params["age"], params.get("muscle", 0.5),
                                params.get("weight", 0.5), params.get("height", 0.0), race):
        apply_target(v, rel, w)
    for rel, w in detail_targets(params.get("seed", 0), params.get("detail", 1.0), params.get("targets")):
        apply_target(v, rel, w)
    return v


def expression_delta(unit, race, n):
    """Expression unit delta blended across the three ethnic variants."""
    d = np.zeros((n, 3))
    for rk, rv in race.items():
        if rv > 1e-6:
            d += rv * target_delta(f"expression/units/{rk}/{unit}.target", n)
    return d


# ---------------------------------------------------------------- coordinate conversion
def to_blender(v):
    """MakeHuman (Y-up, decimetres, facing +Z) -> Blender (Z-up, metres, facing -Y)."""
    out = np.empty_like(v)
    out[:, 0] = v[:, 0] * 0.1
    out[:, 1] = -v[:, 2] * 0.1
    out[:, 2] = v[:, 1] * 0.1
    return out


def delta_to_blender(d):
    out = np.empty_like(d)
    out[:, 0] = d[:, 0] * 0.1
    out[:, 1] = -d[:, 2] * 0.1
    out[:, 2] = d[:, 1] * 0.1
    return out


# ---------------------------------------------------------------- rig
@lru_cache(maxsize=1)
def load_skeleton():
    return json.loads((DATA / "default.mhskel").read_text(encoding="utf-8"))


@lru_cache(maxsize=1)
def load_weights():
    return json.loads((DATA / "default_weights.mhw").read_text(encoding="utf-8"))["weights"]


def joint_positions(verts_bl):
    sk = load_skeleton()
    return {name: verts_bl[idx].mean(axis=0) for name, idx in sk["joints"].items()}
