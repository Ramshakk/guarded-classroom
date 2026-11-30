"""Procedural textures for the teachers (numpy only).

Skin is painted in MakeHuman's UV space from per-vertex region masks
(lips, cheeks, under-eyes, brows, beard), so every face gets natural colour
variation, painted eyebrows, stubble or beard shadow, and shared pore detail.
"""
import math
from functools import lru_cache
from pathlib import Path

import numpy as np

import mh

CACHE = Path(__file__).resolve().parent / "cache"


# ---------------------------------------------------------------- noise
def value_noise(size, cells, seed=0, octaves=4, persistence=0.5):
    """Tileable fractal value noise in [0,1], shape (size, size)."""
    rng = np.random.default_rng(seed)
    out = np.zeros((size, size), dtype=np.float32)
    amp, total = 1.0, 0.0
    for o in range(octaves):
        c = cells * (2 ** o)
        grid = rng.random((c, c)).astype(np.float32)
        x = np.linspace(0, c, size, endpoint=False)
        x0 = np.floor(x).astype(int)
        t = x - x0
        t = t * t * (3 - 2 * t)
        x1 = (x0 + 1) % c
        g00 = grid[np.ix_(x0, x0)]
        g10 = grid[np.ix_(x1, x0)]
        g01 = grid[np.ix_(x0, x1)]
        g11 = grid[np.ix_(x1, x1)]
        ty, tx = t[:, None], t[None, :]
        layer = (g00 * (1 - ty) * (1 - tx) + g10 * ty * (1 - tx) + g01 * (1 - ty) * tx + g11 * ty * tx)
        out += layer * amp
        total += amp
        amp *= persistence
    return out / total


def blur(img, r=2):
    """Cheap separable box blur (repeated) for masks."""
    out = img.astype(np.float32)
    for _ in range(3):
        for axis in (0, 1):
            acc = np.zeros_like(out)
            for d in range(-r, r + 1):
                acc += np.roll(out, d, axis=axis)
            out = acc / (2 * r + 1)
    return out


def normal_from_height(h, strength=2.0):
    gy, gx = np.gradient(h.astype(np.float32))
    n = np.stack([-gx * strength, -gy * strength, np.ones_like(h)], -1)
    n /= np.linalg.norm(n, axis=-1, keepdims=True)
    return (n * 0.5 + 0.5)


def to_u8(img):
    return (np.clip(img, 0, 1) * 255 + 0.5).astype(np.uint8)


# ---------------------------------------------------------------- vertex masks on the base mesh
def _gauss(d, s):
    return np.exp(-(d / s) ** 2)


@lru_cache(maxsize=1)
def vertex_masks():
    """Region masks per base vertex, computed on the neutral base mesh (Blender coords)."""
    base = mh.load_base()
    v = mh.to_blender(base["verts"])
    n = len(v)
    J = mh.joint_positions(v)
    race = {"caucasian": 1.0}
    purse = np.linalg.norm(mh.delta_to_blender(mh.expression_delta("mouth-pursing", race, n)), axis=1)
    evert = np.linalg.norm(mh.delta_to_blender(mh.expression_delta("mouth-eversion", race, n)), axis=1)
    brow = np.linalg.norm(mh.delta_to_blender(mh.expression_delta("eyebrows-left-up", race, n)), axis=1) + \
        np.linalg.norm(mh.delta_to_blender(mh.expression_delta("eyebrows-right-up", race, n)), axis=1)
    eyeL, eyeR = J["eye.L____head"], J["eye.R____head"]
    eye_z = (eyeL[2] + eyeR[2]) / 2
    face_front = v[:, 1] < (eyeL[1] + 0.06)       # in front of a plane near the ears

    lip_raw = purse + evert
    lips = np.clip((lip_raw / np.percentile(lip_raw[lip_raw > 0], 92)), 0, 1) ** 1.6
    mouth_c = v[lips > 0.6].mean(axis=0)
    # keep only the actual lip band (close to the mouth centre)
    lips *= _gauss(np.linalg.norm((v - mouth_c) * [1.0, 2.0, 2.6], axis=1), 0.03)
    lips = np.clip(lips * 1.6, 0, 1)

    cheeks = np.zeros(n)
    for e in (eyeL, eyeR):
        c = e + np.array([np.sign(e[0]) * 0.018, -0.005, -0.04])
        cheeks += _gauss(np.linalg.norm(v - c, axis=1), 0.028)
    cheeks *= face_front

    under = np.zeros(n)
    for e in (eyeL, eyeR):
        c = e + np.array([0, -0.012, -0.017])
        under += _gauss(np.linalg.norm((v - c) * [1, 1, 2.2], axis=1), 0.016)
    under *= face_front

    brows = np.clip(brow / max(brow.max(), 1e-9), 0, 1)
    brows = np.clip((brows - 0.62) / 0.25, 0, 1) * face_front * (v[:, 2] > eye_z + 0.012) * \
        (v[:, 2] < eye_z + 0.03)

    # beard: lower face in front of the ears, below the cheekbones, above the neck
    chin_z = mouth_c[2] - 0.055
    nose_base_z = mouth_c[2] + 0.025
    beard = (v[:, 2] < nose_base_z) & (v[:, 2] > chin_z - 0.035) & (v[:, 1] < eyeL[1] + 0.04) & \
        (np.abs(v[:, 0]) < 0.07)
    beard = beard.astype(float)
    beard *= np.clip((nose_base_z - v[:, 2]) / 0.02, 0, 1)                # fade at the cheek line
    beard *= 1 - _gauss(np.abs(v[:, 0]) * 0 + np.linalg.norm((v - mouth_c) * [1.4, 1, 2.2], axis=1), 0.016) * 0.0
    beard *= np.clip(1 - lips * 2.5, 0, 1)
    # neck under the jaw
    neck = (v[:, 2] < chin_z) & (v[:, 2] > chin_z - 0.05) & (np.abs(v[:, 0]) < 0.055) & (v[:, 1] < eyeL[1] + 0.03)
    beard = np.maximum(beard, neck * 0.7 * np.clip((v[:, 2] - (chin_z - 0.05)) / 0.03, 0, 1))
    mustache = beard * _gauss(np.linalg.norm((v - (mouth_c + [0, -0.004, 0.012])) * [0.8, 1, 2.4], axis=1), 0.02)

    nose_tip = _gauss(np.linalg.norm(v - (mouth_c + [0, -0.012, 0.045]), axis=1), 0.012)
    ears = np.zeros(n)
    for e in (eyeL, eyeR):
        c = np.array([np.sign(e[0]) * 0.075, e[1] + 0.07, e[2] - 0.015])
        ears += _gauss(np.linalg.norm(v - c, axis=1), 0.025)
    return {"lips": lips, "cheeks": np.clip(cheeks, 0, 1), "under": np.clip(under, 0, 1), "brows": brows,
            "beard": np.clip(beard, 0, 1), "mustache": np.clip(mustache, 0, 1), "nose": nose_tip,
            "ears": np.clip(ears, 0, 1)}


def rasterize_masks(size=2048):
    """Paint vertex masks into the body's UV space. Cached on disk (shared by all teachers)."""
    CACHE.mkdir(exist_ok=True)
    path = CACHE / f"skin_masks_{size}.npz"
    if path.exists():
        return dict(np.load(path))
    base = mh.load_base()
    masks = vertex_masks()
    names = list(masks)
    pos = mh.to_blender(base["verts"]).astype(np.float32)
    attrs = np.concatenate([np.stack([masks[k] for k in names], -1).astype(np.float32), pos], -1)   # masks + xyz
    out = np.zeros((size, size, attrs.shape[1]), dtype=np.float32)
    cover = np.zeros((size, size), dtype=np.float32)
    uvs = base["uvs"]
    for f, fu, g in zip(base["faces"], base["face_uvs"], base["face_groups"]):
        if g != "body":
            continue
        tris = [(0, 1, 2), (0, 2, 3)] if len(f) == 4 else [(0, 1, 2)]
        for a, b, c in tris:
            P = np.array([uvs[fu[a]], uvs[fu[b]], uvs[fu[c]]]) * size
            P[:, 1] = size - P[:, 1]                                           # image rows go down
            A = attrs[[f[a], f[b], f[c]]]
            x0, y0 = np.floor(P.min(0)).astype(int)
            x1, y1 = np.ceil(P.max(0)).astype(int)
            x0, y0 = max(x0, 0), max(y0, 0)
            x1, y1 = min(x1, size - 1), min(y1, size - 1)
            if x1 < x0 or y1 < y0:
                continue
            xs, ys = np.meshgrid(np.arange(x0, x1 + 1) + 0.5, np.arange(y0, y1 + 1) + 0.5)
            d = (P[1, 1] - P[2, 1]) * (P[0, 0] - P[2, 0]) + (P[2, 0] - P[1, 0]) * (P[0, 1] - P[2, 1])
            if abs(d) < 1e-9:
                continue
            l1 = ((P[1, 1] - P[2, 1]) * (xs - P[2, 0]) + (P[2, 0] - P[1, 0]) * (ys - P[2, 1])) / d
            l2 = ((P[2, 1] - P[0, 1]) * (xs - P[2, 0]) + (P[0, 0] - P[2, 0]) * (ys - P[2, 1])) / d
            l3 = 1 - l1 - l2
            inside = (l1 >= -0.02) & (l2 >= -0.02) & (l3 >= -0.02)
            if not inside.any():
                continue
            val = l1[..., None] * A[0] + l2[..., None] * A[1] + l3[..., None] * A[2]
            sub = out[y0:y1 + 1, x0:x1 + 1]
            sub[inside] = val[inside]
            cover[y0:y1 + 1, x0:x1 + 1][inside] = 1
    result = {k: blur(out[..., i], 2) for i, k in enumerate(names)}
    result["pos"] = out[..., len(names):len(names) + 3]
    result["cover"] = cover
    np.savez_compressed(path, **result)
    return result


def brow_mask(m, seed=0, thickness=1.0, arch=1.0):
    """Per-pixel eyebrow arch from the 3D position map, with strands along the brow."""
    if "brow_geo" not in m:
        base = mh.load_base()
        J = mh.joint_positions(mh.to_blender(base["verts"]))
        m["brow_geo"] = (J["eye.L____head"], J["eye.R____head"])
    eyeL, eyeR = m["brow_geo"]
    P = m["pos"]
    out = np.zeros(P.shape[:2], dtype=np.float32)
    strands = np.zeros_like(out)
    rng = np.random.default_rng(seed)
    for e in (eyeL, eyeR):
        sgn = np.sign(e[0])
        dx = (P[..., 0] - e[0]) * sgn                     # along the brow, + toward the temple
        s_ = np.clip((dx + 0.018) / 0.044, 0, 1)          # 0 inner end .. 1 outer tail
        centre_z = e[2] + 0.021 + arch * 0.008 * np.sin(np.pi * np.clip(s_ * 1.15, 0, 1)) - 0.006 * s_ ** 2
        half = (0.0042 - 0.0024 * s_) * thickness
        dz = np.abs(P[..., 2] - centre_z)
        front = P[..., 1] < e[1] + 0.03
        inside = (dx > -0.019) & (dx < 0.027) & front
        edge = np.clip(1 - (dz - half) / 0.0015, 0, 1) * inside
        edge *= np.clip((dx + 0.019) / 0.004, 0, 1) * np.clip((0.027 - dx) / 0.006, 0, 1)
        out = np.maximum(out, edge)
        ph = rng.random() * 10
        strands = np.maximum(strands, edge * (0.6 + 0.4 * np.sin(dx * 2400 + np.sin(P[..., 2] * 900 + ph) * 3) ** 2))
    return out, strands


def scalp_points(P, nape=0.06, front_lift=0.0):
    """Soft hair-bearing scalp mask for base-mesh points P (..., 3) in Blender coordinates."""
    base = mh.load_base()
    J = mh.joint_positions(mh.to_blender(base["verts"]))
    e = (J["eye.L____head"] + J["eye.R____head"]) / 2
    hc = e + np.array([0.0, 0.045, 0.012])
    x, y, z = P[..., 0], P[..., 1], P[..., 2]
    ax = np.abs(x)
    rel = np.linalg.norm(P - hc, axis=-1)
    inhead = np.clip((0.165 - rel) / 0.01, 0, 1)
    front_line = e[2] + 0.058 + front_lift + 0.012 * np.clip(1 - ax / 0.05, 0, 1)
    front = np.where(ax < 0.05, np.clip((z - front_line) / 0.004, 0, 1),
                     np.clip((z - (e[2] + 0.035 + front_lift)) / 0.004, 0, 1))
    side = np.clip((z - (e[2] + 0.018)) / 0.004, 0, 1)
    back = np.clip((z - (e[2] - nape)) / 0.008, 0, 1)
    w_front = np.clip(((e[1] + 0.05) - y) / 0.015, 0, 1)
    w_back = np.clip((y - (hc[1] + 0.02)) / 0.015, 0, 1)
    w_side = np.clip(1 - w_front - w_back, 0, 1)
    mask = (front * w_front + side * w_side + back * w_back) * inhead
    mask *= np.clip((z - (e[2] - nape - 0.03)) / 0.01, 0, 1)
    return np.clip(mask, 0, 1)


def scalp_mask(m, nape=0.06):
    """Per-pixel scalp mask in UV space."""
    return scalp_points(m["pos"], nape) * (m["cover"] > 0.5)


@lru_cache(maxsize=2)
def shared_detail(size=2048):
    """Pore/skin detail shared by all teachers: height, normal map, roughness."""
    m = rasterize_masks(size)
    pores = value_noise(size, 256, seed=11, octaves=2, persistence=0.6)
    fine = value_noise(size, 64, seed=12, octaves=4)
    height = 0.55 * pores + 0.45 * fine
    normal = normal_from_height(height, strength=3.5)
    rough = 0.52 - 0.10 * m["nose"] - 0.16 * m["lips"] + 0.06 * (fine - 0.5)
    rough = np.clip(rough, 0.25, 0.75)
    return {"normal": normal, "rough": rough, "fine": fine, "masks": m}


def skin_albedo(tone, size=2048, seed=0, lip_tint=(0.62, 0.30, 0.30), blush=0.25, brow_color=(0.08, 0.06, 0.05),
                brow_density=0.9, beard=0.0, stubble=0.0, beard_color=None, undereye=0.15, scalp_color=None,
                scalp_density=0.0):
    """tone: linear-ish RGB of the skin. Returns (size,size,3) float in [0,1] (sRGB values)."""
    det = shared_detail(size)
    m = det["masks"]
    tone = np.array(tone, dtype=np.float32)
    mottle = value_noise(size, 24, seed=seed + 3, octaves=4)
    freckle = value_noise(size, 180, seed=seed + 5, octaves=2)
    img = np.ones((size, size, 3), dtype=np.float32) * tone
    img *= (0.93 + 0.14 * mottle)[..., None]
    img *= (1 - 0.05 * np.clip((freckle - 0.62) * 6, 0, 1))[..., None]
    red = np.array([0.80, 0.40, 0.38], dtype=np.float32)
    img = img * (1 - blush * m["cheeks"][..., None]) + (img * red * 1.25) * (blush * m["cheeks"][..., None])
    img = img * (1 - 0.18 * m["ears"][..., None]) + (img * red * 1.2) * (0.18 * m["ears"][..., None])
    img = img * (1 - 0.15 * m["nose"][..., None]) + (img * red * 1.2) * (0.15 * m["nose"][..., None])
    img *= (1 - undereye * m["under"])[..., None]
    lip = np.array(lip_tint, dtype=np.float32) * (0.75 + 0.5 * tone.mean())
    lm = np.clip(m["lips"] * 1.1, 0, 1)[..., None]
    img = img * (1 - 0.85 * lm) + lip * (0.85 * lm)
    # eyebrows: per-pixel arch with strands
    shape, strand = brow_mask(m, seed=seed)
    bm = np.clip(blur(strand, 1) * 1.05 * brow_density, 0, 0.95)
    bc = np.array(brow_color, dtype=np.float32)
    img = img * (1 - bm[..., None]) + bc * bm[..., None]
    # beard shadow or short beard
    if beard > 0 or stubble > 0:
        bcol = np.array(beard_color if beard_color is not None else brow_color, dtype=np.float32)
        dots = np.clip((value_noise(size, 600, seed=seed + 9, octaves=1) - 0.4) * 3, 0, 1)
        amount = np.clip(m["beard"] * (stubble * 0.55 + beard * 0.95) + m["mustache"] * beard * 0.3, 0, 0.97)
        amount = amount * (0.65 + 0.35 * dots)
        img = img * (1 - amount[..., None]) + bcol * amount[..., None]
    # hair painted on the scalp (buzz cuts, and under every hair cap so no skin shows at the hairline)
    if scalp_color is not None and scalp_density > 0:
        sm = scalp_mask(m)
        dots = np.clip((value_noise(size, 700, seed=seed + 13, octaves=1) - 0.25) * 2.0, 0, 1)
        amt = np.clip(sm * scalp_density * (0.7 + 0.3 * dots), 0, 0.98)
        img = img * (1 - amt[..., None]) + np.array(scalp_color, dtype=np.float32) * amt[..., None]
    # fill unpainted UV gutters with the tone to avoid seams
    img[m["cover"] < 0.5] = tone
    return np.clip(img, 0, 1)


# ---------------------------------------------------------------- eyes
def eye_texture(iris=(0.30, 0.18, 0.08), size=512, seed=0):
    """Equirectangular eyeball map; the iris sits at the top pole (v -> 1)."""
    h, w = size, size * 2
    v = np.linspace(1, 0, h)[:, None] * np.ones((1, w))             # 1 at top row
    u = np.linspace(0, 1, w)[None, :] * np.ones((h, 1))
    polar = (1 - v) * math.pi                                       # 0 at the front pole
    img = np.ones((h, w, 3), dtype=np.float32) * np.array([0.93, 0.91, 0.88])
    veins = value_noise(512, 40, seed=seed, octaves=3)
    veins = np.array(np.resize(veins, (h, w)))
    edge = np.clip((polar - 0.9) / 1.2, 0, 1)
    img = img * (1 - 0.25 * edge[..., None]) + np.array([0.85, 0.55, 0.55]) * (0.25 * edge[..., None])
    img -= (np.clip((veins - 0.7) * 3, 0, 1) * edge * 0.15)[..., None]
    iris_r, pupil_r = 0.54, 0.2
    ang = u * 2 * math.pi
    fib = 0.5 + 0.5 * np.sin(ang * 90 + np.sin(ang * 13) * 2) * np.cos(polar * 40)
    ir = np.array(iris, dtype=np.float32)
    inside = polar < iris_r
    t = polar / iris_r
    col = ir[None, None, :] * (0.65 + 0.55 * fib[..., None]) * (0.75 + 0.4 * t[..., None])
    col = col * (1 - 0.6 * np.clip((t - 0.82) / 0.18, 0, 1)[..., None])  # dark limbal ring
    img[inside] = col[inside]
    img[polar < pupil_r] = 0.02
    return np.clip(img, 0, 1)


# ---------------------------------------------------------------- hair
def hair_texture(color, size=1024, seed=0, highlight=0.25, alpha_ends=True):
    """RGBA strand texture. Strands run along v (rows = length)."""
    rng = np.random.default_rng(seed)
    c = np.array(color, dtype=np.float32)
    x = np.arange(size)
    strands = np.zeros(size, dtype=np.float32)
    for f, a in ((7, 0.10), (23, 0.18), (71, 0.25), (197, 0.25), (433, 0.22)):
        strands += a * np.sin(2 * math.pi * (x * f / size + rng.random()))
    strands = (strands - strands.min()) / (np.ptp(strands) + 1e-9)
    clumps = value_noise(size, 16, seed=seed + 1, octaves=3)
    shade = 0.62 + 0.55 * strands[None, :] * (0.7 + 0.3 * clumps)
    v = np.linspace(0, 1, size)[:, None]
    shade = shade * (0.85 + 0.25 * np.sin(v * 6 + clumps * 3))
    lum = float(np.mean(c))
    lift = np.array([0.10, 0.075, 0.055]) * max(0.0, 0.25 - lum) * 4      # dark hair still shows strand highlights
    img = c * shade[..., None] + lift * (strands[None, :, None] ** 3) * (0.6 + 0.4 * clumps[..., None])
    img = np.clip(img * (1 + highlight * (strands[None, :, None] > 0.8)), 0, 1)
    alpha = np.ones((size, size), dtype=np.float32)
    if alpha_ends:
        jitter = value_noise(size, 64, seed=seed + 4, octaves=2)[0:1, :]
        length = 0.80 + 0.16 * jitter
        tips = np.clip((v - length) / 0.10, 0, 1)
        alpha = np.clip(1 - tips * (1.3 - 0.6 * strands[None, :]), 0, 1)
    return np.dstack([img, alpha])


# ---------------------------------------------------------------- fabrics
def fabric(kind, color, size=1024, seed=0, accent=None):
    rng = np.random.default_rng(seed)
    c = np.array(color, dtype=np.float32)
    y, x = np.mgrid[0:size, 0:size].astype(np.float32)
    n = value_noise(size, 32, seed=seed, octaves=3)
    if kind == "weave":          # shirts, blazers: fine twill
        pat = 0.5 + 0.5 * np.sin((x + y) * 2 * math.pi / 6) * np.sin((x - y) * 2 * math.pi / 9)
        shade = 0.88 + 0.08 * pat + 0.08 * (n - 0.5)
    elif kind == "knit":         # cardigans
        pat = np.abs(np.sin(x * 2 * math.pi / 10)) * (0.6 + 0.4 * np.abs(np.sin(y * 2 * math.pi / 14 + x * 0.3)))
        shade = 0.8 + 0.2 * pat + 0.06 * (n - 0.5)
    elif kind == "denim":
        pat = 0.5 + 0.5 * np.sin((x * 0.7 + y) * 2 * math.pi / 5)
        shade = 0.8 + 0.15 * pat + 0.12 * (n - 0.5)
    elif kind == "lawn_print":   # printed cotton for kameez / dupatta
        a = np.array(accent if accent is not None else (0.95, 0.85, 0.6), dtype=np.float32)
        motif = (np.sin(x * 2 * math.pi / 128) * np.sin(y * 2 * math.pi / 128)) > 0.55
        petals = (np.sin(np.hypot((x % 128) - 64, (y % 128) - 64) * 0.35) > 0.6) & motif
        base = np.ones((size, size, 3), dtype=np.float32) * c * (0.92 + 0.08 * n[..., None])
        base[petals] = a * (0.9 + 0.1 * n[petals][..., None])
        border = (y % 512) < 26
        base[border] = a * 0.85
        return np.clip(base, 0, 1)
    elif kind == "silk":         # hijab, scarf
        shade = 0.9 + 0.1 * np.sin(x * 2 * math.pi / 3) * 0.2 + 0.1 * (n - 0.5)
    else:
        shade = 0.9 + 0.1 * (n - 0.5)
    return np.clip(c * shade[..., None], 0, 1)


def leather(color, size=512, seed=0):
    n = value_noise(size, 48, seed=seed, octaves=4)
    return np.clip(np.array(color, dtype=np.float32) * (0.85 + 0.3 * n)[..., None], 0, 1)
