"""
Guarded Classroom v2: classroom with Cycles-baked lighting.

Builds a detailed classroom (no teacher: teachers are separate GLBs) and bakes
global illumination into lightmaps with Cycles:
  web/assets/classroom.glb            geometry, albedo textures, UVMap + Lightmap UV sets
  web/assets/lightmaps/<group>.png    baked irradiance per group (shell, furniture, board)

In the browser, room surfaces render as albedo x lightmap (soft bounce light,
window light, contact shadows) and only the teacher is lit live.

    python blender/build_classroom.py [--samples 96] [--lm 2048] [--preview docs/preview.png]
    blender -b --python blender/build_classroom.py -- --samples 96
"""
import argparse
import json
import math
import os
import sys
from pathlib import Path

import bpy
import bmesh  # noqa: F401
import numpy as np
from mathutils import Vector

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import texgen  # noqa: E402

ASSETS = HERE.parent / "web" / "assets"
ROOM_W, ROOM_D, ROOM_H = 10.0, 9.0, 3.1
BACK_Y = 1.2
GROUPS = {}          # object name -> lightmap group


def parse_args():
    argv = sys.argv[sys.argv.index("--") + 1:] if "--" in sys.argv else sys.argv[1:]
    p = argparse.ArgumentParser()
    p.add_argument("--samples", type=int, default=96)
    p.add_argument("--lm", type=int, default=1024)
    p.add_argument("--preview", default="")
    return p.parse_args(argv)


# ------------------------------------------------------------------ helpers
def reset():
    bpy.ops.wm.read_factory_settings(use_empty=True)
    return bpy.context.scene


def np_image(name, arr):
    h, w = arr.shape[:2]
    img = bpy.data.images.new(name, w, h, alpha=False)
    px = np.ones((h, w, 4), dtype=np.float32)
    px[..., :3] = arr[..., :3]
    img.pixels.foreach_set(px[::-1].ravel())
    img.pack()
    return img


_M = {}


def mat(name, color=(0.8, 0.8, 0.8), rough=0.6, metal=0.0, image=None, uv_scale=None, emit=None, emit_strength=0.0):
    if name in _M:
        return _M[name]
    m = bpy.data.materials.new(name)
    m.use_nodes = True
    nt = m.node_tree
    b = nt.nodes["Principled BSDF"]
    b.inputs["Base Color"].default_value = (*color, 1)
    b.inputs["Roughness"].default_value = rough
    b.inputs["Metallic"].default_value = metal
    if emit is not None:
        b.inputs["Emission Color"].default_value = (*emit, 1)
        b.inputs["Emission Strength"].default_value = emit_strength
    if image is not None:
        t = nt.nodes.new("ShaderNodeTexImage")
        t.image = image
        if uv_scale:
            uvn = nt.nodes.new("ShaderNodeUVMap")
            uvn.uv_map = "UVMap"
            mp = nt.nodes.new("ShaderNodeMapping")
            mp.inputs["Scale"].default_value = (uv_scale[0], uv_scale[1], 1)
            nt.links.new(uvn.outputs["UV"], mp.inputs["Vector"])
            nt.links.new(mp.outputs["Vector"], t.inputs["Vector"])
        else:
            uvn = nt.nodes.new("ShaderNodeUVMap")
            uvn.uv_map = "UVMap"
            nt.links.new(uvn.outputs["UV"], t.inputs["Vector"])
        nt.links.new(t.outputs["Color"], b.inputs["Base Color"])
    _M[name] = m
    return m


def finish(o, material, group, name):
    o.name = name
    o.data.materials.clear()
    o.data.materials.append(material)
    GROUPS[o.name] = group
    return o


def box(name, size, loc, material, group="furniture", bevel=0.0, rot=(0, 0, 0)):
    bpy.ops.mesh.primitive_cube_add(size=1.0, location=loc, rotation=rot)
    o = bpy.context.active_object
    o.scale = size
    bpy.ops.object.transform_apply(location=False, rotation=True, scale=True)
    if bevel:
        m = o.modifiers.new("b", "BEVEL")
        m.width, m.segments = bevel, 2
    bpy.ops.object.shade_flat()
    return finish(o, material, group, name)


def cyl(name, r, depth, loc, material, group="furniture", verts=24, rot=(0, 0, 0), scale=(1, 1, 1)):
    bpy.ops.mesh.primitive_cylinder_add(vertices=verts, radius=r, depth=depth, location=loc, rotation=rot)
    o = bpy.context.active_object
    o.scale = scale
    bpy.ops.object.transform_apply(location=False, rotation=True, scale=True)
    bpy.ops.object.shade_smooth()
    return finish(o, material, group, name)


def sphere(name, r, loc, material, group="furniture", scale=(1, 1, 1)):
    bpy.ops.mesh.primitive_uv_sphere_add(segments=20, ring_count=12, radius=r, location=loc)
    o = bpy.context.active_object
    o.scale = scale
    bpy.ops.object.transform_apply(scale=True)
    bpy.ops.object.shade_smooth()
    return finish(o, material, group, name)


def plane(name, w, h, loc, material, rot=(0, 0, 0), group="shell", uv_tile=None):
    bpy.ops.mesh.primitive_plane_add(size=1.0, location=loc, rotation=rot)
    o = bpy.context.active_object
    o.scale = (w, h, 1)
    bpy.ops.object.transform_apply(location=False, rotation=True, scale=True)
    if uv_tile:
        for lp in o.data.uv_layers.active.data:
            lp.uv = (lp.uv[0] * uv_tile[0], lp.uv[1] * uv_tile[1])
    return finish(o, material, group, name)


# ------------------------------------------------------------------ textures
def tex_floor():
    def f(size=1024):
        y, x = np.mgrid[0:size, 0:size] / size
        planks = 6
        row = np.floor(y * planks)
        off = (row * 0.37) % 1
        u = (x + off) % 1
        seam = ((y * planks) % 1 < 0.012) | ((u * 2) % 1 < 0.004)
        rnd = (np.sin(row * 12.9898) * 43758.5453) % 1
        n = texgen.value_noise(size, 16, seed=3, octaves=4)
        grain = 0.05 * np.sin(u * 160 + n * 6 + row)
        tone = 0.86 + 0.18 * rnd
        img = np.stack([0.56 * tone, 0.38 * tone, 0.24 * tone], -1) + grain[..., None] * 0.6
        img[seam] *= 0.55
        return np.clip(img, 0, 1)
    return np_image("tex_floor", f())


def tex_wall():
    n = texgen.value_noise(512, 32, seed=5, octaves=4)
    return np_image("tex_wall", np.clip(np.stack([0.90 + 0.03 * n, 0.88 + 0.03 * n, 0.83 + 0.03 * n], -1), 0, 1))


def tex_ceiling():
    size = 512
    y, x = np.mgrid[0:size, 0:size]
    n = texgen.value_noise(size, 64, seed=8, octaves=2)
    img = np.ones((size, size, 3)) * (0.93 + 0.03 * n)[..., None]
    grid = (x % 256 < 4) | (y % 256 < 4)
    img[grid] = 0.78
    return np_image("tex_ceiling", img)


def tex_wood(seed=1, base=(0.50, 0.34, 0.21)):
    size = 512
    y, x = np.mgrid[0:size, 0:size] / size
    n = texgen.value_noise(size, 8, seed=seed, octaves=4)
    rings = 0.5 + 0.5 * np.sin((x * 30 + n * 8) * math.pi)
    img = np.array(base) * (0.85 + 0.2 * rings)[..., None]
    return np_image(f"tex_wood{seed}", np.clip(img, 0, 1))


def tex_sky():
    """Window view: sky gradient, distant trees and a playground fence."""
    w, h = 1024, 512
    y, x = np.mgrid[0:h, 0:w].astype(np.float32)
    y, x = y / h, x / w
    sky = np.stack([0.62 + 0.25 * y, 0.78 + 0.15 * y, 0.98 - 0.05 * y], -1)
    n = texgen.value_noise(1024, 12, seed=21, octaves=4)[:h, :w]
    tree_line = 0.55 + 0.12 * n
    trees = y > tree_line
    sky[trees] = np.stack([0.28 + 0.1 * n, 0.45 + 0.12 * n, 0.25 + 0.05 * n], -1)[trees]
    grass = y > 0.82
    sky[grass] = np.array([0.42, 0.62, 0.30]) * (0.9 + 0.2 * n[grass])[..., None]
    clouds = (n > 0.62) & (y < 0.4)
    sky[clouds] = sky[clouds] * 0.5 + 0.5
    return np_image("tex_sky", np.clip(sky, 0, 1))


def tex_cork():
    n = texgen.value_noise(512, 96, seed=31, octaves=3)
    return np_image("tex_cork", np.clip(np.array([0.66, 0.48, 0.30]) * (0.8 + 0.35 * n)[..., None], 0, 1))


# ------------------------------------------------------------------ room
def build_room():
    floor = mat("Floor", image=tex_floor(), rough=0.45)
    wall = mat("Wall", image=tex_wall(), rough=0.9)
    lower = mat("WallLower", (0.46, 0.58, 0.62), rough=0.8)
    ceil = mat("Ceiling", image=tex_ceiling(), rough=0.95)
    skirt = mat("Skirting", (0.92, 0.92, 0.9), rough=0.5)
    cy = BACK_Y - ROOM_D / 2
    plane("Floor", ROOM_W, ROOM_D, (0, cy, 0), floor, uv_tile=(ROOM_W / 2.4, ROOM_D / 2.4))
    plane("Ceiling", ROOM_W, ROOM_D, (0, cy, ROOM_H), ceil, rot=(math.pi, 0, 0), uv_tile=(ROOM_W / 1.2, ROOM_D / 1.2))
    for nm, w, loc, rot in (("Back", ROOM_W, (0, BACK_Y, 0), (math.pi / 2, 0, 0)),
                            ("Left", ROOM_D, (-ROOM_W / 2, cy, 0), (math.pi / 2, 0, math.pi / 2)),
                            ("Right", ROOM_D, (ROOM_W / 2, cy, 0), (math.pi / 2, 0, -math.pi / 2)),
                            ("Front", ROOM_W, (0, cy - ROOM_D / 2, 0), (math.pi / 2, 0, math.pi))):
        upper_h, lower_h = ROOM_H - 0.95, 0.95
        x, y, _ = loc
        plane(f"Wall_{nm}", w, upper_h, (x, y, lower_h + upper_h / 2), wall, rot=rot, uv_tile=(w / 2, upper_h / 2))
        plane(f"WallLower_{nm}", w, lower_h, (x, y, lower_h / 2), lower, rot=rot)
    box("Skirting_Back", (ROOM_W, 0.025, 0.1), (0, BACK_Y - 0.0125, 0.05), skirt, "shell")
    box("Rail_Back", (ROOM_W, 0.03, 0.04), (0, BACK_Y - 0.015, 0.95), skirt, "shell")
    box("Rail_Right", (0.03, ROOM_D, 0.04), (ROOM_W / 2 - 0.015, cy, 0.95), skirt, "shell")
    panel = mat("LightPanel", (1, 1, 1), rough=0.3, emit=(1.0, 0.97, 0.92), emit_strength=3.0)
    frame = mat("PanelFrame", (0.85, 0.85, 0.85), rough=0.4)
    for i, x in enumerate((-2.6, 0.0, 2.6)):
        for j, y in enumerate((-0.8, -3.6, -6.4)):
            box(f"LightPanel_{i}_{j}", (1.18, 0.58, 0.02), (x, y, ROOM_H - 0.012), panel, "emit")
            box(f"LightFrame_{i}_{j}", (1.24, 0.64, 0.015), (x, y, ROOM_H - 0.006), frame, "shell")


def build_windows():
    frame = mat("WindowFrame", (0.95, 0.95, 0.95), rough=0.35)
    sky = mat("WindowView", (1, 1, 1), rough=1.0, image=tex_sky(), emit=(0.0, 0.0, 0.0))
    # emission through the texture so the view lights the room in the bake
    nt = sky.node_tree
    b = nt.nodes["Principled BSDF"]
    t = next(n for n in nt.nodes if n.type == "TEX_IMAGE")
    nt.links.new(t.outputs["Color"], b.inputs["Emission Color"])
    b.inputs["Emission Strength"].default_value = 2.5
    sill = mat("Sill", (0.9, 0.9, 0.88), rough=0.4)
    rad = mat("Radiator", (0.93, 0.93, 0.92), rough=0.45)
    x = -ROOM_W / 2
    for i, y in enumerate((-1.0, -3.8, -6.6)):
        plane(f"WindowView_{i}", 2.2, 1.45, (x - 0.05, y, 1.78), sky, rot=(math.pi / 2, 0, math.pi / 2), group="emit")
        parts = [(0, 0.76, 2.34, 0.07), (0, -0.76, 2.34, 0.07), (-1.135, 0, 0.07, 1.6), (1.135, 0, 0.07, 1.6),
                 (0, 0, 0.05, 1.5)]
        for k, (dy, dz, sy, sz) in enumerate(parts):
            box(f"WinFrame_{i}_{k}", (0.12, sy, sz), (x + 0.04, y + dy, 1.78 + dz), frame, "furniture")
        box(f"Sill_{i}", (0.26, 2.4, 0.04), (x + 0.12, y, 1.0), sill, "furniture", bevel=0.01)
        box(f"Radiator_{i}", (0.08, 1.4, 0.55), (x + 0.1, y, 0.48), rad, "furniture", bevel=0.01)
        for f in range(12):
            box(f"RadFin_{i}_{f}", (0.1, 0.03, 0.52), (x + 0.1, y - 0.66 + f * 0.12, 0.48), rad, "furniture")


def build_board():
    alu = mat("Board_Aluminium", (0.78, 0.79, 0.80), rough=0.3, metal=0.85)
    surface = mat("WhiteboardSurface", (0.97, 0.97, 0.96), rough=0.25)
    W, H, cz, cx = 3.4, 1.7, 1.62, -0.6
    y = BACK_Y - 0.03
    plane("WhiteboardScreen", W, H, (cx, y - 0.012, cz), surface, rot=(math.pi / 2, 0, 0), group="board")
    t = 0.05
    box("Board_FrameTop", (W + 2 * t, 0.05, t), (cx, y, cz + H / 2 + t / 2), alu, bevel=0.008)
    box("Board_FrameBottom", (W + 2 * t, 0.05, t), (cx, y, cz - H / 2 - t / 2), alu, bevel=0.008)
    box("Board_FrameLeft", (t, 0.05, H), (cx - W / 2 - t / 2, y, cz), alu, bevel=0.008)
    box("Board_FrameRight", (t, 0.05, H), (cx + W / 2 + t / 2, y, cz), alu, bevel=0.008)
    box("Board_Tray", (W * 0.8, 0.1, 0.025), (cx, y - 0.06, cz - H / 2 - 0.07), alu, bevel=0.005)
    for i, c in enumerate([(0.1, 0.1, 0.1), (0.1, 0.25, 0.75), (0.75, 0.12, 0.12), (0.1, 0.55, 0.25)]):
        cyl(f"Marker_{i}", 0.011, 0.13, (cx - 0.8 + i * 0.18, y - 0.07, cz - H / 2 - 0.045), mat(f"Marker_{i}", c),
            verts=12, rot=(0, math.pi / 2, 0))


def build_furniture():
    wood = mat("DeskWood", image=tex_wood(1), rough=0.45)
    lightwood = mat("LightWood", image=tex_wood(2, (0.72, 0.56, 0.38)), rough=0.5)
    steel = mat("Steel", (0.30, 0.31, 0.33), rough=0.35, metal=0.8)
    chair = mat("ChairShell", (0.18, 0.36, 0.55), rough=0.5)
    # teacher's desk (left of the board)
    dx, dy = -3.55, 0.25
    box("TDesk_Top", (1.5, 0.75, 0.04), (dx, dy, 0.76), wood, bevel=0.008)
    box("TDesk_Modesty", (1.44, 0.025, 0.55), (dx, dy - 0.33, 0.45), wood)
    for sx in (-0.72, 0.72):
        box(f"TDesk_Side_{sx}", (0.03, 0.7, 0.74), (dx + sx, dy, 0.37), wood)
    lap = mat("Laptop", (0.16, 0.17, 0.19), rough=0.35, metal=0.5)
    box("Laptop_Base", (0.34, 0.24, 0.015), (dx + 0.35, dy, 0.79), lap, bevel=0.003)
    box("Laptop_Lid", (0.34, 0.012, 0.23), (dx + 0.35, dy + 0.12, 0.905), lap, bevel=0.003)
    for i, c in enumerate([(0.62, 0.15, 0.15), (0.15, 0.30, 0.58), (0.85, 0.65, 0.20), (0.2, 0.5, 0.3)]):
        box(f"DeskBook_{i}", (0.22, 0.30, 0.035), (dx - 0.4, dy + 0.05, 0.795 + i * 0.037), mat(f"Book{i}", c), bevel=0.003)
    mug = mat("Mug", (0.85, 0.2, 0.18), rough=0.3)
    cyl("Mug", 0.04, 0.1, (dx - 0.05, dy - 0.15, 0.83), mug, verts=16)
    # globe
    globe = mat("Globe", (0.25, 0.45, 0.70), rough=0.4)
    cyl("Globe_Stand", 0.06, 0.03, (dx + 0.6, dy + 0.15, 0.795), steel, verts=16)
    sphere("Globe", 0.13, (dx + 0.6, dy + 0.15, 0.98), globe)
    # teacher's chair
    cyl("TChair_Base", 0.28, 0.03, (dx, dy + 0.65, 0.08), steel, verts=5)
    cyl("TChair_Post", 0.025, 0.36, (dx, dy + 0.65, 0.27), steel, verts=12)
    box("TChair_Seat", (0.5, 0.48, 0.08), (dx, dy + 0.65, 0.48), chair, bevel=0.03)
    box("TChair_Back", (0.48, 0.07, 0.55), (dx, dy + 0.9, 0.82), chair, bevel=0.03)
    # bookshelf (right wall)
    sx = ROOM_W / 2 - 0.2
    for i in range(5):
        box(f"Shelf_{i}", (0.34, 1.8, 0.03), (sx, -1.7, 0.05 + i * 0.44), lightwood)
    box("Shelf_Back", (0.03, 1.8, 1.85), (sx + 0.16, -1.7, 0.92), lightwood)
    for side in (-0.9, 0.9):
        box(f"Shelf_Side_{side}", (0.34, 0.03, 1.85), (sx, -1.7 + side, 0.92), lightwood)
    cols = [(0.6, 0.2, 0.2), (0.2, 0.35, 0.6), (0.85, 0.7, 0.25), (0.25, 0.5, 0.3), (0.5, 0.3, 0.55), (0.9, 0.9, 0.85)]
    for i in range(4):
        x0 = -2.55
        j = 0
        while x0 < -0.9:
            h = 0.25 + 0.07 * ((i * 7 + j * 3) % 3)
            wdt = 0.035 + 0.012 * ((i + j * 5) % 3)
            box(f"Book_{i}_{j}", (0.22, wdt, h), (sx, x0 + wdt / 2, 0.065 + i * 0.44 + h / 2),
                mat(f"BookC{(i + j) % 6}", cols[(i + j) % 6], rough=0.7))
            x0 += wdt + 0.004
            j += 1
    # plant
    pot = mat("Pot", (0.78, 0.42, 0.28), rough=0.7)
    leaf = mat("Leaf", (0.16, 0.42, 0.18), rough=0.6)
    cyl("Plant_Pot", 0.18, 0.4, (4.3, 0.55, 0.2), pot)
    for i, (ox, oy, oz, r) in enumerate([(0, 0, 0.62, 0.28), (0.15, 0.05, 0.85, 0.2), (-0.12, -0.05, 0.92, 0.18),
                                         (0.02, 0.1, 1.08, 0.15), (-0.1, 0.12, 0.75, 0.2)]):
        sphere(f"Plant_Leaf_{i}", r, (4.3 + ox, 0.55 + oy, oz), leaf)
    # clock and notice board
    face = mat("ClockFace", (0.97, 0.97, 0.95), rough=0.4)
    rim = mat("ClockRim", (0.12, 0.12, 0.13), rough=0.4, metal=0.5)
    cyl("Clock_Rim", 0.2, 0.05, (2.4, BACK_Y - 0.03, 2.62), rim, rot=(math.pi / 2, 0, 0), verts=32)
    cyl("Clock_Face", 0.18, 0.052, (2.4, BACK_Y - 0.032, 2.62), face, rot=(math.pi / 2, 0, 0), verts=32)
    hand = mat("ClockHand", (0.08, 0.08, 0.08))
    box("Clock_HandH", (0.012, 0.01, 0.1), (2.4, BACK_Y - 0.062, 2.66), hand)
    box("Clock_HandM", (0.13, 0.01, 0.01), (2.46, BACK_Y - 0.062, 2.62), hand)
    cork = mat("Cork", image=tex_cork(), rough=0.9)
    box("Notice_Board", (1.5, 0.03, 1.0), (2.9, BACK_Y - 0.015, 1.65), cork, "furniture")
    box("Notice_Frame", (1.56, 0.025, 1.06), (2.9, BACK_Y - 0.008, 1.65), lightwood)
    paper_cols = [(0.98, 0.98, 0.96), (0.98, 0.92, 0.55), (0.75, 0.88, 0.98), (0.98, 0.78, 0.80)]
    for k, (px, pz, w, h) in enumerate([(-0.5, 0.2, 0.3, 0.4), (-0.1, 0.25, 0.25, 0.32), (0.3, 0.22, 0.4, 0.3),
                                        (-0.35, -0.25, 0.35, 0.3), (0.15, -0.2, 0.3, 0.38), (0.52, -0.25, 0.2, 0.25)]):
        box(f"Paper_{k}", (w, 0.004, h), (2.9 + px, BACK_Y - 0.035, 1.65 + pz), mat(f"Paper{k % 4}", paper_cols[k % 4],
                                                                                    rough=0.9))
    # door (right side, front)
    door = mat("Door", image=tex_wood(3, (0.55, 0.38, 0.24)), rough=0.5)
    box("Door", (0.05, 1.0, 2.1), (ROOM_W / 2 - 0.03, -4.4, 1.05), door)
    box("Door_Frame", (0.06, 1.12, 2.18), (ROOM_W / 2 - 0.015, -4.4, 1.09), mat("DoorFrame", (0.9, 0.9, 0.88)))
    cyl("Door_Handle", 0.012, 0.14, (ROOM_W / 2 - 0.08, -4.0, 1.0), steel, rot=(0, 0, 0), verts=12)
    # student desks and chairs (rows in front of the camera)
    for r, y in enumerate((-2.9, -4.4)):
        for c, x in enumerate((-3.0, -1.0, 1.0, 3.0)):
            n = f"{r}_{c}"
            box(f"SDesk_Top_{n}", (1.2, 0.6, 0.03), (x, y, 0.74), lightwood, bevel=0.006)
            for lx in (-0.56, 0.56):
                box(f"SDesk_Leg_{n}_{lx}", (0.04, 0.5, 0.04), (x + lx, y, 0.02), steel)
                box(f"SDesk_Post_{n}_{lx}", (0.035, 0.035, 0.72), (x + lx, y, 0.37), steel)
            for s_ in (-0.3, 0.3):
                cx = x + s_
                box(f"SChair_Seat_{n}_{s_}", (0.4, 0.4, 0.03), (cx, y - 0.55, 0.45), chair, bevel=0.015)
                box(f"SChair_Back_{n}_{s_}", (0.4, 0.03, 0.3), (cx, y - 0.76, 0.72), chair, bevel=0.012)
                for lx in (-0.18, 0.18):
                    for ly in (-0.18, 0.18):
                        box(f"SChair_Leg_{n}_{s_}_{lx}_{ly}", (0.02, 0.02, 0.45), (cx + lx, y - 0.55 + ly, 0.225),
                            steel)


# ------------------------------------------------------------------ lighting for the bake
def build_lights(scene):
    def area(name, loc, size, energy, color=(1, 0.97, 0.92), rot=(0, 0, 0), shape="RECTANGLE", size_y=None):
        ld = bpy.data.lights.new(name, "AREA")
        ld.shape = shape
        ld.size = size
        if size_y:
            ld.size_y = size_y
        ld.energy, ld.color = energy, color
        lo = bpy.data.objects.new(name, ld)
        lo.location, lo.rotation_euler = loc, rot
        scene.collection.objects.link(lo)
    for i, x in enumerate((-2.6, 0.0, 2.6)):
        for j, y in enumerate((-0.8, -3.6, -6.4)):
            area(f"Panel_{i}_{j}", (x, y, ROOM_H - 0.03), 1.15, 70, shape="RECTANGLE", size_y=0.55)
    for i, y in enumerate((-1.0, -3.8, -6.6)):
        area(f"Window_{i}", (-ROOM_W / 2 + 0.02, y, 1.78), 2.2, 160, color=(0.86, 0.92, 1.0),
             rot=(0, math.radians(-90), 0), size_y=1.45)
    sun = bpy.data.lights.new("Sun", "SUN")
    sun.energy, sun.angle, sun.color = 2.2, math.radians(3), (1.0, 0.95, 0.85)
    so = bpy.data.objects.new("Sun", sun)
    so.rotation_euler = (math.radians(55), math.radians(-48), math.radians(-20))
    scene.collection.objects.link(so)
    w = bpy.data.worlds.new("World")
    w.use_nodes = True
    w.node_tree.nodes["Background"].inputs[0].default_value = (0.75, 0.85, 1.0, 1)
    w.node_tree.nodes["Background"].inputs[1].default_value = 0.6
    scene.world = w


# ------------------------------------------------------------------ bake
def join_group(group):
    objs = [bpy.data.objects[n] for n, g in GROUPS.items() if g == group and n in bpy.data.objects]
    if not objs:
        return None
    for o in bpy.context.selected_objects:
        o.select_set(False)
    for o in objs:
        o.select_set(True)
        bpy.context.view_layer.objects.active = o
        for m in list(o.modifiers):
            bpy.ops.object.modifier_apply(modifier=m.name)
    bpy.context.view_layer.objects.active = objs[0]
    bpy.ops.object.join()
    o = bpy.context.active_object
    o.name = f"Baked_{group}"
    return o


def add_lightmap_uv(o, margin):
    me = o.data
    if "UVMap" not in me.uv_layers:
        me.uv_layers.new(name="UVMap")
    lm = me.uv_layers.new(name="Lightmap")
    me.uv_layers.active = lm
    for o2 in bpy.context.selected_objects:
        o2.select_set(False)
    o.select_set(True)
    bpy.context.view_layer.objects.active = o
    bpy.ops.object.mode_set(mode="EDIT")
    bpy.ops.mesh.select_all(action="SELECT")
    bpy.ops.uv.smart_project(angle_limit=math.radians(66), island_margin=margin, area_weight=1.0)
    bpy.ops.object.mode_set(mode="OBJECT")
    for i, layer in enumerate(me.uv_layers):
        layer.active_render = (layer.name == "UVMap")


def bake_group(o, size, samples, out_path, scene):
    img = bpy.data.images.new(f"LM_{o.name}", size, size, float_buffer=True)
    for m in o.data.materials:
        nt = m.node_tree
        node = nt.nodes.new("ShaderNodeTexImage")
        node.image = img
        uvn = nt.nodes.new("ShaderNodeUVMap")
        uvn.uv_map = "Lightmap"
        nt.links.new(uvn.outputs["UV"], node.inputs["Vector"])
        for n in nt.nodes:
            n.select = False
        node.select = True
        nt.nodes.active = node
    for o2 in bpy.context.selected_objects:
        o2.select_set(False)
    o.select_set(True)
    bpy.context.view_layer.objects.active = o
    scene.render.engine = "CYCLES"
    scene.cycles.device = "CPU"
    scene.cycles.samples = samples
    scene.render.bake.margin = 6
    bpy.ops.object.bake(type="DIFFUSE", pass_filter={"DIRECT", "INDIRECT"}, use_clear=True, margin=6)
    px = np.array(img.pixels[:], dtype=np.float32).reshape(size, size, 4)[::-1, :, :3]
    # denoise: small blur that keeps the low-frequency bounce light
    px = np.stack([texgen.blur(px[..., i], 1) for i in range(3)], -1)
    scale = 2.0                                     # stored /2 so bright areas don't clip; JS multiplies back
    from PIL import Image
    out_path.parent.mkdir(parents=True, exist_ok=True)
    Image.fromarray(texgen.to_u8(px / scale)).save(out_path)
    # remove bake nodes so the exported materials stay clean
    for m in o.data.materials:
        nt = m.node_tree
        for n in list(nt.nodes):
            if n.type == "TEX_IMAGE" and n.image == img:
                nt.nodes.remove(n)
        for n in list(nt.nodes):
            if n.type == "UVMAP" and n.uv_map == "Lightmap" and not n.outputs["UV"].links:
                nt.nodes.remove(n)
    return scale


def render_preview(scene, path):
    cam = bpy.data.objects.new("StudentView", bpy.data.cameras.new("StudentView"))
    scene.collection.objects.link(cam)
    cam.data.lens = 27
    cam.location = (0.45, -4.6, 1.58)
    cam.rotation_euler = (Vector((0.45, 0.6, 1.42)) - cam.location).to_track_quat("-Z", "Y").to_euler()
    scene.camera = cam
    scene.render.engine = "CYCLES"
    scene.cycles.device = "CPU"
    scene.render.resolution_x, scene.render.resolution_y = 1280, 720
    scene.cycles.samples = 48
    scene.cycles.use_denoising = True
    scene.render.filepath = str(path)
    bpy.ops.render.render(write_still=True)


def main():
    args = parse_args()
    scene = reset()
    build_room()
    build_windows()
    build_board()
    build_furniture()
    build_lights(scene)
    try:
        scene.view_settings.view_transform = "AgX"
    except Exception:
        pass
    if args.preview:
        render_preview(scene, Path(args.preview).resolve())
    meta = {}
    for group, size, smp in (("shell", args.lm, args.samples), ("furniture", args.lm, max(16, args.samples // 2)),
                             ("board", 128, 16)):
        o = join_group(group)
        if o is None:
            continue
        if group == "board":
            me = o.data
            me.uv_layers.new(name="Lightmap")          # same 0..1 layout as the canvas UVs
            me.uv_layers.active = me.uv_layers["Lightmap"]
            me.uv_layers["UVMap"].active_render = True
        else:
            add_lightmap_uv(o, 0.004 if group == "shell" else 0.002)
        scale = bake_group(o, size, smp, ASSETS / "lightmaps" / f"{group}.png", scene)
        meta[o.name] = {"lightmap": f"lightmaps/{group}.png", "scale": scale}
        print(f"[classroom] baked {group}", flush=True)
    emit = join_group("emit")
    if emit is not None:
        meta[emit.name] = {"emissive": True}
    (ASSETS / "lightmaps" / "lightmaps.json").write_text(json.dumps(meta, indent=2))
    for o in list(scene.objects):
        if o.type in ("LIGHT", "CAMERA"):
            bpy.data.objects.remove(o)
    bpy.ops.object.select_all(action="SELECT")
    bpy.ops.export_scene.gltf(filepath=str(ASSETS / "classroom.glb"), export_format="GLB", use_selection=True,
                              export_yup=True, export_apply=True, export_texcoords=True, export_image_format="JPEG")
    print("[classroom] exported", ASSETS / "classroom.glb", flush=True)


if __name__ == "__main__":
    main()
