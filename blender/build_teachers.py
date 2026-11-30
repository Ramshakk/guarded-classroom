"""Build the 16 realistic teachers from MakeHuman (CC0) in Blender.

For each preset in teachers.py:
  1. morph the MakeHuman base mesh (gender, age, ethnicity blend, height, face details)
  2. rig it with MakeHuman's 163-bone skeleton and skin weights
  3. add lip-sync and expression shape keys from MakeHuman's expression units
       viseme_sil, viseme_aa, viseme_E, viseme_O, viseme_PP, viseme_FF, blink, smile, brows_up
  4. add eyes with corneas, generated skin textures, hair style, outfit and shoes
  5. export web/assets/teachers/<id>.glb and a portrait thumbnail <id>.jpg

Run (Blender 4.2+ app or the bpy module):
    python blender/build_teachers.py                 # all teachers
    python blender/build_teachers.py --only emily    # one teacher
    blender -b --python blender/build_teachers.py -- --only emily --no-thumb
"""
import argparse
import math
import os
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

import bpy  # noqa: E402  (must come before bmesh when using the bpy module)
import bmesh  # noqa: E402
import numpy as np  # noqa: E402
from mathutils import Matrix, Vector  # noqa: E402

import mh  # noqa: E402
import texgen  # noqa: E402
from teachers import BY_ID, TEACHERS  # noqa: E402

OUT = HERE.parent / "web" / "assets" / "teachers"


# =============================================================== utilities
def reset():
    bpy.ops.wm.read_factory_settings(use_empty=True)
    s = bpy.context.scene
    s.unit_settings.system = "METRIC"
    return s


def np_image(name, arr, alpha=False, non_color=False):
    """Create a packed Blender image from an (h,w,3|4) float array in [0,1] (row 0 = top)."""
    h, w = arr.shape[:2]
    img = bpy.data.images.new(name, w, h, alpha=alpha, is_data=non_color)
    if non_color:
        img.colorspace_settings.name = "Non-Color"   # set before pixels: changing it later clears the buffer
    px = np.ones((h, w, 4), dtype=np.float32)
    px[..., :arr.shape[2]] = arr
    px = px[::-1]                     # Blender stores the bottom row first
    img.pixels.foreach_set(px.ravel())
    img.pack()
    return img


def material(name, color=(0.8, 0.8, 0.8), rough=0.5, metal=0.0, albedo=None, normal=None, roughmap=None,
             alpha_from_albedo=False, alpha=1.0, uv_scale=None, specular=0.5):
    m = bpy.data.materials.new(name)
    m.use_nodes = True
    nt = m.node_tree
    bsdf = nt.nodes["Principled BSDF"]
    bsdf.inputs["Base Color"].default_value = (*color, 1)
    bsdf.inputs["Roughness"].default_value = rough
    bsdf.inputs["Metallic"].default_value = metal
    bsdf.inputs["Specular IOR Level"].default_value = specular
    mapping = None
    if uv_scale:
        tc = nt.nodes.new("ShaderNodeTexCoord")
        mapping = nt.nodes.new("ShaderNodeMapping")
        mapping.inputs["Scale"].default_value = (uv_scale, uv_scale, 1)
        nt.links.new(tc.outputs["UV"], mapping.inputs["Vector"])

    def tex(img):
        t = nt.nodes.new("ShaderNodeTexImage")
        t.image = img
        if mapping is not None:
            nt.links.new(mapping.outputs["Vector"], t.inputs["Vector"])
        return t
    if albedo is not None:
        t = tex(albedo)
        nt.links.new(t.outputs["Color"], bsdf.inputs["Base Color"])
        if alpha_from_albedo:
            nt.links.new(t.outputs["Alpha"], bsdf.inputs["Alpha"])
    if normal is not None:
        t = tex(normal)
        nm = nt.nodes.new("ShaderNodeNormalMap")
        nm.inputs["Strength"].default_value = 0.6
        nt.links.new(t.outputs["Color"], nm.inputs["Color"])
        nt.links.new(nm.outputs["Normal"], bsdf.inputs["Normal"])
    if roughmap is not None:
        t = tex(roughmap)
        nt.links.new(t.outputs["Color"], bsdf.inputs["Roughness"])
    if alpha < 1:
        bsdf.inputs["Alpha"].default_value = alpha
    return m


def mesh_object(name, verts, faces, uvs=None, mat_ids=None, mats=(), parent=None):
    me = bpy.data.meshes.new(name)
    me.from_pydata([tuple(v) for v in verts], [], [tuple(f) for f in faces])
    me.update()
    if uvs is not None:
        layer = me.uv_layers.new(name="UVMap")
        flat = [uv for face_uv in uvs for uv in face_uv]
        layer.data.foreach_set("uv", np.array(flat, dtype=np.float32).ravel())
    for m in mats:
        me.materials.append(m)
    if mat_ids is not None:
        me.polygons.foreach_set("material_index", np.array(mat_ids, dtype=np.int32))
    me.polygons.foreach_set("use_smooth", np.ones(len(me.polygons), dtype=bool))
    ob = bpy.data.objects.new(name, me)
    bpy.context.scene.collection.objects.link(ob)
    if parent is not None:
        ob.parent = parent
    return ob


def activate(ob):
    for o in bpy.context.selected_objects:
        o.select_set(False)
    bpy.context.view_layer.objects.active = ob
    ob.select_set(True)


def apply_modifiers(ob):
    activate(ob)
    for m in list(ob.modifiers):
        if m.type != "ARMATURE":
            bpy.ops.object.modifier_apply(modifier=m.name)


def spherical_uv(ob, centre, v_scale=1.0):
    """UVs that flow from the crown downward: strands run along v."""
    me = ob.data
    if not me.uv_layers:
        me.uv_layers.new(name="UVMap")
    layer = me.uv_layers.active
    co = np.array([v.co for v in me.vertices])
    rel = co - np.array(centre)
    r = np.linalg.norm(rel, axis=1) + 1e-9
    u = (np.arctan2(rel[:, 0], rel[:, 1]) / (2 * math.pi) + 0.5) * 6.0   # repeat strands around the head
    v = np.arccos(np.clip(rel[:, 2] / r, -1, 1)) / math.pi * v_scale
    loops = np.zeros(len(me.loops), dtype=np.int64)
    me.loops.foreach_get("vertex_index", loops)
    uv = np.stack([u[loops], 1 - v[loops]], -1).astype(np.float32)
    layer.data.foreach_set("uv", uv.ravel())


def offset_along_normals(ob, offset_fn):
    """Move each vertex along its normal by offset_fn(co) metres."""
    me = ob.data
    me.update()
    co = np.zeros(len(me.vertices) * 3)
    me.vertices.foreach_get("co", co)
    co = co.reshape(-1, 3)
    nrm = np.zeros(len(me.vertices) * 3)
    me.vertices.foreach_get("normal", nrm)
    nrm = nrm.reshape(-1, 3)
    off = np.array([offset_fn(c) for c in co])[:, None]
    me.vertices.foreach_set("co", (co + nrm * off).ravel())
    me.update()


def solidify_smooth(ob, thickness, subdiv=1, smooth=0):
    if smooth:
        sm = ob.modifiers.new("smooth", "SMOOTH")
        sm.factor = 0.5
        sm.iterations = smooth
    so = ob.modifiers.new("solid", "SOLIDIFY")
    so.thickness = thickness
    so.offset = -1.0
    so.use_even_offset = False      # even offset explodes at sharp folds
    if subdiv:
        sd = ob.modifiers.new("subd", "SUBSURF")
        sd.levels = subdiv
        sd.render_levels = subdiv
    apply_modifiers(ob)


def edge_fade(ob, alpha):
    """Per-vertex alpha (soft hairline). glTF multiplies COLOR_0 into the base colour, alpha included."""
    attr = ob.data.color_attributes.new("Col", "FLOAT_COLOR", "POINT")
    vals = np.ones((len(ob.data.vertices), 4), dtype=np.float32)
    vals[:, 3] = np.clip(alpha * 1.15, 0, 1)
    attr.data.foreach_set("color", vals.ravel())
    ob.data.color_attributes.active_color = attr
    for slot in ob.material_slots:            # private copy: other meshes sharing the material have no alpha layer
        slot.material = slot.material.copy()
    for m in ob.data.materials:
        nt = m.node_tree
        ca = nt.nodes.new("ShaderNodeVertexColor")
        ca.layer_name = "Col"
        bsdf = nt.nodes["Principled BSDF"]
        img = next((n for n in nt.nodes if n.type == "TEX_IMAGE"), None)
        if img is not None:
            mix = nt.nodes.new("ShaderNodeMath")
            mix.operation = "MULTIPLY"
            nt.links.new(img.outputs["Alpha"], mix.inputs[0])
            nt.links.new(ca.outputs["Alpha"], mix.inputs[1])
            nt.links.new(mix.outputs[0], bsdf.inputs["Alpha"])
        else:
            nt.links.new(ca.outputs["Alpha"], bsdf.inputs["Alpha"])


def transfer_weights_and_rig(ob, body, rig):
    """Copy skin weights from the body by nearest surface, then bind to the rig."""
    activate(ob)
    dt = ob.modifiers.new("dt", "DATA_TRANSFER")
    dt.object = body
    dt.use_vert_data = True
    dt.data_types_verts = {"VGROUP_WEIGHTS"}
    dt.vert_mapping = "POLYINTERP_NEAREST"
    dt.layers_vgroup_select_src = "ALL"
    dt.layers_vgroup_select_dst = "NAME"
    bpy.ops.object.datalayout_transfer(modifier="dt")
    bpy.ops.object.modifier_apply(modifier="dt")
    ob.parent = rig
    arm = ob.modifiers.new("Armature", "ARMATURE")
    arm.object = rig


# =============================================================== the teacher
class Builder:
    def __init__(self, t):
        self.t = t
        race = {"african": 0.0, "asian": 0.0, "caucasian": 0.0}
        race.update(t["race"])
        s = sum(race.values())
        self.race = {k: v / s for k, v in race.items()}
        params = dict(gender=t["gender"], age=t["age"], race=self.race, seed=t["seed"],
                      height=t.get("height", 0.0), muscle=t.get("muscle", 0.5), weight=t.get("weight", 0.5))
        self.base = mh.load_base()
        V = mh.to_blender(mh.morph(params))
        body_idx = mh.group_vertices("body")
        V[:, 2] -= V[body_idx, 2].min()
        self.V = V
        self.N = len(V)
        self.J = mh.joint_positions(V)
        J = self.J
        g = lambda k: J[k + "____head"]
        self.eye_c = (g("eye.L") + g("eye.R")) / 2
        self.head_c = self.eye_c + np.array([0.0, 0.045, 0.012])
        self.neck_z = g("neck01")[2]
        self.neck_top = g("head")[2]
        self.shoulder = g("upperarm01.L")
        self.wrist_x = g("wrist.L")[0]
        self.elbow_x = g("lowerarm01.L")[0]
        self.hip_z = g("upperleg01.L")[2]
        self.knee_z = g("lowerleg01.L")[2]
        self.ankle_z = g("foot.L")[2]
        self.waist_z = g("spine04")[2] if "spine04____head" in J else g("spine03")[2]
        self.chin_z = self.eye_c[2] - 0.115
        self.body_y = float(V[body_idx, 1].mean())
        self.objects = []

    # ---------------------------------------------------- body
    def faces_of(self, groups, keep=None):
        out = []
        for f, fu, g in zip(self.base["faces"], self.base["face_uvs"], self.base["face_groups"]):
            if any(g == x or g.startswith(x) for x in groups):
                if keep is None or keep(self.V[f].mean(axis=0)):
                    out.append((f, fu, g))
        return out

    def build_body(self):
        t = self.t
        det = texgen.shared_detail(2048)
        albedo = texgen.skin_albedo(t["skin"], seed=t["seed"], lip_tint=t["lips"], blush=t.get("blush", 0.2),
                                    brow_color=t["brows"], beard=t.get("beard", 0.0), stubble=t.get("stubble", 0.0),
                                    beard_color=t.get("beard_color"),
                                    scalp_color=t["hair"]["color"] if t["hair"]["style"] != "hijab" else None,
                                    scalp_density={"buzz": 0.92, "short": 0.85}.get(t["hair"]["style"], 0.8))
        skin = material("Skin", albedo=np_image(f"{t['id']}_skin", albedo),
                        normal=np_image("skin_normal", det["normal"], non_color=True),
                        roughmap=np_image("skin_rough", np.repeat(det["rough"][..., None], 3, -1), non_color=True))
        teeth = material("Teeth", (0.88, 0.85, 0.78), rough=0.3)
        tongue = material("Tongue", (0.62, 0.30, 0.30), rough=0.45)
        lashes = material("Lashes", (0.03, 0.025, 0.02), rough=0.6)
        groups = ["body", "helper-upper-teeth", "helper-lower-teeth", "helper-tongue", "helper-l-eyelashes",
                  "helper-r-eyelashes"]
        sel = self.faces_of(groups)
        mat_of = {"body": 0, "helper-upper-teeth": 1, "helper-lower-teeth": 1, "helper-tongue": 2}
        faces = [f for f, _, _ in sel]
        uvs = [[tuple(self.base["uvs"][i]) if i >= 0 else (0, 0) for i in fu] for _, fu, _ in sel]
        mids = [mat_of.get(g, 3) for _, _, g in sel]
        body = mesh_object("Teacher_Body", self.V, faces, uvs, mids, [skin, teeth, tongue, lashes])
        self.body = body
        self.add_shape_keys(body)
        return body

    def add_shape_keys(self, ob):
        V, N, race = self.V, self.N, self.race
        d = {}

        def unit(name):
            if name not in d:
                d[name] = mh.delta_to_blender(mh.expression_delta(name, race, N))
            return d[name]
        basis = ob.shape_key_add(name="Basis", from_mix=False)
        combos = {
            "viseme_sil": {},
            "viseme_aa": {"mouth-open": 0.55, "mouth-parling": 0.4},
            "viseme_E": {"mouth-retraction": 0.6, "mouth-open": 0.18, "mouth-parling": 0.3},
            "viseme_O": {"mouth-pursing": 0.55, "mouth-protusion": 0.35, "mouth-open": 0.25},
            "viseme_PP": {"mouth-compression": 0.7},
            "viseme_FF": {"mouth-depression": 0.35, "mouth-compression": 0.25, "mouth-parling": 0.2},
            "blink": {"eye-left-closure": 1.0, "eye-right-closure": 1.0},
            "smile": {"mouth-corner-puller": 0.55, "mouth-elevation": 0.15},
            "brows_up": {"eyebrows-left-up": 0.6, "eyebrows-right-up": 0.6},
            "brows_frown": {"eyebrows-left-down": 0.5, "eyebrows-right-down": 0.5},
        }
        for name, parts in combos.items():
            k = ob.shape_key_add(name=name, from_mix=False)
            co = V.copy()
            for u, w in parts.items():
                co += unit(u) * w
            k.data.foreach_set("co", co.ravel())
        for kb in ob.data.shape_keys.key_blocks:
            kb.value = 0.0

    # ---------------------------------------------------- rig
    def build_rig(self):
        sk = mh.load_skeleton()
        arm = bpy.data.armatures.new("Teacher_Rig")
        rig = bpy.data.objects.new("Teacher_Rig", arm)
        bpy.context.scene.collection.objects.link(rig)
        root = bpy.data.objects.new("Teacher", None)
        bpy.context.scene.collection.objects.link(root)
        rig.parent = root
        activate(rig)
        bpy.ops.object.mode_set(mode="EDIT")
        J = self.J
        eb = {}
        for name, b in sk["bones"].items():
            h = J.get(b["head"])
            tl = J.get(b["tail"])
            if h is None or tl is None:
                continue
            e = arm.edit_bones.new(name)
            e.head = Vector(h)
            e.tail = Vector(tl if np.linalg.norm(tl - h) > 1e-4 else h + np.array([0, 0, 0.01]))
            plane = sk.get("planes", {}).get(b.get("rotation_plane") or "")
            if plane and all(p in J for p in plane):
                p1, p2, p3 = (Vector(J[p]) for p in plane)
                n = (p2 - p1).cross(p3 - p2)
                if n.length > 1e-8:
                    e.align_roll(n.normalized())
            eb[name] = (e, b.get("parent"))
        for name, (e, parent) in eb.items():
            if parent and parent in eb:
                e.parent = eb[parent][0]
        bpy.ops.object.mode_set(mode="OBJECT")
        self.rig, self.root = rig, root
        # skin the body
        body = self.body
        weights = mh.load_weights()
        for bone, entries in weights.items():
            if bone not in arm.bones:
                continue
            vg = body.vertex_groups.new(name=bone)
            for vi, w in entries:
                vg.add([vi], w, "REPLACE")
        body.parent = rig
        m = body.modifiers.new("Armature", "ARMATURE")
        m.object = rig

    def remove_loose(self, ob):
        bm = bmesh.new()
        bm.from_mesh(ob.data)
        loose = [v for v in bm.verts if not v.link_faces]
        bmesh.ops.delete(bm, geom=loose, context="VERTS")
        bm.to_mesh(ob.data)
        bm.free()

    def delete_body_faces(self, covered):
        """Delete skin faces hidden under clothes so they cannot poke through."""
        me = self.body.data
        bm = bmesh.new()
        bm.from_mesh(me)
        mat_skin = 0
        kill = [f for f in bm.faces if f.material_index == mat_skin and covered(np.array(f.calc_center_median()))]
        bmesh.ops.delete(bm, geom=kill, context="FACES")
        bm.to_mesh(me)
        bm.free()

    # ---------------------------------------------------- eyes
    def build_eyes(self):
        t = self.t
        eye_img = np_image(f"{t['id']}_eye", texgen.eye_texture(t["iris"], seed=t["seed"]))
        eye_mat = material("Eye", rough=0.35, albedo=eye_img)
        cornea = material("Cornea", (1, 1, 1), rough=0.0)
        cb = cornea.node_tree.nodes["Principled BSDF"]
        cb.inputs["Transmission Weight"].default_value = 1.0
        cb.inputs["IOR"].default_value = 1.376
        for side in ("L", "R"):
            idx = mh.group_vertices(f"helper-{side.lower()}-eye")
            pts = self.V[idx]
            c = (pts.min(0) + pts.max(0)) / 2
            r = float((pts.max(0) - pts.min(0))[0]) / 2 * 0.97
            bpy.ops.mesh.primitive_uv_sphere_add(segments=48, ring_count=24, radius=r, location=tuple(c),
                                                 rotation=(math.pi / 2, 0, 0))
            eye = bpy.context.active_object
            eye.name = f"Teacher_Eye{side}"
            bpy.ops.object.transform_apply(location=False, rotation=True, scale=True)
            bpy.ops.object.shade_smooth()
            eye.data.materials.append(eye_mat)
            bpy.ops.mesh.primitive_uv_sphere_add(segments=32, ring_count=16, radius=r * 1.035, location=tuple(c))
            co = bpy.context.active_object
            co.name = f"Teacher_Cornea{side}"
            bpy.ops.object.shade_smooth()
            co.data.materials.append(cornea)
            for ob in (eye, co):
                vg = ob.vertex_groups.new(name=f"eye.{side}")
                vg.add(list(range(len(ob.data.vertices))), 1.0, "REPLACE")
                ob.parent = self.rig
                ob.matrix_parent_inverse = self.rig.matrix_world.inverted()
                a = ob.modifiers.new("Armature", "ARMATURE")
                a.object = self.rig

    # ---------------------------------------------------- shells (hair and clothes)
    def shell(self, name, groups, keep, offset, thickness, mat, subdiv=1, smooth=0, uv="helper", uv_centre=None,
              fade=0, fade_nape=0.06):
        sel = self.faces_of(groups, keep)
        if not sel:
            return None
        used = sorted({i for f, _, _ in sel for i in f})
        remap = {o: n for n, o in enumerate(used)}
        verts = self.V[used]
        faces = [[remap[i] for i in f] for f, _, _ in sel]
        uvs = [[tuple(self.base["uvs"][i]) if i >= 0 else (0, 0) for i in fu] for _, fu, _ in sel]
        ob = mesh_object(name, verts, faces, uvs, None, [mat])
        offset_along_normals(ob, offset if callable(offset) else (lambda c, o=offset: o))
        if fade:
            base_pos = mh.to_blender(self.base["verts"][used])
            edge_fade(ob, texgen.scalp_points(base_pos, nape=fade_nape))
        if uv == "sphere":
            spherical_uv(ob, uv_centre if uv_centre is not None else self.head_c)
        solidify_smooth(ob, thickness, subdiv, smooth)
        transfer_weights_and_rig(ob, self.body, self.rig)
        self.objects.append(ob)
        return ob

    def is_face_region(self, c, margin=0.0):
        e = self.eye_c
        top = e[2] + 0.058 + margin
        # rounded hairline: higher in the middle of the forehead, lower at the temples
        top += 0.012 * max(0.0, 1 - abs(c[0]) / 0.05)
        return (c[1] < e[1] + 0.038) and (self.chin_z - 0.025 < c[2] < top) and (abs(c[0]) < 0.074 + margin)

    def build_hair(self):
        t = self.t
        h = t["hair"]
        style = h["style"]
        e = self.eye_c
        col = h["color"]
        if style == "hijab":
            scarf = material("Hijab", albedo=np_image(f"{t['id']}_hijab", texgen.fabric("silk", h["scarf_color"],
                                                                                        seed=t["seed"])),
                             rough=0.7, uv_scale=3, specular=0.3)
            self.scalp_cap("Teacher_Hijab", lambda c: not self.is_face_region(c, -0.006), 0.012, 0.004, scarf,
                           ears=False, nape=0.12, fade=0)
            self.curtain("Teacher_HijabDrape", scarf, z_top=e[2] + 0.075, z_bottom=self.shoulder[2] - 0.05,
                         offset=0.013, flare=0.03, front_top=self.chin_z - 0.006, front_half=55, alpha_tips=False,
                         thickness=0.004, hem=lambda th: 0.10 * max(0.0, (abs(th) - 70) / 110) ** 1.5)
            return
        hair_img = np_image(f"{t['id']}_hair", texgen.hair_texture(col, seed=t["seed"]), alpha=True)
        hair = material("Hair", rough=0.5, albedo=hair_img, alpha_from_albedo=True, specular=0.2)
        cap_img = np_image(f"{t['id']}_haircap", texgen.hair_texture(col, seed=t["seed"] + 1, alpha_ends=False))
        cap = material("HairCap", rough=0.6, albedo=cap_img, alpha_from_albedo=True, specular=0.15)
        if style != "buzz":                       # buzz cuts are painted on the scalp only
            thick = {"short": 0.0028, "bun": 0.003, "bob": 0.004, "long": 0.004}[style]
            self.scalp_cap("Teacher_HairCap",
                           lambda c: not self.is_face_region(c, 0.004 if style == "short" else 0),
                           thick, 0.002, cap, ears=False, nape=0.06 if style == "short" else 0.08,
                           volume=0.0045 if style == "short" else 0.0015)
        if style == "bob":
            self.curtain("Teacher_Hair", hair, z_top=e[2] + 0.06, z_bottom=self.chin_z - 0.012, offset=0.011,
                         flare=0.05, front_half=62)
        elif style == "long":
            drop = (self.shoulder[2] + 0.075) - (self.shoulder[2] - 0.14)
            self.curtain("Teacher_Hair", hair, z_top=e[2] + 0.06, z_bottom=self.shoulder[2] - 0.14, offset=0.012,
                         flare=0.03, front_half=66, env_top=self.shoulder[2] + 0.06,
                         hem=lambda th: -drop * min(1.0, max(0.0, (abs(th) - 70) / 25)))
        elif style == "bun":
            c = self.head_c + np.array([0, 0.10, 0.03])
            bpy.ops.mesh.primitive_uv_sphere_add(segments=32, ring_count=16, radius=0.04, location=tuple(c))
            bun = bpy.context.active_object
            bun.name = "Teacher_HairBun"
            bun.scale = (1.0, 0.85, 0.8)
            bpy.ops.object.transform_apply(scale=True)
            bpy.ops.object.shade_smooth()
            bun.data.materials.append(cap)
            spherical_uv(bun, c)
            transfer_weights_and_rig(bun, self.body, self.rig)

    def scalp_cap(self, name, keep_face, offset, thickness, mat, ears=False, nape=0.06, volume=0.0, fade=3):
        """Smooth closed cap built from the head's own surface (above the hairline)."""
        e, hc = self.eye_c, self.head_c

        def keep(c):
            if np.linalg.norm(c - hc) > 0.17 or c[2] < e[2] - nape - 0.04:
                return False
            if c[2] < e[2] - nape and c[1] < hc[1] + 0.03:      # below the nape line except at the back
                return False
            if c[2] < e[2] - 0.02 and c[1] < hc[1] + 0.02:      # cheeks and jaw
                return False
            ear = abs(c[0]) > 0.055 and abs(c[2] - (e[2] - 0.012)) < 0.035 and abs(c[1] - (e[1] + 0.075)) < 0.04
            if ear and not ears:
                return False
            if not ears and abs(c[0]) > 0.05 and c[1] < e[1] + 0.06 and c[2] < e[2] + 0.04:   # sideburn line
                return False
            return keep_face(c)
        off = (lambda c: offset + volume * max(0.0, (c[2] - e[2]) / 0.1)) if volume else offset
        return self.shell(name, ["body"], keep, off, thickness, mat, subdiv=1, smooth=2, uv="sphere", fade=fade,
                          fade_nape=nape)

    def body_envelope(self):
        if getattr(self, "_env", None) is None:
            idx = mh.group_vertices("body")
            v = self.V[idx]
            arms = (np.abs(v[:, 0]) > self.shoulder[0] - 0.01) & (v[:, 2] < self.shoulder[2] + 0.03)
            v = v[~arms]
            rel = v - np.array([0, self.head_c[1], 0])
            theta = np.degrees(np.arctan2(rel[:, 0], rel[:, 1]))     # 0 = back of the head, +-180 = front
            r = np.hypot(rel[:, 0], rel[:, 1])
            self._env = (theta, r, v[:, 2])
        return self._env

    def curtain(self, name, mat, z_top, z_bottom, offset, flare, front_half=60, front_top=None, rows=28, cols=72,
                alpha_tips=True, thickness=0.003, hem=None, env_top=None):
        """Hair or scarf hanging from the head, never cutting into the body below it."""
        theta_b, r_b, z_b = self.body_envelope()
        verts, faces, uvs = [], [], []
        thetas = np.linspace(-180, 180, cols, endpoint=False)
        zs = np.linspace(z_top, z_bottom, rows)
        grid = -np.ones((rows, cols), dtype=int)
        for j, th in enumerate(thetas):
            front = abs(th) > 180 - front_half
            top = front_top if (front and front_top is not None) else z_top
            if front and front_top is None:
                continue
            near = np.abs(((theta_b - th + 180) % 360) - 180) < 9
            env_r = 0.0
            bottom = z_bottom - (hem(th) if hem else 0.0)
            zs = np.linspace(z_top, bottom, rows)
            for i, z in enumerate(zs):
                if z > top + 1e-6:
                    continue
                band = near & (z_b >= max(z - 0.004, env_top if env_top is not None else -1)) & (z_b <= top + 0.02)
                if band.any():
                    env_r = max(env_r, float(r_b[band].max()))
                rr = env_r + offset + flare * (top - z)
                rad = math.radians(th)
                grid[i, j] = len(verts)
                verts.append((rr * math.sin(rad), self.head_c[1] + rr * math.cos(rad), z))
        for i in range(rows - 1):
            for j in range(cols):
                a, b2 = grid[i, j], grid[i, (j + 1) % cols]
                c, d = grid[i + 1, (j + 1) % cols], grid[i + 1, j]
                if min(a, b2, c, d) < 0:
                    continue
                faces.append((a, d, c, b2))
                uvs.append([((j) / cols * 8, 1 - i / (rows - 1)), ((j) / cols * 8, 1 - (i + 1) / (rows - 1)),
                            ((j + 1) / cols * 8, 1 - (i + 1) / (rows - 1)), ((j + 1) / cols * 8, 1 - i / (rows - 1))])
        if not faces:
            return None
        ob = mesh_object(name, np.array(verts), faces, uvs, None, [mat])
        solidify_smooth(ob, thickness, subdiv=1, smooth=2)
        transfer_weights_and_rig(ob, self.body, self.rig)
        self.objects.append(ob)
        return ob

    # ---------------------------------------------------- clothes
    def build_outfit(self):
        t, o = self.t, self.t["outfit"]
        sx, wx, wz, nz = self.shoulder[0], self.wrist_x, self.waist_z, self.neck_z
        by = self.body_y
        tex = lambda kind, color, accent=None: np_image(f"{t['id']}_{kind}_{color[0]:.2f}",
                                                       texgen.fabric(kind, color, seed=t["seed"], accent=accent))
        covered = []

        top = o.get("top")
        if top:
            kind = {"kameez": "lawn_print", "abaya": "weave"}.get(top, "weave")
            mat = material("Top", albedo=tex(kind, o["top_color"], o.get("accent")), rough=0.75,
                           uv_scale=2 if kind == "lawn_print" else 5)
            sleeve = wx - (0.045 if top == "kameez" else 0.012)
            neck_open = top in ("blouse", "kameez")
            keep = lambda c: c[2] > wz - 0.03 and abs(c[0]) < sleeve and c[2] < nz + (0.004 if top == "shirt" else -0.004) and \
                not (neck_open and c[1] < by and abs(c[0]) < 0.05 and c[2] > nz - 0.06)
            arm_x = self.shoulder[0] + 0.02
            self.shell("Teacher_Top", ["helper-tights"], keep,
                       lambda c: 0.004 + (0.004 if abs(c[0]) > arm_x else 0.0), 0.003, mat, smooth=3)
            covered.append(lambda c: wz + 0.04 < c[2] < nz - 0.045 and abs(c[0]) < sleeve - 0.015)
            if top in ("kameez", "abaya"):
                low = self.knee_z + 0.03 if top == "kameez" else self.ankle_z + 0.05
                self.shell("Teacher_TopSkirt", ["helper-skirt"], lambda c: c[2] > low and c[2] < wz + 0.02,
                           lambda c: 0.012 + 0.02 * max(0.0, (wz - c[2]) / 0.6), 0.003, mat, smooth=2)
                covered.append(lambda c: low + 0.06 < c[2] < wz)

        jacket = o.get("jacket")
        if jacket:
            kind = "knit" if jacket == "cardigan" else "weave"
            mat = material("Jacket", albedo=tex(kind, o["jacket_color"]), rough=0.8, uv_scale=5)
            bottom = max(wz - 0.11, self.hip_z + 0.035)
            span = max(self.shoulder[2] - bottom, 0.1)
            sleeve = (wx - 0.035) if jacket != "waistcoat" else (sx - 0.03)
            button_z = bottom + 0.45 * span
            tv = self.V[mh.group_vertices("helper-tights")]
            band = tv[(tv[:, 2] > button_z) & (tv[:, 2] < nz) & (np.abs(tv[:, 0]) < 0.08)]
            torso_y = float((band[:, 1].min() + band[:, 1].max()) / 2) if len(band) else by

            def open_angle(z):                       # half-angle of the front opening, degrees
                if jacket == "cardigan":
                    return 9.0
                if z < button_z:
                    return 0.0
                return 4.0 + 26.0 * min(1.0, (z - button_z) / max(nz - button_z, 0.05))

            def keep(c):
                if not (bottom < c[2] < nz - 0.005 and abs(c[0]) < sleeve):
                    return False
                if abs(c[0]) > sx - 0.02:            # sleeves and shoulders never open
                    return True
                ang = math.degrees(math.atan2(abs(c[0]), -(c[1] - torso_y)))   # 0 = straight ahead
                return ang > open_angle(c[2])
            self.shell("Teacher_Jacket", ["helper-tights"], keep, 0.011 if jacket != "cardigan" else 0.009,
                       0.006, mat, smooth=2)

        bottom = o.get("bottom")
        if bottom in ("trousers", "shalwar"):
            mat = material("Bottom", albedo=tex("weave", o["bottom_color"]), rough=0.8, uv_scale=5)
            loose = 0.032 if bottom == "shalwar" else 0.016
            knee, ank = self.knee_z, self.ankle_z
            off = lambda c: loose + 0.022 * min(1.0, max(0.0, (knee + 0.08 - c[2]) / 0.16)) * \
                (1 if bottom == "trousers" else 0.4) \
                - (0.015 if bottom == "shalwar" and c[2] < ank + 0.07 else 0)
            self.shell("Teacher_Bottom", ["helper-tights"], lambda c: ank + 0.035 < c[2] < wz + 0.015, off, 0.003,
                       mat, smooth=2)
            covered.append(lambda c: ank + 0.07 < c[2] < wz - 0.02)
        elif bottom == "skirt":
            mat = material("Bottom", albedo=tex("weave", o["bottom_color"]), rough=0.8, uv_scale=5)
            low = self.knee_z - 0.07
            self.shell("Teacher_Bottom", ["helper-skirt"], lambda c: low < c[2] < wz + 0.02,
                       lambda c: 0.008 + 0.01 * max(0.0, (wz - c[2]) / 0.4), 0.003, mat, smooth=2)
            covered.append(lambda c: self.knee_z + 0.03 < c[2] < wz - 0.02)

        if o.get("scarf") == "dupatta":
            mat = material("Dupatta", albedo=tex("lawn_print", o["scarf_color"], o.get("accent")), rough=0.6,
                           uv_scale=2)
            keep = lambda c: nz - 0.12 < c[2] < nz - 0.035 and abs(c[0]) < sx - 0.01 and \
                (c[1] < by - 0.01 or c[2] > self.shoulder[2] + 0.005)
            self.shell("Teacher_Dupatta", ["helper-tights"], keep, 0.018, 0.002, mat, smooth=4)

        # shoes
        shoe = material("Shoes", albedo=np_image(f"{t['id']}_leather", texgen.leather((0.08, 0.06, 0.05),
                                                                                      seed=t["seed"])), rough=0.35)
        self.shoes(shoe)
        self.delete_body_faces(lambda c: any(f(c) for f in covered))

    def shoes(self, mat):
        """A smooth shoe per foot from the convex hull of the foot."""
        idx = mh.group_vertices("body")
        for side, sgn in (("L", 1), ("R", -1)):
            pts = self.V[idx]
            pts = pts[(pts[:, 2] < self.ankle_z + 0.03) & (np.sign(pts[:, 0]) == sgn)]
            bm = bmesh.new()
            for p in pts:
                bm.verts.new(p)
            bmesh.ops.convex_hull(bm, input=bm.verts)
            me = bpy.data.meshes.new(f"Teacher_Shoe{side}")
            bm.to_mesh(me)
            bm.free()
            ob = bpy.data.objects.new(f"Teacher_Shoe{side}", me)
            bpy.context.scene.collection.objects.link(ob)
            me.materials.append(mat)
            activate(ob)
            bpy.ops.object.shade_smooth()
            ob.scale = (1.06, 1.04, 1.03)
            c = pts.mean(axis=0)
            ob.location = (c[0] * -0.05, c[1] * -0.04, 0.0)
            bpy.ops.object.transform_apply(location=True, scale=True)
            me.uv_layers.new(name="UVMap")
            rm = ob.modifiers.new("remesh", "REMESH")
            rm.mode = "SMOOTH"
            rm.octree_depth = 5
            sd = ob.modifiers.new("subd", "SUBSURF")
            sd.levels = 1
            apply_modifiers(ob)
            bpy.ops.object.shade_smooth()
            bpy.ops.mesh.uv_texture_add() if not me.uv_layers else None
            transfer_weights_and_rig(ob, self.body, self.rig)

    # ---------------------------------------------------- build all
    def build(self):
        self.build_body()
        self.build_rig()
        self.build_eyes()
        self.build_hair()
        self.build_outfit()
        self.remove_loose(self.body)
        return self.root


# =============================================================== export + thumbnail
def export_glb(path):
    path.parent.mkdir(parents=True, exist_ok=True)
    bpy.ops.object.select_all(action="SELECT")
    for o in bpy.context.scene.objects:
        if o.type in ("CAMERA", "LIGHT"):
            o.select_set(False)
    kw = dict(filepath=str(path), export_format="GLB", use_selection=True, export_skins=True,
              export_morph=True, export_apply=True, export_animations=False, export_yup=True)
    for k, v in (("export_image_format", "JPEG"), ("export_jpeg_quality", 86), ("export_try_sparse_sk", True),
                 ("export_vertex_color", "ACTIVE")):
        kw[k] = v
    try:
        bpy.ops.export_scene.gltf(**kw)
    except TypeError:
        kw.pop("export_jpeg_quality", None)
        bpy.ops.export_scene.gltf(**kw)


def pose_arms_down(rig, angle=38):
    activate(rig)
    bpy.ops.object.mode_set(mode="POSE")
    for side, sgn in (("L", 1), ("R", -1)):
        pb = rig.pose.bones.get(f"upperarm01.{side}")
        if pb is None:
            continue
        h = pb.head.copy()
        R = Matrix.Translation(h) @ Matrix.Rotation(math.radians(angle) * sgn, 4, "Y") @ Matrix.Translation(-h)
        pb.matrix = R @ pb.matrix
        bpy.context.view_layer.update()
        lo = rig.pose.bones.get(f"lowerarm01.{side}")
        if lo is not None:
            h2 = lo.head.copy()
            R2 = Matrix.Translation(h2) @ Matrix.Rotation(math.radians(-14), 4, "X") @ Matrix.Translation(-h2)
            lo.matrix = R2 @ lo.matrix
    bpy.ops.object.mode_set(mode="OBJECT")


def render_thumb(builder, path, size=384, samples=40, full=False):
    scene = bpy.context.scene
    for o in scene.objects:
        if o.name.startswith("Teacher_Cornea"):
            o.hide_render = True
    cam = bpy.data.objects.new("ThumbCam", bpy.data.cameras.new("ThumbCam"))
    scene.collection.objects.link(cam)
    head = builder.eye_c
    if full:
        cam.data.lens = 50
        target = Vector((0, head[1], head[2] * 0.55))
        cam.location = Vector((0.4, head[1] - 3.6, head[2] * 0.6))
    else:
        cam.data.lens = 85
        target = Vector((0, head[1], head[2] - 0.06))
        cam.location = Vector((0.12, head[1] - 1.15, head[2] - 0.01))
    cam.rotation_euler = (target - cam.location).to_track_quat("-Z", "Y").to_euler()
    scene.camera = cam

    def area(name, loc, energy, size_, color=(1, 1, 1)):
        ld = bpy.data.lights.new(name, "AREA")
        ld.energy, ld.size, ld.color = energy, size_, color
        lo = bpy.data.objects.new(name, ld)
        lo.location = loc
        lo.rotation_euler = (Vector(target) - Vector(loc)).to_track_quat("-Z", "Y").to_euler()
        scene.collection.objects.link(lo)
    area("Key", (head[0] - 0.9, head[1] - 1.0, head[2] + 0.6), 60, 1.4, (1.0, 0.96, 0.9))
    area("Fill", (head[0] + 1.0, head[1] - 0.8, head[2] + 0.1), 35, 1.5, (0.9, 0.95, 1.0))
    area("Rim", (head[0] + 0.3, head[1] + 1.0, head[2] + 0.5), 70, 1.0)
    world = bpy.data.worlds.new("W")
    world.use_nodes = True
    world.node_tree.nodes["Background"].inputs[0].default_value = (0.82, 0.85, 0.89, 1)
    world.node_tree.nodes["Background"].inputs[1].default_value = 0.25
    scene.world = world
    scene.render.engine = "CYCLES"
    scene.cycles.device = "CPU"
    scene.cycles.samples = samples
    scene.cycles.use_denoising = True
    scene.render.resolution_x = size
    scene.render.resolution_y = size if not full else int(size * 1.5)
    scene.render.image_settings.file_format = "JPEG"
    scene.render.image_settings.quality = 88
    try:
        scene.view_settings.view_transform = "AgX"
    except Exception:
        pass
    scene.render.filepath = str(path)
    bpy.ops.render.render(write_still=True)


def main():
    argv = sys.argv[sys.argv.index("--") + 1:] if "--" in sys.argv else sys.argv[1:]
    ap = argparse.ArgumentParser()
    ap.add_argument("--only", nargs="*", default=None)
    ap.add_argument("--no-thumb", action="store_true")
    ap.add_argument("--preview", action="store_true", help="also render a full-body preview to cache/")
    ap.add_argument("--samples", type=int, default=40)
    args = ap.parse_args(argv)
    todo = [BY_ID[i] for i in args.only] if args.only else TEACHERS
    OUT.mkdir(parents=True, exist_ok=True)
    import json
    (OUT / "teachers.json").write_text(json.dumps(
        [dict(id=t["id"], name=t["name"], background=t["background"], gender="male" if t["gender"] > 0.5 else "female",
              voice=t["voice"], hair=t["hair"]["style"]) for t in TEACHERS], indent=1, ensure_ascii=False),
        encoding="utf-8")
    texgen.shared_detail(2048)
    for t in todo:
        t0 = time.time()
        reset()
        b = Builder(t)
        b.build()
        export_glb(OUT / f"{t['id']}.glb")
        if not args.no_thumb or args.preview:
            pose_arms_down(b.rig)
        if not args.no_thumb:
            render_thumb(b, OUT / f"{t['id']}.jpg", samples=args.samples)
        if args.preview:
            render_thumb(b, HERE / "cache" / f"{t['id']}_full.jpg", size=420, samples=args.samples, full=True)
            render_thumb(b, HERE / "cache" / f"{t['id']}_face.jpg", size=420, samples=args.samples)
        print(f"[teachers] {t['id']}: {time.time() - t0:.1f}s -> {OUT / (t['id'] + '.glb')}", flush=True)


if __name__ == "__main__":
    main()
