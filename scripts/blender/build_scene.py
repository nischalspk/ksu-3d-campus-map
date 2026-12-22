"""Stage 7: build the whole scene headless in Blender and save a .blend you can open.

Run with Blender (not system Python):
  blender --background --factory-startup --python-exit-code 1 --python scripts/blender/build_scene.py -- --area full

Reads only prepared files: data/dem (terrain), data/textures (ground), data/mesh (buildings, streets,
bridges), data/props (trees, lamps), config/ksu.json (cameras). Writes data/blend/ksu_<area>.blend.
1 Blender unit = 1 m, Z up, (0,0) = anchor, z = 0 at z0 (manifest, ~ anchor ground).
"""
import argparse
import json
import math
import sys
import time
from pathlib import Path

import bpy
import bmesh
import numpy as np
from mathutils import Vector

ROOT = Path(__file__).resolve().parents[2]
DATA = ROOT / "data"
T0 = time.time()


def log(*a):
    print(f"[{time.time() - T0:6.1f}s]", *a, flush=True)


# --- helpers --------------------------------------------------------------------
def collection(name, parent=None, hide=False):
    c = bpy.data.collections.new(name)
    (parent or bpy.context.scene.collection).children.link(c)
    if hide:
        c.hide_render = True
        c.hide_viewport = True
    return c


def fast_mesh(name, verts, faces, n_per_face):
    """Mesh from numpy arrays via foreach_set (from_pydata is too slow for a million faces)."""
    me = bpy.data.meshes.new(name)
    me.vertices.add(len(verts))
    me.vertices.foreach_set("co", np.ascontiguousarray(verts, np.float32).ravel())
    nf = len(faces)
    me.loops.add(nf * n_per_face)
    me.loops.foreach_set("vertex_index", np.ascontiguousarray(faces, np.int32).ravel())
    me.polygons.add(nf)
    me.polygons.foreach_set("loop_start", np.arange(0, nf * n_per_face, n_per_face, dtype=np.int32))
    me.update(calc_edges=True)
    return me


def face_attr(me, name, values, kind="FLOAT"):
    a = me.attributes.new(name, kind, "FACE")
    a.data.foreach_set("value", np.ascontiguousarray(values, np.float32 if kind == "FLOAT" else np.int32))


def link(obj, coll):
    coll.objects.link(obj)
    return obj


def socket(node, ident, outputs=False):
    for s in (node.outputs if outputs else node.inputs):
        if s.identifier == ident or s.name == ident:
            return s
    raise KeyError(f"{node.bl_idname} has no socket {ident}")


def principled(name, color, rough=0.8, metal=0.0):
    m = bpy.data.materials.new(name)
    m.use_nodes = True
    bsdf = m.node_tree.nodes["Principled BSDF"]
    bsdf.inputs["Base Color"].default_value = (*color, 1)
    bsdf.inputs["Roughness"].default_value = rough
    bsdf.inputs["Metallic"].default_value = metal
    return m, bsdf


def attr_ramp(m, bsdf, attr, stops, campus_stops=None):
    """Base color picked per face from a palette by the face attribute `attr` (0..1).
    With campus_stops, faces whose `campus` attribute is 1 use that palette instead."""
    nt = m.node_tree
    a = nt.nodes.new("ShaderNodeAttribute"); a.attribute_type = "GEOMETRY"; a.attribute_name = attr

    def ramp(stops):
        r = nt.nodes.new("ShaderNodeValToRGB")
        r.color_ramp.interpolation = "CONSTANT"
        el = r.color_ramp.elements
        while len(el) < len(stops):
            el.new(0.5)
        for e, (pos, col) in zip(el, stops):
            e.position, e.color = pos, (*col, 1)
        nt.links.new(a.outputs["Fac"], r.inputs["Fac"])
        return r

    r1 = ramp(stops)
    if campus_stops:
        r2 = ramp(campus_stops)
        c = nt.nodes.new("ShaderNodeAttribute"); c.attribute_type = "GEOMETRY"; c.attribute_name = "campus"
        mix = nt.nodes.new("ShaderNodeMix"); mix.data_type = "RGBA"
        nt.links.new(c.outputs["Fac"], socket(mix, "Factor_Float"))
        nt.links.new(r1.outputs["Color"], socket(mix, "A_Color"))
        nt.links.new(r2.outputs["Color"], socket(mix, "B_Color"))
        nt.links.new(socket(mix, "Result_Color", outputs=True), bsdf.inputs["Base Color"])
    else:
        nt.links.new(r1.outputs["Color"], bsdf.inputs["Base Color"])


BRICK = ("brick_wall_09", 2.01, (0.3582, 0.2352, 0.1675))   # Poly Haven id, metres per tile, linear mean
PLASTER = ("beige_wall_001", 3.0, (0.3423, 0.2637, 0.1875))
STONE = ("stone_brick_wall_001", 2.5, (0.0772, 0.0563, 0.0316))   # Hume Hall's rough grey stone
SPEC_MAT = {"brick": 1, "plaster": 2, "stone": 3, "glass": 4}       # as in export_web.py


def wall_textures(m, bsdf):
    """Real brick on red-brown walls and plaster on the rest (Poly Haven, CC0), multiplied by each
    building's own color after dividing out the texture's average, so buildings keep their colors.
    Box-projected by position (the meshes have no UVs); mortar joints pressed in with a bump."""
    nt = m.node_tree; N = nt.nodes; L = nt.links.new
    ramp_col = bsdf.inputs["Base Color"].links[0].from_socket
    tc = N.new("ShaderNodeTexCoord")
    # buildings described from the footage carry their own color and material (face attributes)
    def attr(name):
        a = N.new("ShaderNodeAttribute"); a.attribute_type = "GEOMETRY"; a.attribute_name = name
        return a.outputs["Fac"]
    smat = attr("spec_mat")
    has = N.new("ShaderNodeMath"); has.operation = "GREATER_THAN"; has.inputs[1].default_value = 0.5
    L(smat, has.inputs[0])
    comb = N.new("ShaderNodeCombineColor")
    for i, ch in enumerate("rgb"):
        L(attr(f"spec_{ch}"), comb.inputs[i])
    cm = N.new("ShaderNodeMix"); cm.data_type = "RGBA"
    L(has.outputs[0], socket(cm, "Factor_Float"))
    L(ramp_col, socket(cm, "A_Color")); L(comb.outputs["Color"], socket(cm, "B_Color"))
    color_src = socket(cm, "Result_Color", outputs=True)

    def is_mat(code):
        c = N.new("ShaderNodeMath"); c.operation = "COMPARE"; c.inputs[1].default_value = code
        c.inputs[2].default_value = 0.1
        L(smat, c.inputs[0])
        return c.outputs[0]

    def textured(asset, size, mean):
        mp = N.new("ShaderNodeMapping"); mp.inputs["Scale"].default_value = (1 / size,) * 3
        L(tc.outputs["Object"], mp.inputs["Vector"])
        t = N.new("ShaderNodeTexImage"); t.projection = "BOX"; t.projection_blend = 0.2
        t.image = bpy.data.images.load(str(PH / f"{asset}_diff_2k.jpg"), check_existing=True)
        L(mp.outputs["Vector"], t.inputs["Vector"])
        div = N.new("ShaderNodeMix"); div.data_type = "RGBA"; div.blend_type = "DIVIDE"
        socket(div, "Factor_Float").default_value = 1.0
        L(t.outputs["Color"], socket(div, "A_Color")); socket(div, "B_Color").default_value = (*mean, 1)
        mul = N.new("ShaderNodeMix"); mul.data_type = "RGBA"; mul.blend_type = "MULTIPLY"
        socket(mul, "Factor_Float").default_value = 1.0
        L(color_src, socket(mul, "A_Color")); L(socket(div, "Result_Color", outputs=True), socket(mul, "B_Color"))
        return socket(mul, "Result_Color", outputs=True), t

    brick, brick_tex = textured(*BRICK)
    plaster, _ = textured(*PLASTER)
    stone, stone_tex = textured(*STONE)
    # brick where the building's color is red-brown (red over blue > ~1.4), plaster elsewhere;
    # a described building uses its own material instead
    sep = N.new("ShaderNodeSeparateColor"); L(color_src, sep.inputs["Color"])
    ratio = N.new("ShaderNodeMath"); ratio.operation = "DIVIDE"
    L(sep.outputs[0], ratio.inputs[0]); L(sep.outputs[2], ratio.inputs[1])
    auto = N.new("ShaderNodeMapRange"); auto.clamp = True
    auto.inputs["From Min"].default_value, auto.inputs["From Max"].default_value = 1.3, 1.5
    L(ratio.outputs[0], auto.inputs["Value"])
    pick_m = N.new("ShaderNodeMix"); pick_m.data_type = "FLOAT"
    L(has.outputs[0], socket(pick_m, "Factor_Float"))
    L(auto.outputs["Result"], socket(pick_m, "A_Float")); L(is_mat(1), socket(pick_m, "B_Float"))
    pick = socket(pick_m, "Result_Float", outputs=True)
    mix = N.new("ShaderNodeMix"); mix.data_type = "RGBA"
    L(pick, socket(mix, "Factor_Float"))
    L(plaster, socket(mix, "A_Color")); L(brick, socket(mix, "B_Color"))
    mix2 = N.new("ShaderNodeMix"); mix2.data_type = "RGBA"
    stone_f = is_mat(3)
    L(stone_f, socket(mix2, "Factor_Float"))
    L(socket(mix, "Result_Color", outputs=True), socket(mix2, "A_Color")); L(stone, socket(mix2, "B_Color"))
    L(socket(mix2, "Result_Color", outputs=True), bsdf.inputs["Base Color"])
    pick_out = N.new("ShaderNodeMath"); pick_out.operation = "MAXIMUM"   # bump on brick and stone
    L(pick, pick_out.inputs[0]); L(stone_f, pick_out.inputs[1])
    hmix = N.new("ShaderNodeMix"); hmix.data_type = "RGBA"   # relief source: brick, or stone on stone walls
    L(stone_f, socket(hmix, "Factor_Float"))
    L(brick_tex.outputs["Color"], socket(hmix, "A_Color")); L(stone_tex.outputs["Color"], socket(hmix, "B_Color"))
    # mortar joints are the dark lines of the photo: use them as a small bump on brick and stone walls
    bump_amt = N.new("ShaderNodeMath"); bump_amt.operation = "MULTIPLY"; bump_amt.inputs[1].default_value = 0.6
    L(pick_out.outputs[0], bump_amt.inputs[0])
    bump = N.new("ShaderNodeBump"); bump.inputs["Distance"].default_value = 0.01
    L(bump_amt.outputs[0], bump.inputs["Strength"]); L(socket(hmix, "Result_Color", outputs=True), bump.inputs["Height"])
    L(bump.outputs["Normal"], bsdf.inputs["Normal"])


def materials(tex_path):
    M = {}
    m, b = principled("wall", (0.8, 0.75, 0.66), 0.85)
    attr_ramp(m, b, "rand",
              [(0.0, (0.82, 0.78, 0.70)), (0.25, (0.90, 0.88, 0.84)), (0.5, (0.70, 0.66, 0.58)),
               (0.7, (0.62, 0.64, 0.66)), (0.85, (0.74, 0.60, 0.48))],
              campus_stops=[(0.0, (0.52, 0.24, 0.17)), (0.4, (0.60, 0.30, 0.21)), (0.75, (0.80, 0.74, 0.62))])
    if (PH / "brick_wall_09_diff_2k.jpg").exists():
        wall_textures(m, b)
    M["wall"] = m
    m, b = principled("roof", (0.4, 0.4, 0.42), 0.9)
    attr_ramp(m, b, "rand", [(0.0, (0.32, 0.32, 0.34)), (0.3, (0.45, 0.45, 0.46)), (0.6, (0.26, 0.27, 0.30)),
                             (0.8, (0.55, 0.53, 0.50))])
    # roofs: real roof colors projected straight down from the photos (3-inch over campus,
    # NAIP elsewhere); the random palette above stays in the file as the fallback look
    # campus3in_roofs = the 3-inch photo with each roof moved back over its footprint (fix_roof_lean.py)
    for top in ("campus3in_roofs", "campus3in"):
        if (DATA / "imagery" / f"{top}.json").exists():
            m = photo_material("roof", ("medium", "sharp", top), saturation=1.05, haze=False,
                               steep_color=(0.56, 0.54, 0.50))
            break
    M["roof"] = m
    M["glass"] = principled("glass", (0.06, 0.08, 0.11), 0.12, 0.4)[0]
    M["asphalt"] = principled("asphalt", (0.10, 0.10, 0.11), 0.85)[0]
    M["sidewalk"] = principled("sidewalk", (0.62, 0.61, 0.58), 0.9)[0]
    M["marking"] = principled("marking", (0.85, 0.72, 0.20), 0.6)[0]
    M["paint"] = principled("paint", (0.78, 0.78, 0.76), 0.55)[0]     # crosswalk paint
    M["slate"] = principled("slate", (0.032, 0.034, 0.042), 0.75)[0]   # dark pitched roofs
    M["curb"] = principled("curb", (0.50, 0.49, 0.46), 0.9)[0]        # curb stone faces
    M["path"] = principled("path", (0.58, 0.53, 0.44), 0.95)[0]
    M["bridge"] = principled("bridge", (0.45, 0.45, 0.44), 0.85)[0]
    M["green"] = principled("green", (0.02, 0.17, 0.07), 0.6)[0]      # the walkway arch and tower rim
    for name, rgb in (("gatebrick", (0.23, 0.075, 0.048)), ("gateroad", (0.085, 0.087, 0.09)), ("gatewalk", (0.55, 0.53, 0.48)),
                      ("mulch", (0.075, 0.046, 0.03)), ("shrub", (0.075, 0.15, 0.035)), ("bronze", (0.06, 0.045, 0.022)),
                      ("gold", (0.72, 0.47, 0.05)),
                      ("gymwall", (0.62, 0.64, 0.68)), ("gymroof", (0.235, 0.215, 0.205)), ("gymtrim", (0.38, 0.37, 0.37)), ("gymbrick", (0.24, 0.085, 0.055)), ("win", (0.035, 0.08, 0.17)), ("flagred", (0.5, 0.02, 0.025)), ("flagblue", (0.012, 0.035, 0.2)), ("flaggreen", (0.01, 0.12, 0.045)), ("horse", (0.5, 0.33, 0.08)), ("darkroof", (0.072, 0.07, 0.078)), ("lawn", (0.085, 0.165, 0.038)), ("teal", (0.17, 0.33, 0.32)), ("brownroof", (0.15, 0.078, 0.062)), ("graystone", (0.23, 0.215, 0.185)), ("copper", (0.19, 0.285, 0.29)), ("precast", (0.34, 0.235, 0.155)), ("pebble", (0.36, 0.27, 0.18)), ("metalroof", (0.2, 0.245, 0.275)), ("film", (0.62, 0.66, 0.72)), ("tileroof", (0.125, 0.052, 0.04)), ("greenmetal", (0.028, 0.11, 0.105)), ("barnred", (0.30, 0.045, 0.035)), ("pinkwall", (0.62, 0.52, 0.52)), ("tunneldark", (0.025, 0.025, 0.03))):    # the entrance gate
        M[name] = principled(name, rgb, 0.8)[0]
    M["stone"] = principled("stone", (0.78, 0.75, 0.68), 0.75)[0]
    M["dome"] = principled("dome", (0.66, 0.68, 0.66), 0.45, 0.25)[0]
    M["bark"] = principled("bark", (0.20, 0.14, 0.09), 0.95)[0]
    M["leaves"] = leaves_material()
    if (PH / "jacaranda_tree_leaves_diff_2k.jpg").exists():
        M["leaf_card"] = leaf_card_material()
        M["bark"] = bark_material()
    M["lamp"] = principled("lamp_metal", (0.08, 0.08, 0.09), 0.5, 0.8)[0]
    # rounded edges in the shader (a bevel modifier on 300k triangles isn't practical), as in the guide
    for name, r in (("wall", 0.12), ("roof", 0.12), ("stone", 0.15), ("bridge", 0.1)):
        add_bevel(M[name], r)

    m, b = principled("ground_flat", (0.6, 0.6, 0.5), 0.95)
    tex = m.node_tree.nodes.new("ShaderNodeTexImage")
    tex.image = bpy.data.images.load(str(tex_path))
    tex.interpolation = "Linear"
    tex.extension = "EXTEND"
    m.node_tree.links.new(tex.outputs["Color"], b.inputs["Base Color"])
    M["ground_flat"] = m
    # campus_summer (pansharpen_ground.py): 0.2 m summer ground over the campus square, on top of NAIP
    ground_layers = ("coarse", "medium", "sharp") + (("campus_summer",) if (DATA / "imagery" / "campus_summer.jpg").exists() else ())
    M["ground_photo"] = photo_material(layers=ground_layers)
    if PHOTO_STREETS:
        # streets, sidewalks, paths and markings show the aerial photo under them (real asphalt,
        # lane lines, parked cars) instead of flat CG colors; it's mapped by world position, so it
        # lines up exactly with the ground around them
        # (their own copy: the curb faces are vertical, so they get plain concrete, not photo streaks)
        M["street_photo"] = photo_material("street_photo", layers=ground_layers, steep_color=(0.50, 0.49, 0.46))
        for k in ("asphalt", "sidewalk", "path", "marking"):
            M[k] = M["street_photo"]
    return M


PHOTO_STREETS = True  # False = the flat-color streets of stages 6-9


def add_bevel(m, radius):
    nt = m.node_tree
    bev = nt.nodes.new("ShaderNodeBevel")
    bev.inputs["Radius"].default_value = radius
    bev.samples = 4
    nrm_in = nt.nodes["Principled BSDF"].inputs["Normal"]
    if nrm_in.links and nrm_in.links[0].from_node.bl_idname == "ShaderNodeBump":
        nrm_in = nrm_in.links[0].from_node.inputs["Normal"]  # bevel feeds the bump, the bump feeds the BSDF
    nt.links.new(bev.outputs["Normal"], nrm_in)


def leaves_material():
    """Each tree instance gets its own green from Object Info > Random, so woods aren't one flat color."""
    m, b = principled("leaves", (0.13, 0.25, 0.08), 0.8)
    nt = m.node_tree
    info = nt.nodes.new("ShaderNodeObjectInfo")
    ramp = nt.nodes.new("ShaderNodeValToRGB")
    el = ramp.color_ramp.elements
    el[0].position, el[0].color = 0.0, (0.07, 0.15, 0.04, 1)
    el[1].position, el[1].color = 1.0, (0.20, 0.30, 0.09, 1)
    mid = el.new(0.55); mid.color = (0.12, 0.24, 0.07, 1)
    nt.links.new(info.outputs["Random"], ramp.inputs["Fac"])
    nt.links.new(ramp.outputs["Color"], b.inputs["Base Color"])
    # no subsurface: on these low-poly crowns it shows as brown-purple facets (seen in the 4K capitol frame)
    return m


PH = DATA / "assets" / "polyhaven"  # CC0 assets from polyhaven.com (see NOTES.md credits)
HDRI_SUN_AZ = 124.2     # compass azimuth of the HDRI's sun at zero rotation (probed by rendering toward it)
HDRI_STRENGTH = 2.2     # tuned on test frames: horizon reads as bright haze, clouds keep detail


def leaf_card_material():
    """Real leaves: the jacaranda_tree leaf sprigs (color + cutout + normal), lit from both sides
    (80% leaf surface, 20% light passing through), each tree instance a slightly different green."""
    m = bpy.data.materials.new("leaf_card"); m.use_nodes = True
    nt = m.node_tree; N = nt.nodes; L = nt.links.new
    bsdf = N["Principled BSDF"]; out = N["Material Output"]
    def img(name, color=True):
        t = N.new("ShaderNodeTexImage")
        t.image = bpy.data.images.load(str(PH / name), check_existing=True)
        if not color:
            t.image.colorspace_settings.name = "Non-Color"
        return t
    diff, alpha, nor = img("jacaranda_tree_leaves_diff_2k.jpg"), img("jacaranda_tree_leaves_alpha_2k.png", False), \
        img("jacaranda_tree_leaves_nor_gl_2k.jpg", False)
    info = N.new("ShaderNodeObjectInfo")
    hsv = N.new("ShaderNodeHueSaturation")  # per-tree variation around the photo's green
    vary = N.new("ShaderNodeMapRange"); vary.inputs["To Min"].default_value = 0.95; vary.inputs["To Max"].default_value = 1.4
    hue = N.new("ShaderNodeMapRange"); hue.inputs["To Min"].default_value = 0.47; hue.inputs["To Max"].default_value = 0.53
    L(info.outputs["Random"], vary.inputs["Value"]); L(info.outputs["Random"], hue.inputs["Value"])
    L(vary.outputs[0], hsv.inputs["Value"]); L(hue.outputs[0], hsv.inputs["Hue"])
    L(diff.outputs["Color"], hsv.inputs["Color"])
    L(hsv.outputs["Color"], bsdf.inputs["Base Color"])
    bsdf.inputs["Roughness"].default_value = 0.55
    nm = N.new("ShaderNodeNormalMap"); L(nor.outputs["Color"], nm.inputs["Color"]); L(nm.outputs["Normal"], bsdf.inputs["Normal"])
    tr = N.new("ShaderNodeBsdfTranslucent"); L(hsv.outputs["Color"], tr.inputs["Color"])
    leaf = N.new("ShaderNodeMixShader"); leaf.inputs["Fac"].default_value = 0.2
    L(bsdf.outputs[0], leaf.inputs[1]); L(tr.outputs[0], leaf.inputs[2])
    cut = N.new("ShaderNodeMixShader"); see = N.new("ShaderNodeBsdfTransparent")
    L(alpha.outputs["Color"], cut.inputs["Fac"]); L(see.outputs[0], cut.inputs[1]); L(leaf.outputs[0], cut.inputs[2])
    L(cut.outputs[0], out.inputs["Surface"])
    return m


def bark_material():
    """Jacaranda trunk bark, mapped by object coordinates (the low-poly trunk has no UVs)."""
    m, b = principled("bark", (0.2, 0.14, 0.09), 0.95)
    nt = m.node_tree
    tc = nt.nodes.new("ShaderNodeTexCoord")
    mp = nt.nodes.new("ShaderNodeMapping"); mp.inputs["Scale"].default_value = (1.2, 1.2, 0.6)
    t = nt.nodes.new("ShaderNodeTexImage"); t.projection = "BOX"; t.projection_blend = 0.3
    t.image = bpy.data.images.load(str(PH / "jacaranda_tree_trunk_diff_2k.jpg"), check_existing=True)
    nt.links.new(tc.outputs["Object"], mp.inputs["Vector"]); nt.links.new(mp.outputs["Vector"], t.inputs["Vector"])
    nt.links.new(t.outputs["Color"], b.inputs["Base Color"])
    return m


HAZE_COLOR = (0.62, 0.71, 0.84)
HAZE_DIST = 45000.0  # meters for ~63% haze
HAZE_STRENGTH = 0.45  # emission matched to the horizon sky at sky strength 0.25


def add_haze(m):
    """Aerial perspective: blend the surface toward the horizon color with camera distance
    (1 - exp(-d / HAZE_DIST)). Cheaper than a volume over 120 km, and only distance matters here."""
    nt = m.node_tree
    out = nt.nodes["Material Output"]
    bsdf_out = out.inputs["Surface"].links[0].from_socket
    cam = nt.nodes.new("ShaderNodeCameraData")
    div = nt.nodes.new("ShaderNodeMath"); div.operation = "DIVIDE"; div.inputs[1].default_value = -HAZE_DIST
    exp = nt.nodes.new("ShaderNodeMath"); exp.operation = "EXPONENT"
    inv = nt.nodes.new("ShaderNodeMath"); inv.operation = "SUBTRACT"; inv.inputs[0].default_value = 1.0
    emi = nt.nodes.new("ShaderNodeEmission")
    emi.inputs["Color"].default_value = (*HAZE_COLOR, 1); emi.inputs["Strength"].default_value = HAZE_STRENGTH
    mix = nt.nodes.new("ShaderNodeMixShader")
    L = nt.links.new
    L(cam.outputs["View Distance"], div.inputs[0]); L(div.outputs[0], exp.inputs[0])
    L(exp.outputs[0], inv.inputs[1]); L(inv.outputs[0], mix.inputs["Fac"])
    L(bsdf_out, mix.inputs[1]); L(emi.outputs[0], mix.inputs[2]); L(mix.outputs[0], out.inputs["Surface"])


def photo_material(name="ground_photo", layers=("coarse", "medium", "sharp"), saturation=1.18, haze=True,
                   steep_color=None):
    """Ground from three aerial layers, chosen by position: sharp over medium over coarse.

    Each layer is an image over a known square in local meters; outside its square the image
    texture (extension CLIP) has alpha 0, so the next coarser layer shows through. Works on every
    terrain object without UVs, because it maps world position straight to each image.
    """
    m, b = principled(name, (0.4, 0.45, 0.3), 0.95 if haze else 0.8)
    nt = m.node_tree
    geo = nt.nodes.new("ShaderNodeNewGeometry")
    color = None
    graded = False
    for layer in layers:
        # NAIP layers de-hazed and white-balanced by grade_imagery.py, when that has been run
        if (DATA / "imagery" / f"{layer}_graded.jpg").exists():
            layer, graded = f"{layer}_graded", True
        meta = json.loads((DATA / "imagery" / f"{layer}.json").read_text())
        s = 1.0 / meta["size"]
        mp = nt.nodes.new("ShaderNodeMapping"); mp.vector_type = "POINT"
        mp.inputs["Scale"].default_value = (s, s, 1)
        mp.inputs["Location"].default_value = (-meta["x_min"] * s, -meta["y_min"] * s, 0)
        tex = nt.nodes.new("ShaderNodeTexImage")
        tex.image = bpy.data.images.load(str(DATA / "imagery" / f"{layer}.jpg"), check_existing=True)
        tex.interpolation = "Cubic" if layer in ("sharp", "sharp_graded", "campus3in", "campus3in_roofs", "campus_summer") else "Linear"
        tex.extension = "CLIP"
        nt.links.new(geo.outputs["Position"], mp.inputs["Vector"])
        nt.links.new(mp.outputs["Vector"], tex.inputs["Vector"])
        if color is None:
            color = tex.outputs["Color"]
            continue
        mix = nt.nodes.new("ShaderNodeMix"); mix.data_type = "RGBA"
        nt.links.new(tex.outputs["Alpha"], socket(mix, "Factor_Float"))
        nt.links.new(color, socket(mix, "A_Color"))
        nt.links.new(tex.outputs["Color"], socket(mix, "B_Color"))
        color = socket(mix, "Result_Color", outputs=True)
    # grade: NAIP's stretch reads cool and flat; warm it slightly and lift saturation
    hsv = nt.nodes.new("ShaderNodeHueSaturation")
    hsv.inputs["Saturation"].default_value = saturation
    hsv.inputs["Value"].default_value = 0.95
    warm = nt.nodes.new("ShaderNodeMix"); warm.data_type = "RGBA"; warm.blend_type = "MULTIPLY"
    socket(warm, "Factor_Float").default_value = 1.0
    # graded layers are already white-balanced warm; don't warm them twice
    socket(warm, "B_Color").default_value = (1.0, 1.0, 1.0, 1) if graded else (1.04, 1.0, 0.90, 1)
    nt.links.new(color, hsv.inputs["Color"])
    nt.links.new(hsv.outputs["Color"], socket(warm, "A_Color"))
    final = socket(warm, "Result_Color", outputs=True)
    if steep_color is not None:
        # a top-down photo on a near-vertical face (steps between roof levels) shows as long
        # streaks; such faces are walls in reality, so they get a plain facade color instead
        sep = nt.nodes.new("ShaderNodeSeparateXYZ")
        nt.links.new(geo.outputs["Normal"], sep.inputs["Vector"])
        # campus roofs are lidar surfaces: flat or gently pitched, so anything steeper than ~35-45
        # deg is a step between levels; elsewhere keep real pitched roofs, only walls-steep goes
        steep = []
        for lo, hi in ((0.35, 0.6), (0.72, 0.85)):
            mr = nt.nodes.new("ShaderNodeMapRange"); mr.clamp = True
            mr.inputs["From Min"].default_value, mr.inputs["From Max"].default_value = lo, hi
            mr.inputs["To Min"].default_value, mr.inputs["To Max"].default_value = 1.0, 0.0
            nt.links.new(sep.outputs["Z"], mr.inputs["Value"])
            steep.append(mr.outputs["Result"])
        camp = nt.nodes.new("ShaderNodeAttribute"); camp.attribute_type = "GEOMETRY"; camp.attribute_name = "campus"
        pick = nt.nodes.new("ShaderNodeMix"); pick.data_type = "FLOAT"
        nt.links.new(camp.outputs["Fac"], socket(pick, "Factor_Float"))
        nt.links.new(steep[0], socket(pick, "A_Float")); nt.links.new(steep[1], socket(pick, "B_Float"))
        st = nt.nodes.new("ShaderNodeMix"); st.data_type = "RGBA"
        nt.links.new(socket(pick, "Result_Float", outputs=True), socket(st, "Factor_Float"))
        nt.links.new(final, socket(st, "A_Color"))
        socket(st, "B_Color").default_value = (*steep_color, 1)
        final = socket(st, "Result_Color", outputs=True)
    nt.links.new(final, b.inputs["Base Color"])
    if haze:
        add_haze(m)
    return m


def curvature_drop(x, y, flat_r=3000.0, R=6371000.0):
    """Earth curvature, zero inside flat_r (where buildings stand) and growing as d^2/2R beyond."""
    d = np.maximum(np.hypot(x, y) - flat_r, 0.0)
    return d * d / (2 * R)


def build_ring(name, z0, mat, coll, hole):
    """A coarse terrain square with its middle cut out where finer terrain lies (hole = x0,y0,x1,y1).
    Vertices under the finer terrain drop 3 m so the seam overlaps instead of leaving a gap."""
    z = np.load(DATA / "dem" / f"ring_{name}.npy")
    meta = json.loads((DATA / "dem" / f"ring_{name}.json").read_text())
    n, res, half = meta["n"], meta["res"], meta["half"]
    xs = -half + np.arange(n) * res
    X, Y = np.meshgrid(xs, -xs)  # row 0 = north
    inside = (X > hole[0]) & (X < hole[2]) & (Y > hole[1]) & (Y < hole[3])
    Z = z - z0 - curvature_drop(X, Y) - 3.0 * inside
    verts = np.column_stack([X.ravel(), Y.ravel(), Z.ravel()])
    idx = np.arange(n * n).reshape(n, n)
    q = np.stack([idx[1:, :-1], idx[1:, 1:], idx[:-1, 1:], idx[:-1, :-1]], axis=-1).reshape(-1, 4)
    ins = inside.ravel()
    q = q[~ins[q].all(axis=1)]  # drop quads entirely under the finer terrain
    me = fast_mesh(f"terrain_{name}", verts, q, 4)
    me.polygons.foreach_set("use_smooth", np.ones(len(q), bool))
    me.materials.append(mat)
    link(bpy.data.objects.new(f"Terrain_{name}", me), coll)
    log(f"ring {name}: {n}x{n} at {res:g} m, {len(q):,} quads, horizon drop {curvature_drop(half, 0):.0f} m")


# --- scene parts ----------------------------------------------------------------
def build_terrain(area, z0, mat, coll, step):
    z = np.load(DATA / "dem" / f"dem_{area}.npy")
    meta = json.loads((DATA / "dem" / f"dem_{area}.json").read_text())
    z = z[::step, ::step]
    H, W = z.shape
    c = meta["cell"] * step
    xs = meta["x_min"] + np.arange(W) * c
    ys = meta["y_max"] - np.arange(H) * c
    X, Y = np.meshgrid(xs, ys)
    verts = np.column_stack([X.ravel(), Y.ravel(), (z - z0 - curvature_drop(X, Y)).ravel()])
    idx = np.arange(H * W).reshape(H, W)
    # rows run north->south, so (r+1) is south: order a quad CCW seen from above
    a, b = idx[1:, :-1], idx[1:, 1:]
    cc, d = idx[:-1, 1:], idx[:-1, :-1]
    faces = np.stack([a, b, cc, d], axis=-1).reshape(-1, 4)
    me = fast_mesh("terrain", verts, faces, 4)
    uv = me.uv_layers.new(name="UVMap")
    u = (verts[:, 0] - meta["x_min"]) / (meta["x_max"] - meta["x_min"])
    v = (verts[:, 1] - meta["y_min"]) / (meta["y_max"] - meta["y_min"])
    vi = faces.ravel()
    uv.data.foreach_set("uv", np.column_stack([u[vi], v[vi]]).astype(np.float32).ravel())
    me.polygons.foreach_set("use_smooth", np.ones(len(faces), bool))
    me.materials.append(mat)
    obj = link(bpy.data.objects.new("Terrain", me), coll)
    log(f"terrain {W}x{H} at {c:g} m, {len(faces):,} quads")
    return obj, meta


def build_npz(path, name, mat_names, M, table, coll):
    d = np.load(path)
    v, t, mat, bid = d["verts"], d["tris"], d["mat"], d["bid"]
    me = fast_mesh(name, v, t, 3)
    for n in mat_names:
        me.materials.append(M[n])
    me.polygons.foreach_set("material_index", mat.astype(np.int32))
    if (bid >= 0).any():
        seeds = np.array([r["seed"] for r in table], np.float32) / 65535.0
        campus = np.array([1.0 if r["on_campus"] else 0.0 for r in table], np.float32)
        ok = bid >= 0
        face_attr(me, "rand", np.where(ok, seeds[np.maximum(bid, 0)], 0.5))
        face_attr(me, "campus", np.where(ok, campus[np.maximum(bid, 0)], 0.0))
        face_attr(me, "bid", bid, "INT")
        # buildings described from the reference footage (config/building_specs.json, via the table)
        smat = np.array([SPEC_MAT.get(r.get("wall_mat"), 0) for r in table], np.float32)
        srgb = np.array([r.get("wall_rgb") or (0, 0, 0) for r in table], np.float32)
        b = np.maximum(bid, 0)
        face_attr(me, "spec_mat", np.where(ok, smat[b], 0.0))
        for i, ch in enumerate("rgb"):
            face_attr(me, f"spec_{ch}", np.where(ok, srgb[b, i], 0.0))
    obj = link(bpy.data.objects.new(name, me), coll)
    return obj, len(t)


def asset_tree(M, coll, kind="round", index=0):
    """Low-poly trees, all ~8.6 m tall at scale 1 so lidar heights scale them right.
    round: broad deciduous crown; oval: taller narrower crown (tulip poplar, oak in woods);
    conifer: stacked cones (cedars, pines on the bluffs)."""
    from mathutils import Matrix
    bm = bmesh.new()
    bmesh.ops.create_cone(bm, cap_ends=True, segments=6, radius1=0.28, radius2=0.18, depth=3.2,
                          matrix=Matrix.Translation((0, 0, 1.6)))
    n_trunk = len(bm.faces)
    if kind == "conifer":
        for z, r, h in ((1.2, 2.4, 3.6), (3.4, 1.9, 3.2), (5.4, 1.3, 3.2)):
            bmesh.ops.create_cone(bm, cap_ends=True, segments=8, radius1=r, radius2=0.05, depth=h,
                                  matrix=Matrix.Translation((0, 0, z + h / 2)))
    cards = kind != "conifer" and "leaf_card" in M
    rad, cz, sz = (3.0, 5.6, 1.15) if kind == "round" else (2.3, 5.4, 1.45)
    if kind != "conifer":
        # with leaf cards the solid crown shrinks to a shaded core, so gaps between sprigs read as depth
        core = rad * (0.8 if cards else 1.0)
        bmesh.ops.create_icosphere(bm, subdivisions=2, radius=core, matrix=Matrix.Translation((0, 0, cz)))
        for v in bm.verts[:]:
            if v.co.z > 2.7:  # stretch and jitter the crown so it isn't a perfect ball
                v.co.z = cz + (v.co.z - cz) * sz
                v.co.x *= 1 + 0.12 * math.sin(v.co.y * 3.1)
                v.co.y *= 1 + 0.12 * math.cos(v.co.x * 2.7)
    # bark = faces hugging the trunk axis (face order is not creation order, so match by shape)
    for f in bm.faces:
        f.material_index = 0 if all(math.hypot(v.co.x, v.co.y) <= 0.3 and v.co.z <= 3.3 for v in f.verts) else 1
    if cards:
        # leaf cards: square sprig textures scattered over the crown shell, facing outward with a
        # random tilt and spin; material slot 2, UVs over the whole leaf texture
        uv = bm.loops.layers.uv.new("UVMap")
        rng = np.random.default_rng(100 + index)
        n, size = (64, 2.2) if kind == "round" else (52, 2.0)
        for _ in range(n):
            d = rng.normal(size=3); d[2] = abs(d[2]) * 0.8 + d[2] * 0.2  # favor the upper crown
            d = Vector(d).normalized()
            c = Vector((d.x * rad, d.y * rad, cz + d.z * rad * sz)) * 1.0
            c.xy *= rng.uniform(0.85, 1.05)
            nrm = (d + Vector(rng.normal(scale=0.45, size=3))).normalized()
            t1 = nrm.orthogonal().normalized()
            ang = rng.uniform(0, 2 * math.pi)
            t1 = (t1 * math.cos(ang) + nrm.cross(t1) * math.sin(ang)).normalized()
            t2 = nrm.cross(t1).normalized()
            s = size * rng.uniform(0.8, 1.2) / 2
            vs = [bm.verts.new(c + (t1 * a + t2 * b) * s) for a, b in ((-1, -1), (1, -1), (1, 1), (-1, 1))]
            f = bm.faces.new(vs)
            f.material_index = 2
            for loop, (u, w) in zip(f.loops, ((0, 0), (1, 0), (1, 1), (0, 1))):
                loop[uv].uv = (u, w)
    me = bpy.data.meshes.new(f"tree_{kind}"); bm.to_mesh(me); bm.free()
    me.materials.append(M["bark"]); me.materials.append(M["leaves"])
    if cards:
        me.materials.append(M["leaf_card"])
    me.polygons.foreach_set("use_smooth", np.ones(len(me.polygons), bool))
    # names sort in variant order: Collection Info lists separated children alphabetically
    return link(bpy.data.objects.new(f"asset_tree_{index}_{kind}", me), coll)


def tree_assets(M, parent):
    """A collection of the tree kinds, in variant order 0, 1, 2."""
    c = bpy.data.collections.new("TreeAssets")
    parent.children.link(c)
    for i, k in enumerate(("round", "oval", "conifer")):
        asset_tree(M, c, k, i)
    return c


def tree_variants(trees, seed=10):
    """Pick a kind per tree: ~12% conifers, tall trees mostly oval, the rest round."""
    rng = np.random.default_rng(seed)
    u = rng.random(len(trees))
    tall = trees[:, 3] > 1.9
    return np.where(u < 0.12, 2, np.where(tall & (u < 0.7), 1, 0)).astype(np.int32)


def asset_lamp(M, coll):
    import mathutils
    bm = bmesh.new()
    bmesh.ops.create_cone(bm, cap_ends=True, segments=8, radius1=0.09, radius2=0.06, depth=6.5,
                          matrix=mathutils.Matrix.Translation((0, 0, 3.25)))
    bmesh.ops.create_cube(bm, size=1.0, matrix=mathutils.Matrix.Translation((0.8, 0, 6.4)) @
                          mathutils.Matrix.Diagonal((1.6, 0.08, 0.08, 1)))
    bmesh.ops.create_cube(bm, size=1.0, matrix=mathutils.Matrix.Translation((1.55, 0, 6.3)) @
                          mathutils.Matrix.Diagonal((0.55, 0.25, 0.14, 1)))
    me = bpy.data.meshes.new("lamp"); bm.to_mesh(me); bm.free()
    me.materials.append(M["lamp"])
    return link(bpy.data.objects.new("asset_lamp", me), coll)


def scatter(name, arr, asset, coll, variants=None):
    """Points + a Geometry Nodes modifier that instances `asset` on them (scale, z-rotation per point).
    asset may be an object, or a collection whose children are picked per point by `variants`."""
    me = bpy.data.meshes.new(name + "_points")
    me.vertices.add(len(arr))
    me.vertices.foreach_set("co", np.ascontiguousarray(arr[:, :3], np.float32).ravel())
    for i, attr in ((3, "scale"), (4, "rot")):
        a = me.attributes.new(attr, "FLOAT", "POINT")
        a.data.foreach_set("value", np.ascontiguousarray(arr[:, i], np.float32))
    if variants is not None:
        a = me.attributes.new("variant", "INT", "POINT")
        a.data.foreach_set("value", np.ascontiguousarray(variants, np.int32))
    obj = link(bpy.data.objects.new(name, me), coll)

    ng = bpy.data.node_groups.new(name + "_instancer", "GeometryNodeTree")
    ng.interface.new_socket("Geometry", in_out="INPUT", socket_type="NodeSocketGeometry")
    ng.interface.new_socket("Geometry", in_out="OUTPUT", socket_type="NodeSocketGeometry")
    n = ng.nodes
    gin, gout = n.new("NodeGroupInput"), n.new("NodeGroupOutput")
    inst = n.new("GeometryNodeInstanceOnPoints")
    sc = n.new("GeometryNodeInputNamedAttribute"); sc.data_type = "FLOAT"; sc.inputs["Name"].default_value = "scale"
    rt = n.new("GeometryNodeInputNamedAttribute"); rt.data_type = "FLOAT"; rt.inputs["Name"].default_value = "rot"
    xyz = n.new("ShaderNodeCombineXYZ")
    L = ng.links.new
    L(gin.outputs[0], inst.inputs["Points"])
    if isinstance(asset, bpy.types.Collection):
        info = n.new("GeometryNodeCollectionInfo")
        info.inputs["Collection"].default_value = asset
        info.inputs["Separate Children"].default_value = True
        info.inputs["Reset Children"].default_value = True
        L(socket(info, "Instances", outputs=True) if "Instances" in info.outputs else info.outputs[0], inst.inputs["Instance"])
        inst.inputs["Pick Instance"].default_value = True
        va = n.new("GeometryNodeInputNamedAttribute"); va.data_type = "INT"; va.inputs["Name"].default_value = "variant"
        L(socket(va, "Attribute", outputs=True), inst.inputs["Instance Index"])
    else:
        info = n.new("GeometryNodeObjectInfo"); info.inputs["Object"].default_value = asset
        L(info.outputs["Geometry"], inst.inputs["Instance"])
    L(socket(sc, "Attribute", outputs=True), inst.inputs["Scale"])
    L(socket(rt, "Attribute", outputs=True), xyz.inputs["Z"])
    try:
        e2r = n.new("FunctionNodeEulerToRotation")
        L(xyz.outputs[0], e2r.inputs[0]); L(e2r.outputs[0], inst.inputs["Rotation"])
    except RuntimeError:
        L(xyz.outputs[0], inst.inputs["Rotation"])
    L(inst.outputs["Instances"], gout.inputs[0])
    obj.modifiers.new("instancer", "NODES").node_group = ng
    return obj


def add_cameras(cfg, coll):
    for name, c in cfg["cameras"].items():
        if name.startswith("_"):
            continue
        cam = bpy.data.cameras.new(name)
        cam.clip_start, cam.clip_end = 1.0, 150000.0
        if "ortho_scale" in c:
            cam.type = "ORTHO"; cam.ortho_scale = c["ortho_scale"]
        else:
            cam.lens = c.get("lens_mm", 35)
            # depth of field focused on the target, as in the guide; f-stop set per camera
            cam.dof.use_dof = True
            cam.dof.focus_distance = (Vector(c["target"]) - Vector(c["location"])).length
            cam.dof.aperture_fstop = c.get("fstop", 4.0)
        obj = link(bpy.data.objects.new(f"CAM_{name}", cam), coll)
        loc, tgt = Vector(c["location"]), Vector(c["target"])
        obj.location = loc
        up = "Y" if abs((tgt - loc).normalized().z) < 0.99 else "Y"
        obj.rotation_euler = (tgt - loc).to_track_quat("-Z", up).to_euler()
        if bpy.context.scene.camera is None or name == "hero":
            bpy.context.scene.camera = obj


SUN_ENERGY = 5.0
SUN_COLOR = (1.0, 0.94, 0.84)
SKY_FILL = 0.2
VIEW_LOOK = "AgX - High Contrast"
EXPOSURE = -0.7


def add_light(coll, elevation=38.0, azimuth=165.0):
    """Sun at a compass azimuth (deg from north, clockwise) and elevation, plus a physical sky.

    Stage 10: config/sun.json (measure_sun.py) holds the sun measured from the photo's shadows,
    so 3D shadows land on the photo's. The sky is Blender's multiple-scattering sky turned to the
    same sun (its rotation equals the compass azimuth; checked by probing the sky's bright side),
    with its own sun disc off: the Sun lamp does the direct light, the sky the fill and the backdrop.
    """
    sj = ROOT / "config" / "sun.json"
    if sj.exists():
        s = json.loads(sj.read_text())
        elevation, azimuth = s["elevation_deg"], s["azimuth_deg"]
        log(f"sun from photo shadows: azimuth {azimuth:.0f}, elevation {elevation:.0f}")
    sun = bpy.data.lights.new("sun", "SUN")
    # warm and a touch stronger, with less blue sky fill below: crisper shadows, like the guide's look
    sun.energy, sun.angle = SUN_ENERGY, math.radians(0.6)
    sun.color = SUN_COLOR
    obj = link(bpy.data.objects.new("Sun", sun), coll)
    e, a = math.radians(elevation), math.radians(azimuth)
    to_sun = Vector((math.sin(a) * math.cos(e), math.cos(a) * math.cos(e), math.sin(e)))
    obj.rotation_euler = (-to_sun).to_track_quat("-Z", "Y").to_euler()
    obj["elevation_deg"], obj["azimuth_deg"] = elevation, azimuth

    w = bpy.data.worlds.new("world"); bpy.context.scene.world = w
    w.use_nodes = True
    nt = w.node_tree
    bg = nt.nodes["Background"]
    sky = nt.nodes.new("ShaderNodeTexSky")
    sky.sky_type = "MULTIPLE_SCATTERING"
    sky.sun_disc = False
    sky.sun_elevation, sky.sun_rotation = math.radians(elevation), math.radians(azimuth)
    sky.altitude = 250.0
    sky.aerosol_density = 1.6  # a little Kentucky summer haze
    nt.links.new(sky.outputs["Color"], bg.inputs["Color"])
    bg.inputs["Strength"].default_value = SKY_FILL

    hdr = PH / "kloofendal_48d_partly_cloudy_puresky_4k.hdr"
    if hdr.exists():
        # a real cloudy sky (Poly Haven, CC0), seen by the camera only, as in the guide; the
        # physical sky above still lights the town. Turn it clockwise so its sun (HDRI_SUN_AZ) lands on
        # the photo's sun; checked by rendering small frames toward and away from that azimuth.
        env = nt.nodes.new("ShaderNodeTexEnvironment")
        env.image = bpy.data.images.load(str(hdr), check_existing=True)
        tc = nt.nodes.new("ShaderNodeTexCoord"); mp = nt.nodes.new("ShaderNodeMapping")
        turn = (azimuth - HDRI_SUN_AZ) % 360
        mp.inputs["Rotation"].default_value = (0, 0, math.radians(turn))
        nt.links.new(tc.outputs["Generated"], mp.inputs["Vector"]); nt.links.new(mp.outputs["Vector"], env.inputs["Vector"])
        cam_bg = nt.nodes.new("ShaderNodeBackground"); cam_bg.inputs["Strength"].default_value = HDRI_STRENGTH
        nt.links.new(env.outputs["Color"], cam_bg.inputs["Color"])
        lp = nt.nodes.new("ShaderNodeLightPath"); mix = nt.nodes.new("ShaderNodeMixShader")
        out = nt.nodes["World Output"]
        nt.links.new(lp.outputs["Is Camera Ray"], mix.inputs["Fac"])
        nt.links.new(bg.outputs[0], mix.inputs[1]); nt.links.new(cam_bg.outputs[0], mix.inputs[2])
        nt.links.new(mix.outputs[0], out.inputs["Surface"])
        log(f"cloudy sky (camera only), turned {turn:.1f} deg so its sun is at {azimuth:.0f}")


def render_settings(scene):
    scene.unit_settings.system = "METRIC"
    try:
        scene.render.engine = "CYCLES"
        scene.cycles.samples = 128
        scene.cycles.max_bounces = 6
        scene.cycles.use_denoising = True
    except (TypeError, AttributeError):
        log("Cycles unavailable, using EEVEE")
        scene.render.engine = "BLENDER_EEVEE"
    scene.render.resolution_x, scene.render.resolution_y = 1920, 1080
    try:
        scene.view_settings.view_transform = "AgX"
        scene.view_settings.look = VIEW_LOOK
        scene.view_settings.exposure = EXPOSURE  # tuned on test frames: mean luminance ~0.5, nothing clipped
    except TypeError as ex:
        log("color management:", ex)


def main():
    argv = sys.argv[sys.argv.index("--") + 1:] if "--" in sys.argv else []
    ap = argparse.ArgumentParser()
    ap.add_argument("--area", default="full")
    ap.add_argument("--terrain-step", type=int, default=2, help="DEM cells per terrain vertex (2 -> 4 m)")
    ap.add_argument("--ground", choices=("photo", "flat"), default="photo",
                    help="photo: aerial layers + horizon rings (stage 8); flat: painted colors only (stage 7)")
    ap.add_argument("--out", default=None, help="output .blend name (default ksu_<area>.blend)")
    args = ap.parse_args(argv)

    bpy.ops.wm.read_factory_settings(use_empty=True)
    scene = bpy.context.scene
    cfg = json.loads((ROOT / "config" / "ksu.json").read_text(encoding="utf-8"))
    mesh_dir = DATA / "mesh" / args.area
    man = json.loads((mesh_dir / "manifest.json").read_text())
    table = json.loads((mesh_dir / "buildings_table.json").read_text())
    z0 = man["z0"]

    M = materials(DATA / "textures" / f"ground_flat_{args.area}.png")
    C = {n: collection(n) for n in ("Terrain", "Buildings_Inner", "Buildings_Outer", "Streets", "Bridges",
                                    "Landmarks", "Trees", "Lamps", "Cameras", "Lights")}
    assets = collection("Assets", hide=True)

    ground = M["ground_photo"] if args.ground == "photo" else M["ground_flat"]
    _, meta = build_terrain(args.area, z0, ground, C["Terrain"], args.terrain_step)
    if args.ground == "photo":
        # rings reach the horizon; each one's hole is the finer terrain inside it
        build_ring("mid", z0, ground, C["Terrain"], (meta["x_min"], meta["y_min"], meta["x_max"], meta["y_max"]))
        mid = json.loads((DATA / "dem" / "ring_mid.json").read_text())["half"]
        build_ring("far", z0, ground, C["Terrain"], (-mid, -mid, mid, mid))
    mats = man["materials"]
    tri = {}
    for name in man["files"]:
        target = (C["Buildings_Inner"] if name == "inner_buildings" else C["Streets"] if name == "inner_streets"
                  else C["Bridges"] if name == "bridges" else C["Landmarks"] if name == "landmarks"
                  else C["Buildings_Outer"])
        obj, tri[name] = build_npz(mesh_dir / f"{name}.npz", name, mats, M, table, target)
        if name == "inner_streets" and PHOTO_STREETS:
            # the street sheets float 0.3-0.45 m over the terrain; their edge shadows drew black
            # outlines along every path. Showing the photo, they needn't cast shadows at all.
            obj.visible_shadow = False
    log(f"meshes: {len(tri)} objects, {sum(tri.values()):,} triangles")

    props = DATA / "props" / args.area
    trees = np.load(props / "trees.npy"); lamps = np.load(props / "lamps.npy")
    scatter("trees", trees, tree_assets(M, assets), C["Trees"], tree_variants(trees))
    scatter("lamps", lamps, asset_lamp(M, assets), C["Lamps"])
    log(f"instances: {len(trees):,} trees, {len(lamps):,} lamps")

    add_cameras(cfg, C["Cameras"])
    add_light(C["Lights"])
    render_settings(scene)
    scene["z0"] = z0
    scene["anchor_lat"], scene["anchor_lon"] = cfg["anchor"]["lat"], cfg["anchor"]["lon"]

    out = DATA / "blend" / (args.out or f"ksu_{args.area}.blend")
    out.parent.mkdir(parents=True, exist_ok=True)
    bpy.ops.wm.save_as_mainfile(filepath=str(out), compress=True)
    log(f"saved {out} ({out.stat().st_size / 1e6:.1f} MB)")


main()
