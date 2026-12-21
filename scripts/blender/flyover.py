"""Flyover animation of the KSU campus: a camera on a smooth path, rendered as a PNG sequence.

  blender --background data/blend/ksu_full.blend --python-exit-code 1 --python scripts/blender/flyover.py -- \
          --seconds 20 --fps 24 --res 1920 --samples 48
  ffmpeg -framerate 24 -i data/renders/flyover/frame_%04d.png -c:v libx264 -crf 18 -pix_fmt yuv420p \
         data/renders/ksu_flyover.mp4

The path comes in high from the south-east over The Halls and Whitney Young, crosses the campus core
(Hathaway, Kentucky Hall, Atwood, Blazer Library) at ~150 m, swings round the north side and ends
looking south-west over campus toward downtown and the Capitol. Positions and look-at targets are
Catmull-Rom splines through the key points below; the camera moves at constant ground speed
(arc-length reparametrized) with eased start and end. Every frame is keyed.

Frames already on disk are skipped (overwrite off), so an interrupted render resumes where it stopped.
--preview renders every Nth frame small into data/renders/flyover_preview/ to check the path.
"""
import argparse
import json
import sys
import time
from pathlib import Path

import bpy
import numpy as np
from mathutils import Vector

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(Path(__file__).parent))
from render_test import use_gpu  # noqa: E402

# (camera position, look-at target) in local metres; ground on campus is about -20..0
KEYS = [
    ((900, -800, 320), (0, 0, -10)),
    ((500, -450, 210), (-20, 20, -10)),
    ((200, -150, 150), (-80, 80, -10)),
    ((-100, 150, 140), (-350, -150, -10)),
    ((-250, 450, 170), (-250, -150, -10)),
    ((100, 650, 230), (-200, -300, -10)),
    ((350, 750, 280), (-400, -500, -20)),
]
LENS_MM = 30
MIN_CLEARANCE_M = 80


def catmull_rom(P, n):
    """n points along a centripetal-free (uniform) Catmull-Rom spline through all of P."""
    P = np.asarray(P, float)
    P = np.vstack([2 * P[0] - P[1], P, 2 * P[-1] - P[-2]])
    out = []
    segs = len(P) - 3
    for i in range(segs):
        p0, p1, p2, p3 = P[i:i + 4]
        for t in np.linspace(0, 1, n // segs, endpoint=False):
            t2, t3 = t * t, t * t * t
            out.append(0.5 * (2 * p1 + (-p0 + p2) * t + (2 * p0 - 5 * p1 + 4 * p2 - p3) * t2
                              + (-p0 + 3 * p1 - 3 * p2 + p3) * t3))
    out.append(P[-2])
    return np.array(out)


def ease(s, edge=0.15):
    """0..1 -> 0..1, constant speed in the middle, smooth (zero-speed) start and end over `edge`."""
    s = np.asarray(s, float)
    # integrate a trapezoid speed profile
    v = np.where(s < edge, s / edge, np.where(s > 1 - edge, (1 - s) / edge, 1.0))
    d = np.cumsum(v); d -= d[0]
    return d / d[-1]


def path(frames):
    dense = 4000
    pos = catmull_rom([k[0] for k in KEYS], dense)
    tgt = catmull_rom([k[1] for k in KEYS], dense)
    seg = np.linalg.norm(np.diff(pos, axis=0), axis=1)
    arc = np.concatenate([[0], np.cumsum(seg)]); arc /= arc[-1]
    u = ease(np.linspace(0, 1, frames))
    idx = np.interp(u, arc, np.arange(len(pos)))
    lerp = lambda A: np.column_stack([np.interp(idx, np.arange(len(A)), A[:, j]) for j in range(3)])
    return lerp(pos), lerp(tgt), float(np.sum(seg))


def ground_clearance(pos):
    meta = json.loads((ROOT / "data" / "dem" / "dem_full.json").read_text())
    z = np.load(ROOT / "data" / "dem" / "dem_full.npy")
    c = ((pos[:, 0] - meta["x_min"]) / meta["cell"]).astype(int).clip(0, z.shape[1] - 1)
    r = ((meta["y_max"] - pos[:, 1]) / meta["cell"]).astype(int).clip(0, z.shape[0] - 1)
    return pos[:, 2] - (z[r, c] - 235.0)


def main():
    argv = sys.argv[sys.argv.index("--") + 1:] if "--" in sys.argv else []
    ap = argparse.ArgumentParser()
    ap.add_argument("--seconds", type=float, default=30)
    ap.add_argument("--fps", type=int, default=24)
    ap.add_argument("--res", type=int, default=1920, help="width in pixels (16:9)")
    ap.add_argument("--samples", type=int, default=48)
    ap.add_argument("--preview", type=int, default=0, help="render every Nth frame small, then stop")
    ap.add_argument("--frames", default="", help="optional range a-b (1-based) to render")
    args = ap.parse_args(argv)

    scene = bpy.context.scene
    print("device:", use_gpu(scene), flush=True)
    n = int(round(args.seconds * args.fps))
    pos, tgt, length = path(n)
    clr = ground_clearance(pos)
    speed = length / args.seconds
    print(f"path {length:.0f} m over {args.seconds:g} s ({speed:.0f} m/s mid-flight ~{speed * 1.18:.0f} m/s), "
          f"{n} frames, min ground clearance {clr.min():.0f} m", flush=True)
    assert clr.min() > MIN_CLEARANCE_M, "camera path too close to the ground"

    cam_data = bpy.data.cameras.new("flyover")
    cam_data.lens = LENS_MM
    cam_data.clip_start, cam_data.clip_end = 1.0, 200000.0
    cam = bpy.data.objects.new("CAM_flyover", cam_data)
    scene.collection.objects.link(cam)
    cam.rotation_mode = "QUATERNION"
    prev = None
    for i in range(n):
        p, t = Vector(pos[i]), Vector(tgt[i])
        q = (t - p).to_track_quat("-Z", "Y")
        if prev is not None and prev.dot(q) < 0:  # keep quaternions on one side so keys don't flip
            q.negate()
        prev = q
        cam.location = p; cam.rotation_quaternion = q
        cam.keyframe_insert("location", frame=i + 1)
        cam.keyframe_insert("rotation_quaternion", frame=i + 1)
    scene.camera = cam  # every frame is keyed, so key interpolation never shows
    scene.render.fps = args.fps
    scene.frame_start, scene.frame_end = 1, n

    R = scene.render
    R.image_settings.file_format = "PNG"
    R.image_settings.color_mode = "RGB"
    R.use_overwrite = False
    R.use_placeholder = True
    R.use_persistent_data = True  # keep the BVH and textures between frames
    R.resolution_percentage = 100
    if args.preview:
        R.resolution_x, R.resolution_y = 640, 360
        scene.cycles.samples = 16
        out = ROOT / "data" / "renders" / "flyover_preview"
        out.mkdir(parents=True, exist_ok=True)
        for f in range(1, n + 1, args.preview):
            scene.frame_set(f)
            R.filepath = str(out / f"p_{f:04d}.png")
            t0 = time.time()
            bpy.ops.render.render(write_still=True)
            print(f"preview frame {f}: {time.time() - t0:.1f}s", flush=True)
        return
    R.resolution_x, R.resolution_y = args.res, args.res * 9 // 16
    scene.cycles.samples = args.samples
    if args.frames:
        a, b = (int(v) for v in args.frames.split("-"))
        scene.frame_start, scene.frame_end = a, b
    out = ROOT / "data" / "renders" / "flyover"
    out.mkdir(parents=True, exist_ok=True)
    R.filepath = str(out / "frame_####")
    t0 = time.time()
    bpy.ops.render.render(animation=True)
    print(f"rendered frames {scene.frame_start}-{scene.frame_end} in {time.time() - t0:.0f}s", flush=True)


main()
