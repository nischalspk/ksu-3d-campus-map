"""Render test frames from the named cameras, and print simple exposure numbers.

  blender --background data/blend/ksu_full.blend --python-exit-code 1 \
          --python scripts/blender/render_test.py -- --cams hero campus topdown --res 960 --samples 24 --tag stage7

Writes data/renders/<tag>_<cam>.png. Uses the GPU when Cycles finds one, otherwise the CPU.
"""
import argparse
import sys
import time
from pathlib import Path

import bpy
import numpy as np

ROOT = Path(__file__).resolve().parents[2]


def use_gpu(scene):
    if scene.render.engine != "CYCLES":
        return "n/a"
    try:
        prefs = bpy.context.preferences.addons["cycles"].preferences
    except KeyError:
        return "cpu"
    for kind in ("OPTIX", "CUDA", "HIP", "ONEAPI", "METAL"):
        try:
            prefs.compute_device_type = kind
            prefs.get_devices()
            devs = [d for d in prefs.devices if d.type == kind]
            if devs:
                for d in prefs.devices:
                    d.use = d.type == kind
                scene.cycles.device = "GPU"
                return f"{kind}: {', '.join(d.name for d in devs)}"
        except TypeError:
            continue
    scene.cycles.device = "CPU"
    return "cpu"


def main():
    argv = sys.argv[sys.argv.index("--") + 1:] if "--" in sys.argv else []
    ap = argparse.ArgumentParser()
    ap.add_argument("--cams", nargs="+", default=["hero"])
    ap.add_argument("--res", type=int, default=960, help="width in pixels (16:9)")
    ap.add_argument("--samples", type=int, default=24)
    ap.add_argument("--tag", default="test")
    args = ap.parse_args(argv)

    scene = bpy.context.scene
    print("device:", use_gpu(scene), flush=True)
    scene.render.resolution_x = args.res
    scene.render.resolution_y = args.res * 9 // 16
    scene.render.resolution_percentage = 100
    if scene.render.engine == "CYCLES":
        scene.cycles.samples = args.samples
    out_dir = ROOT / "data" / "renders"
    out_dir.mkdir(parents=True, exist_ok=True)

    for cam in args.cams:
        obj = bpy.data.objects.get(f"CAM_{cam}")
        if obj is None:
            raise SystemExit(f"no camera CAM_{cam}")
        scene.camera = obj
        out = out_dir / f"{args.tag}_{cam}.png"
        scene.render.filepath = str(out)
        t = time.time()
        bpy.ops.render.render(write_still=True)
        img = bpy.data.images.load(str(out), check_existing=False)
        px = np.array(img.pixels[:], np.float32).reshape(-1, 4)[:, :3]
        lum = px @ np.array([0.2126, 0.7152, 0.0722], np.float32)
        print(f"{cam}: {time.time() - t:.1f}s -> {out.name}  mean luminance {lum.mean():.3f}, "
              f"clipped {100 * (lum > 0.98).mean():.1f}%, crushed {100 * (lum < 0.02).mean():.1f}%", flush=True)
        bpy.data.images.remove(img)


if __name__ == "__main__":  # flyover.py imports use_gpu from here
    main()
