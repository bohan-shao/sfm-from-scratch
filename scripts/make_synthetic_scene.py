"""Render a synthetic textured scene with known camera poses (end-to-end validation).

The scene (see sfm/synthetic.py) is the inner corner of a textured "room". The JPEGs
carry an EXIF 35mm-equivalent focal length, exactly like phone photos. Ground truth:
gt_cameras.json (poses) and gt_planes.json (geometry, for dense accuracy).

Example:
    uv run python scripts/make_synthetic_scene.py --out data/synthetic --views 15
"""

import argparse
import json
from pathlib import Path

import numpy as np
from PIL import Image

from sfm.synthetic import ROOM, render_planes, room_cameras, room_planes

FOCAL_35MM = 28


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--out", default="data/synthetic")
    parser.add_argument("--views", type=int, default=15)
    parser.add_argument("--width", type=int, default=1280)
    parser.add_argument("--height", type=int, default=960)
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()

    rng = np.random.default_rng(args.seed)
    w, h = args.width, args.height
    f = FOCAL_35MM / 43.27 * np.hypot(w, h)
    K = np.array([[f, 0, (w - 1) / 2], [0, f, (h - 1) / 2], [0, 0, 1.0]])
    planes = room_planes(rng)

    out = Path(args.out)
    (out / "images").mkdir(parents=True, exist_ok=True)
    gt = []
    for k, (R, t) in enumerate(room_cameras(args.views)):
        img = render_planes(K, R, t, planes, (w, h))
        name = f"view_{k:03d}.jpg"
        exif = Image.Exif()
        exif[0x010F], exif[0x0110] = "Synthetic", "Renderer"
        exif.get_ifd(0x8769)[0xA405] = FOCAL_35MM
        Image.fromarray(img[:, :, ::-1]).save(out / "images" / name, quality=95, exif=exif)
        gt.append({"image": name, "width": w, "height": h, "K": K.tolist(), "R": R.tolist(), "t": t.tolist(),
                   "center": (-R.T @ t).tolist()})  # fmt: skip
    with open(out / "gt_planes.json", "w") as fh:
        json.dump([{"origin": o.tolist(), "u": a.tolist(), "v": b.tolist()} for o, a, b, _ in planes], fh, indent=1)
    with open(out / "gt_cameras.json", "w") as fh:
        json.dump(gt, fh, indent=1)
    print(f"Rendered {args.views} views to {out / 'images'} (f = {f:.1f} px, ground truth in gt_cameras.json, "
          f"gt_planes.json; room size {ROOM})")


if __name__ == "__main__":
    main()
