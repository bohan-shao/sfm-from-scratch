"""Compare reconstructed cameras with ground-truth poses (after similarity alignment).

Example:
    uv run python scripts/evaluate_gt.py --cameras outputs/synthetic/cameras.json --gt data/synthetic/gt_cameras.json \
        --dense outputs/synthetic/dense.ply --planes data/synthetic/gt_planes.json
"""

import argparse
import json
from pathlib import Path

import numpy as np

from sfm.evaluation import align_to_gt, evaluate_dense, evaluate_poses
from sfm.export import read_ply


def load_poses(path: str) -> dict:
    with open(path) as f:
        entries = json.load(f)
    return {e["image"]: (np.array(e["R"]), np.array(e["t"])) for e in entries if e.get("registered", True)}


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--cameras", required=True, help="cameras.json written by run_sfm.py")
    parser.add_argument("--gt", required=True, help="ground-truth cameras (same format)")
    parser.add_argument("--dense", help="dense.ply to evaluate against the ground-truth planes")
    parser.add_argument("--planes", help="gt_planes.json written by make_synthetic_scene.py")
    parser.add_argument("--out", help="optional JSON file for the metrics")
    args = parser.parse_args()
    if args.dense and not args.planes:
        parser.error("--dense requires --planes")

    est, gt = load_poses(args.cameras), load_poses(args.gt)
    result = evaluate_poses(est, gt)
    print(f"Images evaluated:          {result['num_common']}")
    print(f"Position error mean/median: {result['position_error_mean']:.4f} / {result['position_error_median']:.4f} (GT units)")
    print(f"Rotation error mean/median: {result['rotation_error_mean_deg']:.3f} / {result['rotation_error_median_deg']:.3f} deg")
    if args.dense:
        _, _, _, (s, R, t) = align_to_gt(est, gt)  # reconstruction frame -> ground-truth frame
        xyz, _ = read_ply(args.dense)
        planes = json.loads(Path(args.planes).read_text())
        patches = [(p["origin"], p["u"], p["v"]) for p in planes]
        size = max(max(np.linalg.norm(p["u"]), np.linalg.norm(p["v"])) for p in planes)
        ev = evaluate_dense(s * xyz @ R.T + t, patches, size)
        result["dense"] = ev
        print(f"Dense points:               {ev['num_points']}")
        print(f"Dense accuracy median/mean/p90: {ev['accuracy_median']:.4f} / {ev['accuracy_mean']:.4f} / "
              f"{ev['accuracy_p90']:.4f} (GT units, scene size {size:g})")
        print(f"Within 1% of scene size:    {100 * ev['inliers_1pct']:.1f}% of points; completeness "
              f"{100 * ev['completeness_1pct']:.1f}% of the surfaces")
    if args.out:
        with open(args.out, "w") as f:
            json.dump(result, f, indent=1)


if __name__ == "__main__":
    main()
