"""Dense reconstruction (multi-view stereo) of an existing SfM result.

Reads cameras.json and points.ply from the model folder and writes dense.ply,
dense_comparison.png (photo | sparse | dense) and dense_stats.json next to them.

Example:
    uv run python scripts/densify.py --model outputs/scene1
    uv run python scripts/densify.py --model outputs/scene1 --images data/scene1/images --set dense_neighbors=3
"""

import argparse
import json
import logging
from pathlib import Path

from sfm.config import SfMConfig, parse_overrides
from sfm.dense import views_from_cameras_json
from sfm.export import read_ply
from sfm.pipeline import run_dense


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--model", required=True, help="output folder of run_sfm.py (cameras.json, points.ply)")
    parser.add_argument("--images", help="image folder (default: the paths stored in cameras.json)")
    parser.add_argument("--config", help="YAML file with parameters (see configs/default.yaml)")
    parser.add_argument("--set", nargs="*", default=[], metavar="KEY=VALUE", help="override parameters")
    parser.add_argument("-v", "--verbose", action="store_true")
    args = parser.parse_args()

    logging.basicConfig(
        level=logging.DEBUG if args.verbose else logging.INFO,
        format="%(asctime)s %(levelname)-7s %(name)s: %(message)s",
        datefmt="%H:%M:%S",
    )
    cfg = SfMConfig.from_yaml(args.config)
    cfg.update(parse_overrides(args.set))
    model = Path(args.model)
    views = views_from_cameras_json(model / "cameras.json", args.images)
    stats = run_dense(views, read_ply(model / "points.ply"), model, cfg)
    with open(model / "dense_stats.json", "w") as f:
        json.dump({"dense": stats, "config": cfg.to_dict()}, f, indent=1)
    print(f"{stats['num_points']} dense points written to {model / 'dense.ply'}")


if __name__ == "__main__":
    main()
