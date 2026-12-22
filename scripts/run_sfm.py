"""Run incremental SfM on a folder of images.

Example:
    uv run python scripts/run_sfm.py --images data/scene1/images --out outputs/scene1 \
        --config configs/default.yaml --set matching_mode=sequential ba_refine_focal=true
"""

import argparse
import logging
from pathlib import Path

from sfm import SfMConfig, run_pipeline
from sfm.config import parse_overrides


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--images", required=True, help="folder with the input images")
    parser.add_argument("--out", help="output folder (default: outputs/<scene name>)")
    parser.add_argument("--config", help="YAML file with parameters (see configs/default.yaml)")
    parser.add_argument("--set", nargs="*", default=[], metavar="KEY=VALUE", help="override parameters")
    parser.add_argument("--no-cache", action="store_true", help="recompute features and matches")
    parser.add_argument("--colmap", action="store_true", help="also export the model in COLMAP text format")
    parser.add_argument("--dense", action="store_true", help="also run dense reconstruction (dense.ply)")
    parser.add_argument("-v", "--verbose", action="store_true")
    args = parser.parse_args()

    logging.basicConfig(
        level=logging.DEBUG if args.verbose else logging.INFO,
        format="%(asctime)s %(levelname)-7s %(name)s: %(message)s",
        datefmt="%H:%M:%S",
    )
    cfg = SfMConfig.from_yaml(args.config)
    cfg.update(parse_overrides(args.set))

    images = Path(args.images)
    scene = images.parent.name if images.name == "images" else images.name
    out = Path(args.out) if args.out else Path("outputs") / scene
    run_pipeline(images, out, cfg, use_cache=not args.no_cache, colmap=args.colmap, dense=args.dense)


if __name__ == "__main__":
    main()
