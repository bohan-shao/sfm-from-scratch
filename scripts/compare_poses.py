"""Align solver tracks to the viewer and export only anonymous, numbered poses."""
import argparse
import csv
import json
from pathlib import Path

import numpy as np

from sfm.evaluation import umeyama


def read(file):
    return sorted(json.loads(file.read_text()), key=lambda v: v["image"])


def center(v):
    return -np.array(v["R"]).T @ np.array(v["t"]).reshape(3)


def aligned(source, target, ids):
    pairs = [v for v in source if v.get("registered", True) and v["image"] in target]
    if len(pairs) < 3:
        raise ValueError("Need three common views for alignment")
    scale, rot, t = umeyama(np.stack([center(v) for v in pairs]),
                            np.array([target[v["image"]] for v in pairs]))
    return [{"i": ids[v["image"]], "c": (scale * rot @ center(v) + t).round(6).tolist()}
            for v in source if v.get("registered", True)]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("scene", type=Path, help="viewer scene JSON")
    parser.add_argument("reference", type=Path, help="cameras.json used to export this scene")
    parser.add_argument("sources", nargs="+", help="method=path/to/cameras.json")
    args = parser.parse_args()
    data = json.loads(args.scene.read_text())
    images = read(args.reference)
    ids = {v["image"]: i for i, v in enumerate(images)}
    registered = [v for v in images if v["registered"]]
    reference = {v["image"]: p["c"] for v, p in zip(registered, data["poses"], strict=True)}
    tracks = {"p3p": [{"i": ids[name], "c": c} for name, c in reference.items()]}
    for entry in args.sources:
        label, path = entry.split("=", 1)
        tracks[label] = aligned(read(Path(path)), reference, ids)
    data["tracks"] = tracks
    data["cuts"] = [i for i in range(1, len(images))
                    if images[i]["image"].split("_")[0] != images[i-1]["image"].split("_")[0]]
    args.scene.write_text(json.dumps(data, separators=(",", ":")) + "\n")
    with args.scene.with_suffix(".csv").open("w", newline="") as out:
        writer = csv.writer(out, lineterminator="\n")
        writer.writerow(["method", "frame_1based", "x", "y", "z"])
        for method, track in tracks.items():
            writer.writerows([method, p["i"]+1, *p["c"]] for p in track)
            print(method, len(track))


if __name__ == "__main__":
    main()
