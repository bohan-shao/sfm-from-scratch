"""Validate the checked-in browser exports without access to campus images."""
import csv
import json
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
SCENES = ROOT / "docs" / "scenes"


@pytest.mark.parametrize("name", ["room", "hydrant", "tables"])
def test_preview(name):
    meta = json.loads((SCENES / f"{name}.json").read_text())
    for layer in ["sparse", "dense"]:
        size = meta[layer]["shown"]
        assert 0 < size <= min(meta[layer]["total"], 320000)
        assert (SCENES / f"{name}.{layer}.bin").stat().st_size == 9 * size
    for pose in meta["poses"]:
        assert set(pose) == {"r", "c", "group", "fov"}
        assert np.isclose(np.linalg.det(pose["r"]), 1)
    if "tracks" in meta:
        for points in meta["tracks"].values():
            ids = [p["i"] for p in points]
            assert sorted(set(ids)) == ids and 0 <= ids[0] <= ids[-1] < meta["images"]
        assert len(meta["poses"]) == len(meta["tracks"]["p3p"])


def test_video_and_ground_truth():
    table = json.loads((SCENES / "tables.json").read_text())
    with (ROOT / "results" / "registration.csv").open() as f:
        for row in csv.DictReader(f):
            if row["scene"] == "video":
                solver = row["solver"].replace("opencv", "epnp")
                assert len(table["tracks"][solver]) == int(row["registered"])
    room = json.loads((SCENES / "room.json").read_text())
    est, gt = (np.array([p["c"] for p in room["tracks"][k]]) for k in ["p3p", "gt"])
    assert np.linalg.norm(est-gt, axis=1).mean() < 0.001
