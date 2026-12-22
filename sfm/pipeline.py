"""End-to-end pipeline: images -> features -> matches -> incremental SfM -> exports (-> dense MVS)."""

from __future__ import annotations

import json
import logging
import pickle
import time
from pathlib import Path

from .config import SfMConfig
from .dense import densify, views_from_reconstruction
from .export import export_colmap, export_model, write_ply
from .features import extract_features
from .image_io import list_images
from .matching import match_and_verify
from .reconstruction import IncrementalSfM, Reconstruction
from .visualize import plot_dense_comparison, plot_reconstruction

log = logging.getLogger(__name__)

_FEATURE_KEYS = (
    "max_image_size", "focal_px", "focal_35mm", "default_focal_factor", "sift_n_features", "sift_contrast_threshold",
    "root_sift",
)  # fmt: skip
_MATCH_KEYS = _FEATURE_KEYS + (
    "matching_mode", "sequential_overlap", "ratio_test", "cross_check", "f_ransac_threshold",
    "h_ransac_threshold", "ransac_confidence", "ransac_max_iters", "min_pair_inliers", "seed",
)  # fmt: skip


def _cached(path: Path, key: dict, compute, use_cache: bool):
    """Reuse a pickled result when it was produced with the same images and settings."""
    if use_cache and path.exists():
        with open(path, "rb") as f:
            data = pickle.load(f)
        if data.get("key") == key:
            log.info("Loaded cached %s", path.name)
            return data["value"]
    value = compute()
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "wb") as f:
        pickle.dump({"key": key, "value": value}, f)
    return value


def run_dense(views, sparse, out_dir: str | Path, cfg: SfMConfig) -> dict:
    """Dense reconstruction from registered views and the sparse (xyz, rgb) cloud; writes
    dense.ply and dense_comparison.png (photo | sparse | dense) to out_dir and returns statistics."""
    out_dir = Path(out_dir)
    xyz, rgb, stats = densify(views, sparse[0], cfg)
    write_ply(out_dir / "dense.ply", xyz, rgb)
    if len(xyz):
        plot_dense_comparison(views, sparse, (xyz, rgb), out_dir / "dense_comparison.png")
    return stats


def run_pipeline(
    image_dir: str | Path,
    out_dir: str | Path,
    cfg: SfMConfig,
    use_cache: bool = True,
    colmap: bool = False,
    dense: bool = False,
) -> Reconstruction:
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    paths = list_images(image_dir)
    log.info("Found %d images in %s", len(paths), image_dir)
    names = [p.name for p in paths]
    timings = {}

    start = time.perf_counter()
    images = _cached(
        out_dir / "cache" / "features.pkl",
        {"images": names, **{k: getattr(cfg, k) for k in _FEATURE_KEYS}},
        lambda: extract_features(paths, cfg),
        use_cache,
    )
    timings["features_s"] = time.perf_counter() - start

    start = time.perf_counter()
    geometries = _cached(
        out_dir / "cache" / "matches.pkl",
        {"images": names, **{k: getattr(cfg, k) for k in _MATCH_KEYS}},
        lambda: match_and_verify(images, cfg),
        use_cache,
    )
    timings["matching_s"] = time.perf_counter() - start

    start = time.perf_counter()
    sfm = IncrementalSfM(images, geometries, cfg)
    rec = sfm.run()
    timings["reconstruction_s"] = time.perf_counter() - start

    export_model(rec, out_dir)
    plot_reconstruction(rec, out_dir / "reconstruction.png")
    if colmap:
        export_colmap(rec, out_dir / "colmap", cfg.max_image_size)
    dense_stats = None
    if dense:
        start = time.perf_counter()
        dense_stats = run_dense(views_from_reconstruction(rec), rec.point_cloud(), out_dir, cfg)
        timings["dense_s"] = time.perf_counter() - start

    summary = rec.summary()
    summary["num_verified_pairs"] = len(geometries)
    summary["timings"] = timings
    stats = {
        "summary": summary,
        "config": cfg.to_dict(),
        "registration_history": sfm.history,
        "bundle_adjustment": sfm.ba_log,
        "per_image": rec.per_image_stats(),
    }
    if dense_stats is not None:
        stats["dense"] = dense_stats
    with open(out_dir / "stats.json", "w") as f:
        json.dump(stats, f, indent=1)
    log.info(
        "Done: %d/%d images registered, %d points, mean reprojection error %.3f px. Results in %s",
        summary["num_registered"],
        summary["num_images"],
        summary["num_points"],
        summary["mean_reprojection_error"],
        out_dir,
    )
    return rec
