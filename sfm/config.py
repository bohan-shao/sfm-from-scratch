"""Configuration of the SfM pipeline (defaults can be overridden from YAML / CLI)."""

from __future__ import annotations

from dataclasses import asdict, dataclass, fields
from pathlib import Path

import yaml


@dataclass
class SfMConfig:
    # --- image loading / intrinsics ---
    max_image_size: int = 1600  # resize so that the longest image side <= this (pixels)
    focal_px: float | None = None  # force focal length in *original* image pixels
    focal_35mm: float | None = None  # force 35mm-equivalent focal length (e.g. for video frames)
    default_focal_factor: float = 1.2  # fallback without EXIF: f = factor * max(width, height)

    # --- features ---
    sift_n_features: int = 8000
    sift_contrast_threshold: float = 0.04  # OpenCV default; lower (e.g. 0.01) finds more features on weak texture
    root_sift: bool = True

    # --- matching ---
    matching_mode: str = "exhaustive"  # "exhaustive" | "sequential" (video frames)
    sequential_overlap: int = 10
    ratio_test: float = 0.8
    cross_check: bool = True
    num_workers: int = 4

    # --- two-view geometric verification ---
    f_ransac_threshold: float = 1.5  # Sampson distance, pixels
    h_ransac_threshold: float = 4.0  # homography transfer error, pixels
    ransac_confidence: float = 0.999
    ransac_max_iters: int = 2000
    min_pair_inliers: int = 30

    # --- initial pair ---
    init_min_inliers: int = 100
    init_max_h_ratio: float = 0.8  # reject near-planar / pure-rotation pairs
    init_min_points: int = 50
    init_min_median_angle: float = 3.0  # degrees
    init_max_pairs_to_try: int = 30

    # --- registration / triangulation ---
    # "p3p" (own minimal solver) | "dlt" (own 6-point DLT, degenerate for coplanar points) | "opencv" (EPnP
    # baseline, only for ablation)
    pnp_solver: str = "p3p"
    pnp_ransac_threshold: float = 4.0  # pixels
    pnp_min_inliers: int = 25
    max_reproj_error: float = 4.0  # pixels
    min_tri_angle: float = 1.5  # degrees

    # --- bundle adjustment ---
    # global BA whenever the number of registered images has grown by this factor since the last one:
    # dense while the model is small, sparse later (O(N) total cost); 1 = after every image, 0 = only at the end
    ba_growth: float = 1.3
    ba_max_nfev: int = 30
    ba_final_max_nfev: int = 100
    ba_loss: str = "soft_l1"  # robust loss (scipy names); huber/cauchy converge much slower with TRF
    ba_loss_scale: float = 2.0  # pixels
    ba_refine_focal: bool = False  # refine one focal length per physical camera
    ba_refine_focal_min_images: int = 5  # ... once at least this many images are registered

    # --- dense reconstruction (multi-view stereo, sfm/dense.py) ---
    dense_max_image_size: int = 1600  # resolution of the depth maps (longest side, pixels)
    dense_neighbors: int = 2  # stereo partners per view
    dense_min_angle: float = 3.0  # range of triangulation angles for stereo partners (degrees)
    dense_max_angle: float = 20.0
    dense_block_size: int = 5  # SGBM matching window (odd)
    dense_uniqueness: int = 10  # SGBM uniqueness ratio (percent)
    dense_min_texture: float = 3.0  # min local intensity std (grey levels) for a pixel to get a depth
    dense_max_disparities: int = 512
    dense_check_views: int = 6  # neighbouring views used for the geometric consistency check
    dense_min_consistent: int = 2  # keep a depth if at least this many neighbouring depth maps agree
    dense_depth_tolerance: float = 0.01  # relative depth difference counted as agreement
    dense_roi_scale: float = 1.0  # keep points within this factor x camera-ring radius of the object (0 = off)
    dense_stride: int = 2  # pixel stride when turning depth maps into points
    dense_voxel_px: float = 1.5  # de-duplication voxel, in pixels at the median depth (0 = off)

    seed: int = 0

    @classmethod
    def from_yaml(cls, path: str | Path | None) -> SfMConfig:
        cfg = cls()
        if path is not None:
            with open(path) as f:
                cfg.update(yaml.safe_load(f) or {})
        return cfg

    def update(self, overrides: dict) -> None:
        known = {f.name for f in fields(self)}
        for key, value in overrides.items():
            if key not in known:
                raise KeyError(f"Unknown config key: {key}")
            setattr(self, key, value)

    def to_dict(self) -> dict:
        return asdict(self)


def parse_overrides(items: list[str]) -> dict:
    """Parse command-line overrides "key=value" (values as YAML, e.g. true, 3, 0.5, null)."""
    overrides = {}
    for item in items:
        key, sep, value = item.partition("=")
        if not sep:
            raise ValueError(f"Override must look like key=value, got '{item}'")
        overrides[key] = yaml.safe_load(value)
    return overrides
