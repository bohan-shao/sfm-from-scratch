"""Descriptor matching and two-view geometric verification."""

from __future__ import annotations

import logging
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass

import cv2
import numpy as np
from tqdm import tqdm

from .config import SfMConfig
from .features import ImageData
from .ransac import estimate_fundamental, estimate_homography

log = logging.getLogger(__name__)

_FLANN_INDEX_KDTREE = 1


@dataclass
class TwoViewGeometry:
    matches: np.ndarray  # (M, 2) inlier keypoint indices (image i, image j)
    F: np.ndarray  # fundamental matrix, x_j^T F x_i = 0
    num_h_inliers: int  # inliers of a homography fitted to the F-inliers

    @property
    def num_inliers(self) -> int:
        return len(self.matches)

    @property
    def h_ratio(self) -> float:
        """Close to 1 for planar scenes / pure rotation (degenerate for initialisation)."""
        return self.num_h_inliers / max(self.num_inliers, 1)


def match_descriptors(d1: np.ndarray, d2: np.ndarray, ratio: float = 0.8, cross_check: bool = True) -> np.ndarray:
    """Approximate nearest-neighbour matching with Lowe's ratio test and a mutual check."""
    if len(d1) < 2 or len(d2) < 2:
        return np.zeros((0, 2), dtype=np.int64)
    matcher = cv2.FlannBasedMatcher({"algorithm": _FLANN_INDEX_KDTREE, "trees": 5}, {"checks": 64})
    knn = [m for m in matcher.knnMatch(d1, d2, k=2) if len(m) == 2]
    if not knn:
        return np.zeros((0, 2), dtype=np.int64)
    arr = np.array([(a.queryIdx, a.trainIdx, a.distance, b.distance) for a, b in knn])
    matches = arr[arr[:, 2] < ratio * arr[:, 3], :2].astype(np.int64)
    if cross_check and len(matches):
        best21 = np.full(len(d2), -1, dtype=np.int64)
        for m in matcher.knnMatch(d2, d1, k=1):
            if m:
                best21[m[0].queryIdx] = m[0].trainIdx
        matches = matches[best21[matches[:, 1]] == matches[:, 0]]
    return matches


def select_pairs(n: int, mode: str, overlap: int = 10) -> list[tuple[int, int]]:
    if mode == "exhaustive":
        return [(i, j) for i in range(n) for j in range(i + 1, n)]
    if mode == "sequential":
        return [(i, j) for i in range(n) for j in range(i + 1, min(n, i + 1 + overlap))]
    raise ValueError(f"Unknown matching mode: {mode}")


def verify_matches(x1, x2, matches, cfg: SfMConfig, rng=None) -> TwoViewGeometry | None:
    """Keep matches consistent with a fundamental matrix (RANSAC)."""
    if len(matches) < cfg.min_pair_inliers:
        return None
    p1, p2 = x1[matches[:, 0]], x2[matches[:, 1]]
    F, mask = estimate_fundamental(
        p1, p2, cfg.f_ransac_threshold, cfg.ransac_confidence, cfg.ransac_max_iters, rng
    )
    if F is None or mask.sum() < cfg.min_pair_inliers:
        return None
    _, h_mask = estimate_homography(
        p1[mask], p2[mask], cfg.h_ransac_threshold, cfg.ransac_confidence, cfg.ransac_max_iters, rng
    )
    return TwoViewGeometry(matches[mask], F, int(h_mask.sum()))


def verify_pairs(images: list[ImageData], raw_matches: dict, cfg: SfMConfig) -> dict:
    """Geometric verification of precomputed putative matches {(i, j): (M, 2)}."""
    out = {}
    for (i, j), m in raw_matches.items():
        geom = verify_matches(images[i].pts, images[j].pts, m, cfg, np.random.default_rng([cfg.seed, i, j]))
        if geom is not None:
            out[(i, j)] = geom
    return out


def match_and_verify(images: list[ImageData], cfg: SfMConfig) -> dict:
    """Match all selected image pairs and keep the geometrically verified ones."""
    pairs = select_pairs(len(images), cfg.matching_mode, cfg.sequential_overlap)

    def process(pair):
        i, j = pair
        m = match_descriptors(images[i].desc, images[j].desc, cfg.ratio_test, cfg.cross_check)
        rng = np.random.default_rng([cfg.seed, i, j])
        return pair, verify_matches(images[i].pts, images[j].pts, m, cfg, rng)

    geometries = {}
    with ThreadPoolExecutor(max(1, cfg.num_workers)) as pool:
        for pair, geom in tqdm(pool.map(process, pairs), total=len(pairs), desc="Matching"):
            if geom is not None:
                geometries[pair] = geom
    log.info("%d / %d image pairs passed geometric verification", len(geometries), len(pairs))
    return geometries
