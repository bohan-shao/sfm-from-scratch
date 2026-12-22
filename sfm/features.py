"""Per-image data and SIFT feature extraction."""

from __future__ import annotations

import logging
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np
from tqdm import tqdm

from .config import SfMConfig
from .image_io import build_intrinsics, load_image

log = logging.getLogger(__name__)


@dataclass
class ImageData:
    name: str
    path: str
    width: int
    height: int
    K: np.ndarray  # (3, 3) intrinsics of the resized image
    pts: np.ndarray  # (N, 2) keypoint locations in pixels
    desc: np.ndarray  # (N, 128) float32 descriptors
    colors: np.ndarray  # (N, 3) uint8 RGB colour at each keypoint
    camera_key: str = ""  # images sharing a key share intrinsics during BA
    focal_source: str = ""


def detect_sift(img_bgr: np.ndarray, n_features: int, root_sift: bool = True, contrast_threshold: float = 0.04):
    """SIFT keypoints, (Root)SIFT descriptors and RGB colours."""
    gray = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2GRAY)
    sift = cv2.SIFT_create(nfeatures=n_features, contrastThreshold=contrast_threshold)
    kps, desc = sift.detectAndCompute(gray, None)
    if desc is None:
        return np.zeros((0, 2)), np.zeros((0, 128), np.float32), np.zeros((0, 3), np.uint8)
    pts = np.array([kp.pt for kp in kps], dtype=np.float64)
    if root_sift:  # Arandjelovic & Zisserman 2012: L1-normalise then square-root
        desc = np.sqrt(desc / (desc.sum(axis=1, keepdims=True) + 1e-7)).astype(np.float32)
    h, w = gray.shape
    xi = np.clip(np.round(pts[:, 0]).astype(int), 0, w - 1)
    yi = np.clip(np.round(pts[:, 1]).astype(int), 0, h - 1)
    colors = img_bgr[yi, xi, ::-1].copy()
    return pts, desc, colors


def extract_features(paths: list[Path], cfg: SfMConfig) -> list[ImageData]:
    images = []
    for path in tqdm(paths, desc="Features"):
        img, scale = load_image(path, cfg.max_image_size)
        h, w = img.shape[:2]
        K, camera_key, source = build_intrinsics(path, w, h, scale, cfg)
        pts, desc, colors = detect_sift(img, cfg.sift_n_features, cfg.root_sift, cfg.sift_contrast_threshold)
        images.append(ImageData(path.name, str(path), w, h, K, pts, desc, colors, camera_key, source))
        log.debug("%s: %d keypoints, f=%.1f px (%s)", path.name, len(pts), K[0, 0], source)
    sources = {im.focal_source for im in images}
    log.info("Extracted features for %d images (focal length from: %s)", len(images), ", ".join(sorted(sources)))
    return images
