"""Image loading and camera intrinsics from EXIF."""

from __future__ import annotations

import logging
from pathlib import Path

import cv2
import numpy as np
from PIL import Image

from .config import SfMConfig

log = logging.getLogger(__name__)

IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff"}
_EXIF_IFD = 0x8769
_TAG_MAKE, _TAG_MODEL, _TAG_FOCAL_35MM = 0x010F, 0x0110, 0xA405
_DIAGONAL_35MM = 43.27  # mm, diagonal of a 36 x 24 mm full-frame sensor


def list_images(folder: str | Path) -> list[Path]:
    folder = Path(folder)
    paths = sorted(p for p in folder.iterdir() if p.suffix.lower() in IMAGE_EXTS)
    if any(p.suffix.lower() in {".heic", ".heif"} for p in folder.iterdir()):
        log.warning("HEIC images are not supported by OpenCV; convert them to JPEG first.")
    if not paths:
        raise FileNotFoundError(f"No images found in {folder}")
    return paths


def load_image(path: str | Path, max_size: int) -> tuple[np.ndarray, float]:
    """Load a BGR image (EXIF orientation applied) and downscale it. Returns (image, scale)."""
    img = cv2.imread(str(path), cv2.IMREAD_COLOR)
    if img is None:
        raise OSError(f"Cannot read image {path}")
    h, w = img.shape[:2]
    scale = min(1.0, max_size / max(h, w))
    if scale < 1.0:
        img = cv2.resize(img, (round(w * scale), round(h * scale)), interpolation=cv2.INTER_AREA)
    return img, scale


def read_exif(path: str | Path) -> dict:
    """Camera make/model and 35mm-equivalent focal length, when present."""
    try:
        with Image.open(path) as im:
            exif = im.getexif()
            sub = exif.get_ifd(_EXIF_IFD)
        return {
            "make": str(exif.get(_TAG_MAKE, "")).strip("\x00 "),
            "model": str(exif.get(_TAG_MODEL, "")).strip("\x00 "),
            "focal_35mm": float(sub[_TAG_FOCAL_35MM]) if sub.get(_TAG_FOCAL_35MM) else None,
        }
    except Exception:  # unreadable or missing EXIF
        return {"make": "", "model": "", "focal_35mm": None}


def build_intrinsics(path, width: int, height: int, scale: float, cfg: SfMConfig):
    """Pinhole K for the (resized) image. Returns (K, camera_key, focal_source).

    Priority: cfg.focal_px > cfg.focal_35mm > EXIF 35mm focal > default factor.
    The 35mm-equivalent focal is defined on the diagonal, so it is independent of
    the aspect ratio and of the EXIF orientation.
    """
    exif = read_exif(path)
    diag = np.hypot(width, height)
    if cfg.focal_px:
        f, source = cfg.focal_px * scale, "config focal_px"
    elif cfg.focal_35mm:
        f, source = cfg.focal_35mm / _DIAGONAL_35MM * diag, "config focal_35mm"
    elif exif["focal_35mm"]:
        f, source = exif["focal_35mm"] / _DIAGONAL_35MM * diag, "EXIF"
    else:
        f, source = cfg.default_focal_factor * max(width, height), "default"
    K = np.array([[f, 0.0, (width - 1) / 2], [0.0, f, (height - 1) / 2], [0.0, 0.0, 1.0]])
    camera_key = f"{exif['make']} {exif['model']} {width}x{height} f={f:.1f}".strip()
    return K, camera_key, source
