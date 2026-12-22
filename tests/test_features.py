import cv2
import numpy as np

from sfm.features import detect_sift


def test_lower_contrast_threshold_finds_more_features_on_weak_texture():
    rng = np.random.default_rng(0)
    # blurred noise with a standard deviation of ~4 grey levels: hardly any features at the OpenCV default
    gray = cv2.GaussianBlur(128 + rng.normal(0, 30, (480, 640)), (0, 0), 2).clip(0, 255).astype(np.uint8)
    img = cv2.cvtColor(gray, cv2.COLOR_GRAY2BGR)
    pts_default, _, _ = detect_sift(img, 8000)
    pts_low, desc, colors = detect_sift(img, 8000, contrast_threshold=0.01)
    assert len(desc) == len(colors) == len(pts_low)
    assert len(pts_default) < 100 < 1000 < len(pts_low)
