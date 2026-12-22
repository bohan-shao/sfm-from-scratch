"""Synthetic scene with known geometry and camera poses, for validation and tests.

The scene is the inner corner of a "room": two textured walls (x = 0, z = 0) and a textured
floor (y = 0). Every plane is rendered with the homography H = K [r1 r2 t] it induces, so no
3-D renderer is needed. Cameras look at the corner from outside the room, hence no plane
occludes another.
"""

from __future__ import annotations

import cv2
import numpy as np

ROOM = 4.0  # side length of the planes


def look_at(C, target, up=(0.0, 1.0, 0.0)):
    """World-to-camera pose (R, t) of a camera at C looking at target; the image y axis points down."""
    C, target, up = (np.asarray(v, dtype=float) for v in (C, target, up))
    z = (target - C) / np.linalg.norm(target - C)
    y = -(up - (up @ z) * z)
    y /= np.linalg.norm(y)
    R = np.stack([np.cross(y, z), y, z])
    return R, -R @ C


def make_texture(rng: np.random.Generator, size: int = 2048) -> np.ndarray:
    """Multi-scale colour noise plus random shapes: rich in distinctive SIFT features."""
    tex = np.zeros((size, size, 3), np.float32)
    for cell, weight in ((256, 1.0), (64, 0.6), (16, 0.35), (4, 0.15)):
        noise = rng.random((size // cell + 1, size // cell + 1, 3)).astype(np.float32)
        tex += weight * cv2.resize(noise, (size, size), interpolation=cv2.INTER_CUBIC)
    tex = cv2.normalize(tex, None, 0, 255, cv2.NORM_MINMAX).astype(np.uint8)
    for _ in range(400):
        color = tuple(int(c) for c in rng.integers(0, 256, 3))
        x, y = (int(v) for v in rng.integers(0, size, 2))
        r = int(rng.integers(6, 60))
        kind = rng.integers(3)
        if kind == 0:
            cv2.circle(tex, (x, y), r, color, -1, cv2.LINE_AA)
        elif kind == 1:
            cv2.rectangle(tex, (x, y), (x + r, y + int(rng.integers(6, 60))), color, -1)
        else:
            cv2.line(tex, (x, y), (x + int(rng.integers(-80, 80)), y + int(rng.integers(-80, 80))), color, 3, cv2.LINE_AA)
    return tex


def room_planes(rng: np.random.Generator, texture_size: int = 2048) -> list[tuple]:
    """The three textured planes (origin, u, v, texture); a plane is origin + s u + r v, s, r in [0, 1]."""
    o = np.zeros(3)
    ex, ey, ez = np.eye(3) * ROOM
    return [(o, a, b, make_texture(rng, texture_size)) for a, b in ((ez, ey), (ex, ey), (ex, ez))]


def room_cameras(n_views: int, distance: float = 9.0) -> list[tuple[np.ndarray, np.ndarray]]:
    """Poses on an arc around the corner, alternating between two heights."""
    target = np.full(3, 1.2)
    poses = []
    for k, theta in enumerate(np.radians(np.linspace(25, 65, n_views))):
        phi = np.radians(22 if k % 2 == 0 else 30)
        C = target + distance * np.array([np.cos(phi) * np.cos(theta), np.sin(phi), np.cos(phi) * np.sin(theta)])
        poses.append(look_at(C, target))
    return poses


def render_planes(K, R, t, planes, size, supersample=2) -> np.ndarray:
    """Render textured planes (BGR) with anti-aliasing by supersampling; no occlusion handling."""
    w, h = size
    S = np.diag([supersample, supersample, 1.0])
    canvas = np.full((h * supersample, w * supersample, 3), 30, np.uint8)
    for origin, a, b, tex in planes:
        n = tex.shape[0]
        H = S @ K @ np.column_stack([R @ a / n, R @ b / n, R @ origin + t])
        warped = cv2.warpPerspective(tex, H, (w * supersample, h * supersample), flags=cv2.INTER_LINEAR)
        mask = cv2.warpPerspective(np.ones(tex.shape[:2], np.uint8), H, (w * supersample, h * supersample))
        canvas[mask > 0] = warped[mask > 0]
    return cv2.resize(canvas, (w, h), interpolation=cv2.INTER_AREA)
