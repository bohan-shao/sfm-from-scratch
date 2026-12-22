"""Incremental Structure-from-Motion (a simplified version of Schonberger & Frahm, CVPR 2016).

1. Pick an initial image pair with many inliers and a wide baseline.
2. Recover its relative pose from the essential matrix and triangulate.
3. Repeatedly register the image observing the most existing 3-D points (PnP).
4. Triangulate new points against the already registered neighbours.
5. Refine everything with bundle adjustment and remove outliers.
"""

from __future__ import annotations

import logging
import time
from dataclasses import dataclass, field

import numpy as np

from .bundle_adjustment import bundle_adjust, refine_pose
from .config import SfMConfig
from .features import ImageData
from .geometry import (
    camera_center,
    essential_from_fundamental,
    pixel_to_normalized,
    pose_from_essential,
    reprojection_error,
    triangulate_dlt,
    triangulation_angle,
)
from .matching import TwoViewGeometry
from .ransac import estimate_pose_pnp

log = logging.getLogger(__name__)


@dataclass
class Point3D:
    xyz: np.ndarray
    color: np.ndarray
    track: dict[int, int] = field(default_factory=dict)  # image index -> keypoint index


class Reconstruction:
    """Sparse model: camera poses (world -> camera) and 3-D points with their tracks."""

    def __init__(self, images: list[ImageData]):
        self.images = images
        self.K = [img.K.copy() for img in images]
        self.poses: dict[int, tuple[np.ndarray, np.ndarray]] = {}
        self.points: dict[int, Point3D] = {}
        self.kp2pt = [np.full(len(img.pts), -1, dtype=np.int64) for img in images]
        self.registration_order: list[int] = []
        self._next_pid = 0

    # --- editing -----------------------------------------------------------

    def register(self, img: int, R: np.ndarray, t: np.ndarray) -> None:
        self.poses[img] = (R, t)
        self.registration_order.append(img)

    def add_point(self, xyz: np.ndarray, track: dict[int, int]) -> int:
        pid = self._next_pid
        self._next_pid += 1
        color = np.mean([self.images[i].colors[k] for i, k in track.items()], axis=0)
        self.points[pid] = Point3D(np.asarray(xyz, dtype=float), color.astype(np.uint8), dict(track))
        for i, k in track.items():
            self.kp2pt[i][k] = pid
        return pid

    def add_observation(self, pid: int, img: int, kp: int) -> None:
        self.points[pid].track[img] = kp
        self.kp2pt[img][kp] = pid

    def remove_point(self, pid: int) -> None:
        for i, k in self.points.pop(pid).track.items():
            self.kp2pt[i][k] = -1

    def remove_observation(self, pid: int, img: int) -> None:
        point = self.points[pid]
        self.kp2pt[img][point.track.pop(img)] = -1
        if len(point.track) < 2:
            self.remove_point(pid)

    # --- queries -----------------------------------------------------------

    def center(self, img: int) -> np.ndarray:
        return camera_center(*self.poses[img])

    def point_cloud(self) -> tuple[np.ndarray, np.ndarray]:
        if not self.points:
            return np.zeros((0, 3)), np.zeros((0, 3), np.uint8)
        xyz = np.stack([p.xyz for p in self.points.values()])
        rgb = np.stack([p.color for p in self.points.values()])
        return xyz, rgb

    def observations(self):
        """All observations flattened into arrays (point id, image index, keypoint index)."""
        n = sum(len(p.track) for p in self.points.values())
        pids, imgs, kps = (np.empty(n, dtype=np.int64) for _ in range(3))
        k = 0
        for pid, point in self.points.items():
            for img, kp in point.track.items():
                pids[k], imgs[k], kps[k] = pid, img, kp
                k += 1
        return pids, imgs, kps

    def observation_errors(self, pids, imgs, kps) -> np.ndarray:
        xyz = np.stack([self.points[p].xyz for p in pids]) if len(pids) else np.zeros((0, 3))
        err = np.full(len(pids), np.inf)
        for img in np.unique(imgs):
            sel = imgs == img
            R, t = self.poses[img]
            err[sel] = reprojection_error(self.K[img], R, t, xyz[sel], self.images[img].pts[kps[sel]])
        return err

    def filter(self, max_error: float, min_angle: float) -> tuple[int, int]:
        """Drop observations with large reprojection error, then points with a small
        triangulation angle. Returns (#observations removed, #points removed)."""
        pids, imgs, kps = self.observations()
        err = self.observation_errors(pids, imgs, kps)
        n_obs = 0
        for pid, img in zip(pids[err > max_error], imgs[err > max_error]):
            if pid in self.points and img in self.points[pid].track:
                self.remove_observation(pid, img)
                n_obs += 1

        pids, imgs, _ = self.observations()
        if len(pids) == 0:
            return n_obs, 0
        centers = np.full((len(self.images), 3), np.nan)
        for img in self.poses:
            centers[img] = self.center(img)
        rays = np.stack([self.points[p].xyz for p in pids]) - centers[imgs]
        rays /= np.maximum(np.linalg.norm(rays, axis=1, keepdims=True), 1e-12)
        uniq, first, inverse = np.unique(pids, return_index=True, return_inverse=True)
        cos = np.clip(np.sum(rays * rays[first][inverse], axis=1), -1.0, 1.0)
        max_angle = np.zeros(len(uniq))
        np.maximum.at(max_angle, inverse, np.degrees(np.arccos(cos)))
        small = uniq[max_angle < min_angle]
        for pid in small:
            self.remove_point(pid)
        return n_obs, len(small)

    def summary(self) -> dict:
        pids, imgs, kps = self.observations()
        err = self.observation_errors(pids, imgs, kps)
        track_len = [len(p.track) for p in self.points.values()]
        return {
            "num_images": len(self.images),
            "num_registered": len(self.poses),
            "num_points": len(self.points),
            "num_observations": len(pids),
            "mean_track_length": float(np.mean(track_len)) if track_len else 0.0,
            "mean_reprojection_error": float(np.mean(err)) if len(err) else float("nan"),
            "median_reprojection_error": float(np.median(err)) if len(err) else float("nan"),
        }

    def per_image_stats(self) -> list[dict]:
        pids, imgs, kps = self.observations()
        err = self.observation_errors(pids, imgs, kps)
        stats = []
        for i, img in enumerate(self.images):
            sel = imgs == i
            stats.append(
                {
                    "image": img.name,
                    "registered": i in self.poses,
                    "num_keypoints": len(img.pts),
                    "num_observations": int(sel.sum()),
                    "mean_reprojection_error": float(err[sel].mean()) if sel.any() else None,
                    "focal_px": float(self.K[i][0, 0]),
                }
            )
        return stats


class IncrementalSfM:
    def __init__(self, images: list[ImageData], geometries: dict[tuple[int, int], TwoViewGeometry], cfg: SfMConfig):
        self.images, self.geometries, self.cfg = images, geometries, cfg
        self.rec = Reconstruction(images)
        self.rng = np.random.default_rng(cfg.seed)
        # neighbors[i][j]: (M, 2) matches with column 0 indexing image i and column 1 image j
        self.neighbors: list[dict[int, np.ndarray]] = [{} for _ in images]
        for (i, j), geom in geometries.items():
            self.neighbors[i][j] = geom.matches
            self.neighbors[j][i] = geom.matches[:, ::-1]
        self._last_attempt: dict[int, int] = {}  # image -> model size when registration last failed
        self.history: list[dict] = []
        self.ba_log: list[dict] = []

    # --- main loop ---------------------------------------------------------

    def run(self) -> Reconstruction:
        cfg = self.cfg
        self._initialize()
        last_ba = len(self.rec.poses)  # _initialize() ends with a global BA
        while True:
            candidate = self._next_image()
            if candidate is None:
                break
            img, kps, pids = candidate
            start = time.perf_counter()
            if not self._register(img, kps, pids):
                self._last_attempt[img] = len(self.rec.poses)
                continue
            n_new = self._triangulate(img)
            self.history[-1].update(new_points=n_new, total_points=len(self.rec.points), time_s=time.perf_counter() - start)
            log.info(
                "Registered %-25s [%d/%d]  inliers %4d/%-4d  +%d points (total %d)",
                self.images[img].name,
                len(self.rec.poses),
                len(self.images),
                self.history[-1]["inliers"],
                self.history[-1]["correspondences"],
                n_new,
                len(self.rec.points),
            )
            if cfg.ba_growth and len(self.rec.poses) >= cfg.ba_growth * last_ba:
                self._global_ba(cfg.ba_max_nfev)
                last_ba = len(self.rec.poses)
        self._global_ba(cfg.ba_final_max_nfev)
        unregistered = [im.name for i, im in enumerate(self.images) if i not in self.rec.poses]
        if unregistered:
            log.warning("%d images could not be registered: %s", len(unregistered), ", ".join(unregistered))
        return self.rec

    def _global_ba(self, max_nfev: int) -> None:
        cfg = self.cfg
        order = self.rec.registration_order
        info = bundle_adjust(
            self.rec,
            max_nfev=max_nfev,
            loss=cfg.ba_loss,
            loss_scale=cfg.ba_loss_scale,
            # the focal length is poorly constrained by few views; refine it only later
            refine_focal=cfg.ba_refine_focal and len(order) >= cfg.ba_refine_focal_min_images,
            fixed_images=(order[0],),
            scale_anchor=order[1],
        )
        n_obs, n_pts = self.rec.filter(cfg.max_reproj_error, cfg.min_tri_angle)
        info.update(removed_observations=n_obs, removed_points=n_pts, num_registered=len(self.rec.poses))
        self.ba_log.append(info)
        log.info(
            "BA: %d cams, %d points, error %.3f -> %.3f px (%.1fs); filtered %d obs, %d points",
            info["num_cameras"],
            info["num_points"],
            info["mean_error_before"],
            info["mean_error_after"],
            info["time_s"],
            n_obs,
            n_pts,
        )

    # --- initialisation ----------------------------------------------------

    def _two_view(self, i: int, j: int, geom: TwoViewGeometry):
        m = geom.matches
        K1, K2 = self.rec.K[i], self.rec.K[j]
        x1, x2 = self.images[i].pts[m[:, 0]], self.images[j].pts[m[:, 1]]
        E = essential_from_fundamental(geom.F, K1, K2)
        R, t, X, in_front = pose_from_essential(E, pixel_to_normalized(K1, x1), pixel_to_normalized(K2, x2))
        with np.errstate(invalid="ignore"):
            err1 = reprojection_error(K1, np.eye(3), np.zeros(3), X, x1)
            err2 = reprojection_error(K2, R, t, X, x2)
            angle = triangulation_angle(np.zeros(3), camera_center(R, t), X)
            valid = in_front & (err1 < self.cfg.max_reproj_error) & (err2 < self.cfg.max_reproj_error)
            valid &= angle >= self.cfg.min_tri_angle
        median_angle = float(np.median(angle[valid])) if valid.any() else 0.0
        return R, t, X, valid, median_angle

    def _initialize(self) -> None:
        cfg = self.cfg
        ranked = sorted(self.geometries.items(), key=lambda kv: -kv[1].num_inliers)[: cfg.init_max_pairs_to_try]
        if not ranked:
            raise RuntimeError("No verified image pairs -- check image overlap and matching settings.")
        candidates = []
        for (i, j), geom in ranked:
            R, t, X, valid, med = self._two_view(i, j, geom)
            strict = (
                geom.num_inliers >= cfg.init_min_inliers
                and geom.h_ratio <= cfg.init_max_h_ratio
                and valid.sum() >= cfg.init_min_points
                and med >= cfg.init_min_median_angle
            )
            candidates.append((strict, int(valid.sum()), i, j, geom, R, t, X, valid, med))
        strict = [c for c in candidates if c[0]]
        if not strict:
            log.warning("No initial pair satisfies all criteria; falling back to the pair with most valid points.")
        _, n_valid, i, j, geom, R, t, X, valid, med = max(strict or candidates, key=lambda c: c[1])
        if n_valid < 8:
            raise RuntimeError("Initialisation failed: too few points could be triangulated.")
        log.info(
            "Initial pair: %s / %s  (%d inliers, H/F ratio %.2f, %d points, median angle %.1f deg)",
            self.images[i].name,
            self.images[j].name,
            geom.num_inliers,
            geom.h_ratio,
            n_valid,
            med,
        )
        self.rec.register(i, np.eye(3), np.zeros(3))
        self.rec.register(j, R, t)
        m = geom.matches
        for k in np.flatnonzero(valid):
            self.rec.add_point(X[k], {i: int(m[k, 0]), j: int(m[k, 1])})
        self.history += [{"image": self.images[i].name, "init": True}, {"image": self.images[j].name, "init": True}]
        self._global_ba(self.cfg.ba_max_nfev)

    # --- registration ------------------------------------------------------

    def _correspondences(self, img: int):
        """Unique 2D-3D correspondences of an unregistered image via its matches."""
        kps, pids = [], []
        for r, m in self.neighbors[img].items():
            if r in self.rec.poses:
                p = self.rec.kp2pt[r][m[:, 1]]
                kps.append(m[p >= 0, 0])
                pids.append(p[p >= 0])
        if not kps:
            return np.zeros(0, np.int64), np.zeros(0, np.int64)
        kps, pids = np.concatenate(kps), np.concatenate(pids)
        _, idx = np.unique(kps, return_index=True)
        kps, pids = kps[idx], pids[idx]
        _, idx = np.unique(pids, return_index=True)
        return kps[idx], pids[idx]

    def _next_image(self):
        best = None
        for img in range(len(self.images)):
            if img in self.rec.poses or self._last_attempt.get(img) == len(self.rec.poses):
                continue
            kps, pids = self._correspondences(img)
            if len(kps) >= self.cfg.pnp_min_inliers and (best is None or len(kps) > len(best[1])):
                best = (img, kps, pids)
        return best

    def _solve_pnp(self, X, x, K):
        cfg = self.cfg
        if cfg.pnp_solver == "opencv":  # library baseline, used only for ablation studies
            import cv2

            ok, rvec, tvec, inl = cv2.solvePnPRansac(
                X, x, K, None,
                iterationsCount=cfg.ransac_max_iters,
                reprojectionError=cfg.pnp_ransac_threshold,
                confidence=cfg.ransac_confidence,
                flags=cv2.SOLVEPNP_EPNP,
            )  # fmt: skip
            mask = np.zeros(len(X), dtype=bool)
            if not ok or inl is None:
                return None, None, mask
            mask[inl.ravel()] = True
            return cv2.Rodrigues(rvec)[0], tvec.ravel(), mask
        return estimate_pose_pnp(
            X, x, K, cfg.pnp_ransac_threshold, cfg.ransac_confidence, cfg.ransac_max_iters, self.rng, cfg.pnp_solver
        )

    def _register(self, img: int, kps: np.ndarray, pids: np.ndarray) -> bool:
        cfg, K = self.cfg, self.rec.K[img]
        X = np.stack([self.rec.points[p].xyz for p in pids])
        x = self.images[img].pts[kps]
        R, t, inliers = self._solve_pnp(X, x, K)
        # Refine before applying the inlier threshold: a pose from a minimal sample is often too
        # inaccurate to collect all inliers, which made marginal images fail to register.
        for _ in range(2):
            if R is None or inliers.sum() < 6:
                break
            R, t = refine_pose(R, t, K, X[inliers], x[inliers], cfg.ba_loss, cfg.ba_loss_scale)
            inliers = reprojection_error(K, R, t, X, x) < cfg.pnp_ransac_threshold
        if R is None or inliers.sum() < cfg.pnp_min_inliers:
            log.debug("PnP failed for %s (%d inliers)", self.images[img].name, inliers.sum())
            return False
        self.rec.register(img, R, t)
        for kp, pid in zip(kps[inliers], pids[inliers]):
            self.rec.add_observation(int(pid), img, int(kp))
        self.history.append(
            {"image": self.images[img].name, "correspondences": len(kps), "inliers": int(inliers.sum())}
        )
        return True

    # --- triangulation -----------------------------------------------------

    def _extend_tracks(self, img: int, kps: np.ndarray, pids: np.ndarray) -> None:
        """Add observations of existing points in a registered image if they reproject well."""
        if len(kps) == 0:
            return
        R, t = self.rec.poses[img]
        X = np.stack([self.rec.points[p].xyz for p in pids])
        ok = reprojection_error(self.rec.K[img], R, t, X, self.images[img].pts[kps]) < self.cfg.max_reproj_error
        for kp, pid in zip(kps[ok], pids[ok]):
            if img not in self.rec.points[pid].track and self.rec.kp2pt[img][kp] < 0:
                self.rec.add_observation(int(pid), img, int(kp))

    def _triangulate(self, img: int) -> int:
        cfg, rec = self.cfg, self.rec
        R1, t1 = rec.poses[img]
        K1, C1 = rec.K[img], rec.center(img)
        n_new = 0
        for r, m in self.neighbors[img].items():
            if r not in rec.poses:
                continue
            a, b = rec.kp2pt[img][m[:, 0]], rec.kp2pt[r][m[:, 1]]
            self._extend_tracks(img, m[(a < 0) & (b >= 0), 0], b[(a < 0) & (b >= 0)])
            self._extend_tracks(r, m[(a >= 0) & (b < 0), 1], a[(a >= 0) & (b < 0)])

            a, b = rec.kp2pt[img][m[:, 0]], rec.kp2pt[r][m[:, 1]]
            sel = m[(a < 0) & (b < 0)]
            if len(sel) == 0:
                continue
            R2, t2 = rec.poses[r]
            K2 = rec.K[r]
            x1, x2 = self.images[img].pts[sel[:, 0]], self.images[r].pts[sel[:, 1]]
            X = triangulate_dlt(
                np.hstack([R1, t1[:, None]]),
                np.hstack([R2, t2[:, None]]),
                pixel_to_normalized(K1, x1),
                pixel_to_normalized(K2, x2),
            )
            with np.errstate(invalid="ignore"):
                ok = np.isfinite(X).all(axis=1)
                ok &= reprojection_error(K1, R1, t1, X, x1) < cfg.max_reproj_error
                ok &= reprojection_error(K2, R2, t2, X, x2) < cfg.max_reproj_error
                ok &= triangulation_angle(C1, rec.center(r), X) >= cfg.min_tri_angle
            for k in np.flatnonzero(ok):
                rec.add_point(X[k], {img: int(sel[k, 0]), r: int(sel[k, 1])})
            n_new += int(ok.sum())
        return n_new
