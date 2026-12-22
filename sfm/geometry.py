"""Multi-view geometry primitives, implemented from scratch with NumPy.

Only generic linear algebra (SVD) is used here. None of the OpenCV geometry
solvers (findFundamentalMat, findEssentialMat, recoverPose, triangulatePoints,
solvePnP, ...) are called in this module.

Conventions
-----------
* A camera pose (R, t) maps world to camera coordinates: X_c = R @ X_w + t.
* Pixel coordinates follow OpenCV: the centre of the top-left pixel is (0, 0).
* Functions ending in ``_batch`` take a leading batch dimension B, so that many
  RANSAC hypotheses can be solved with a single vectorised SVD.
"""

from __future__ import annotations

import numpy as np

# ---------------------------------------------------------------------------
# Basic helpers
# ---------------------------------------------------------------------------


def to_homogeneous(x: np.ndarray) -> np.ndarray:
    return np.concatenate([x, np.ones(x.shape[:-1] + (1,))], axis=-1)


def hartley_normalization(x: np.ndarray) -> np.ndarray:
    """Similarity T such that T x has zero mean and mean distance sqrt(2) to the origin."""
    c = x.mean(axis=0)
    d = np.linalg.norm(x - c, axis=1).mean()
    s = np.sqrt(2.0) / max(d, 1e-12)
    return np.array([[s, 0.0, -s * c[0]], [0.0, s, -s * c[1]], [0.0, 0.0, 1.0]])


def apply_homography(H: np.ndarray, x: np.ndarray) -> np.ndarray:
    """Apply a 3x3 transform (or a batch (B, 3, 3)) to 2-D points (N, 2)."""
    xh = to_homogeneous(x) @ np.swapaxes(H, -1, -2)
    return xh[..., :2] / xh[..., 2:3]


def pixel_to_normalized(K: np.ndarray, x: np.ndarray) -> np.ndarray:
    return apply_homography(np.linalg.inv(K), x)


def camera_center(R: np.ndarray, t: np.ndarray) -> np.ndarray:
    return -R.T @ t


def project(K: np.ndarray, R: np.ndarray, t: np.ndarray, X: np.ndarray):
    """Project world points X (N, 3). Returns pixel coordinates (N, 2) and depths (N,)."""
    Xc = X @ R.T + t
    z = Xc[:, 2]
    with np.errstate(divide="ignore", invalid="ignore"):
        uv = Xc[:, :2] / z[:, None]
    return uv @ K[:2, :2].T + K[:2, 2], z


def reprojection_error(K, R, t, X, x) -> np.ndarray:
    """Euclidean reprojection error in pixels; inf for points behind the camera."""
    uv, z = project(K, R, t, X)
    err = np.linalg.norm(uv - x, axis=1)
    err[~(z > 0)] = np.inf
    return err


def triangulation_angle(C1: np.ndarray, C2: np.ndarray, X: np.ndarray) -> np.ndarray:
    """Angle (degrees) between the viewing rays C1->X and C2->X."""
    r1, r2 = X - C1, X - C2
    denom = np.maximum(np.linalg.norm(r1, axis=-1) * np.linalg.norm(r2, axis=-1), 1e-12)
    cos = np.sum(r1 * r2, axis=-1) / denom
    return np.degrees(np.arccos(np.clip(cos, -1.0, 1.0)))


def ray_convergence_point(C: np.ndarray, A: np.ndarray, min_spread: float = 0.05) -> np.ndarray | None:
    """Least-squares point closest to the rays C_i + s a_i (unit directions A), i.e. where an
    object-centric capture is looking; None if the rays are (nearly) parallel."""
    n = len(C)
    M = n * np.eye(3) - A.T @ A  # sum over rays of (I - a a^T)
    if n < 3 or np.linalg.eigvalsh(M)[0] <= min_spread * n:
        return None
    return np.linalg.solve(M, C.sum(axis=0) - A.T @ np.sum(A * C, axis=1))


def _null_vector_batch(A: np.ndarray) -> np.ndarray:
    """Unit right null vector (least-squares) of every matrix in a batch (B, m, n)."""
    B, m, n = A.shape
    if m < n:  # pad with zero rows so that the reduced SVD returns all n singular vectors
        A = np.concatenate([A, np.zeros((B, n - m, n))], axis=1)
    _, _, Vt = np.linalg.svd(A, full_matrices=False)
    return Vt[:, -1, :]


# ---------------------------------------------------------------------------
# Fundamental matrix / homography
# ---------------------------------------------------------------------------


def fundamental_8point_batch(x1: np.ndarray, x2: np.ndarray) -> np.ndarray:
    """Linear eight-point algorithm with rank-2 enforcement.

    x1, x2: (B, n, 2) correspondences (Hartley-normalised), n >= 8.
    Returns F (B, 3, 3) with x2^T F x1 = 0.
    """
    u1, v1 = x1[..., 0], x1[..., 1]
    u2, v2 = x2[..., 0], x2[..., 1]
    A = np.stack([u2 * u1, u2 * v1, u2, v2 * u1, v2 * v1, v2, u1, v1, np.ones_like(u1)], axis=-1)
    F = _null_vector_batch(A).reshape(-1, 3, 3)
    U, S, Vt = np.linalg.svd(F)
    S[:, 2] = 0.0
    return U @ (S[:, :, None] * Vt)


def fundamental_8point(x1: np.ndarray, x2: np.ndarray) -> np.ndarray:
    """Normalised eight-point algorithm on pixel correspondences (N, 2)."""
    T1, T2 = hartley_normalization(x1), hartley_normalization(x2)
    Fn = fundamental_8point_batch(apply_homography(T1, x1)[None], apply_homography(T2, x2)[None])[0]
    F = T2.T @ Fn @ T1
    return F / np.linalg.norm(F)


def sampson_distance(F: np.ndarray, x1: np.ndarray, x2: np.ndarray) -> np.ndarray:
    """Squared Sampson distance (pixels^2). F: (3, 3) or (B, 3, 3); x1, x2: (N, 2)."""
    single = F.ndim == 2
    F = F[None] if single else F
    x1h, x2h = to_homogeneous(x1), to_homogeneous(x2)
    Fx1 = np.einsum("bij,nj->bni", F, x1h)
    Ftx2 = np.einsum("bji,nj->bni", F, x2h)
    num = np.einsum("ni,bni->bn", x2h, Fx1) ** 2
    den = Fx1[..., 0] ** 2 + Fx1[..., 1] ** 2 + Ftx2[..., 0] ** 2 + Ftx2[..., 1] ** 2
    d = num / np.maximum(den, 1e-12)
    return d[0] if single else d


def homography_dlt_batch(x1: np.ndarray, x2: np.ndarray) -> np.ndarray:
    """Direct linear transform for x2 ~ H x1. x1, x2: (B, n, 2), n >= 4."""
    u1, v1 = x1[..., 0], x1[..., 1]
    u2, v2 = x2[..., 0], x2[..., 1]
    z, o = np.zeros_like(u1), np.ones_like(u1)
    r1 = np.stack([-u1, -v1, -o, z, z, z, u2 * u1, u2 * v1, u2], axis=-1)
    r2 = np.stack([z, z, z, -u1, -v1, -o, v2 * u1, v2 * v1, v2], axis=-1)
    return _null_vector_batch(np.concatenate([r1, r2], axis=1)).reshape(-1, 3, 3)


def homography_transfer_error(H: np.ndarray, x1: np.ndarray, x2: np.ndarray) -> np.ndarray:
    """Squared forward transfer error ||x2 - H x1||^2. H: (3, 3) or (B, 3, 3)."""
    with np.errstate(divide="ignore", invalid="ignore"):
        return np.sum((apply_homography(H, x1) - x2) ** 2, axis=-1)


# ---------------------------------------------------------------------------
# Essential matrix and relative pose
# ---------------------------------------------------------------------------


def essential_from_fundamental(F: np.ndarray, K1: np.ndarray, K2: np.ndarray) -> np.ndarray:
    """E = K2^T F K1, projected onto the essential manifold (singular values 1, 1, 0)."""
    U, _, Vt = np.linalg.svd(K2.T @ F @ K1)
    return U @ np.diag([1.0, 1.0, 0.0]) @ Vt


def decompose_essential(E: np.ndarray) -> list[tuple[np.ndarray, np.ndarray]]:
    """The four (R, t) candidates of an essential matrix (Hartley & Zisserman, Result 9.19)."""
    U, _, Vt = np.linalg.svd(E)
    if np.linalg.det(U) < 0:
        U = -U
    if np.linalg.det(Vt) < 0:
        Vt = -Vt
    W = np.array([[0.0, -1.0, 0.0], [1.0, 0.0, 0.0], [0.0, 0.0, 1.0]])
    R1, R2 = U @ W @ Vt, U @ W.T @ Vt
    t = U[:, 2]
    return [(R1, t), (R1, -t), (R2, t), (R2, -t)]


def triangulate_dlt(P1: np.ndarray, P2: np.ndarray, x1: np.ndarray, x2: np.ndarray) -> np.ndarray:
    """Linear (DLT) triangulation of N correspondences.

    P1, P2: (3, 4) projection matrices; x1, x2: (N, 2) points in the same image
    coordinates as P (normalised coordinates with P = [R | t] are best conditioned).
    """
    A = np.stack(
        [
            x1[:, 0:1] * P1[2] - P1[0],
            x1[:, 1:2] * P1[2] - P1[1],
            x2[:, 0:1] * P2[2] - P2[0],
            x2[:, 1:2] * P2[2] - P2[1],
        ],
        axis=1,
    )
    A /= np.maximum(np.linalg.norm(A, axis=2, keepdims=True), 1e-12)
    _, _, Vt = np.linalg.svd(A)
    Xh = Vt[:, -1, :]
    with np.errstate(divide="ignore", invalid="ignore"):
        return Xh[:, :3] / Xh[:, 3:4]


def pose_from_essential(E: np.ndarray, x1n: np.ndarray, x2n: np.ndarray):
    """Select the decomposition of E with most points in front of both cameras (cheirality).

    x1n, x2n: normalised image coordinates. Returns (R, t, X, in_front) where X are
    the triangulated points in the frame of camera 1.
    """
    P1 = np.hstack([np.eye(3), np.zeros((3, 1))])
    best = None
    for R, t in decompose_essential(E):
        X = triangulate_dlt(P1, np.hstack([R, t[:, None]]), x1n, x2n)
        with np.errstate(invalid="ignore"):
            in_front = np.isfinite(X).all(axis=1) & (X[:, 2] > 0) & (X @ R[2] + t[2] > 0)
        if best is None or in_front.sum() > best[3].sum():
            best = (R, t, X, in_front)
    return best


# ---------------------------------------------------------------------------
# Absolute pose (PnP)
# ---------------------------------------------------------------------------


def pnp_dlt_batch(X: np.ndarray, x: np.ndarray):
    """Calibrated linear PnP (DLT on [R | t]) followed by projection onto SO(3).

    X: (B, n, 3) world points, x: (B, n, 2) normalised image coordinates, n >= 6.
    Returns R (B, 3, 3) and t (B, 3).
    """
    # Condition the 3-D points: X = s * Xn + c
    c = X.mean(axis=1, keepdims=True)
    s = np.maximum(np.linalg.norm(X - c, axis=2).mean(axis=1) / np.sqrt(3.0), 1e-12)
    Xh = to_homogeneous((X - c) / s[:, None, None])
    z = np.zeros_like(Xh)
    r1 = np.concatenate([Xh, z, -x[..., 0:1] * Xh], axis=-1)
    r2 = np.concatenate([z, Xh, -x[..., 1:2] * Xh], axis=-1)
    M = _null_vector_batch(np.concatenate([r1, r2], axis=1)).reshape(-1, 3, 4)
    # M = lam * [s R | R c + t]; fix the sign of lam so that det(R) = +1
    M = M * np.sign(np.linalg.det(M[:, :, :3]))[:, None, None]
    U, S, Vt = np.linalg.svd(M[:, :, :3])
    R = U @ Vt
    with np.errstate(divide="ignore", invalid="ignore"):
        lam = S.mean(axis=1) / s
        t = M[:, :, 3] / lam[:, None] - np.einsum("bij,bj->bi", R, c[:, 0])
    return R, t


def p3p_batch(X: np.ndarray, f: np.ndarray):
    """Minimal absolute pose from three 2D-3D correspondences (Grunert's P3P, see Haralick et al. 1994).

    X: (B, 3, 3) world points, f: (B, 3, 3) unit bearing vectors of their images.
    The law of cosines on the triangle of world points gives three equations in the depths
    s1, s2, s3; with x = s2 / s1 and y = s3 / s1 they reduce to a quartic in y. Unlike the
    DLT, the problem stays well posed when the scene points are coplanar.
    Returns R (B, 4, 3, 3), t (B, 4, 3) and a (B, 4) mask of the real solutions with positive
    depths; the other entries are NaN.
    """
    ca = np.sum(f[:, 1] * f[:, 2], axis=1)  # cosines of the angles between the rays 2-3, 1-3 and 1-2
    cb = np.sum(f[:, 0] * f[:, 2], axis=1)
    cg = np.sum(f[:, 0] * f[:, 1], axis=1)
    a2 = np.sum((X[:, 1] - X[:, 2]) ** 2, axis=1)  # squared sides opposite to points 1, 2 and 3
    b2 = np.sum((X[:, 0] - X[:, 2]) ** 2, axis=1)
    c2 = np.sum((X[:, 0] - X[:, 1]) ** 2, axis=1)
    with np.errstate(divide="ignore", invalid="ignore", over="ignore"):
        A, C = a2 / b2, c2 / b2
        # s1^2 (1 + x^2 - 2 cg x) = C b2,  s1^2 (1 + y^2 - 2 cb y) = b2,  s1^2 (x^2 + y^2 - 2 ca x y) = A b2.
        # Dividing by the second equation and subtracting the other two gives x = N(y) / D(y);
        # substituting it into x^2 - 2 cg x + E(y) = 0 gives the quartic N^2 - 2 cg N D + E D^2 = 0.
        K = C - A
        N = np.stack([K - 1, -2 * K * cb, 1 + K], axis=1)  # polynomial coefficients, increasing degree
        D = np.stack([-2 * cg, 2 * ca], axis=1)
        E = np.stack([1 - C, 2 * C * cb, -C], axis=1)
        Q = _polymul(N, N) + _polymul(E, _polymul(D, D))
        Q[:, :4] -= 2 * cg[:, None] * _polymul(N, D)
        y = _real_roots_quartic(Q)
        s1 = np.sqrt(b2[:, None] / (1 + y**2 - 2 * cb[:, None] * y))
        s3 = y * s1
        # x = N / D is ill-conditioned when D(y) ~ 0 (similar depths and ray angles, e.g. a fronto-parallel
        # plane): take s2 from the side |X1 X2| instead and keep the root that also fits the side |X2 X3|.
        r = np.sqrt(np.maximum(c2[:, None] - s1**2 * (1 - cg[:, None] ** 2), 0.0))
        s2 = s1 * cg[:, None] + np.stack([r, -r])
        fit23 = np.abs(s2**2 + s3**2 - 2 * ca[:, None] * s2 * s3 - a2[:, None])
        s2 = np.where(fit23[0] <= fit23[1], s2[0], s2[1])
        depths = _refine_p3p_depths(np.stack([s1, s2, s3], axis=2), ca, cb, cg, a2, b2, c2)  # (B, 4, 3)
        valid = np.isfinite(depths).all(axis=2) & (depths > 0).all(axis=2)
    Xw = np.broadcast_to(X[:, None], (len(X), 4, 3, 3))
    Xc = np.where(valid[..., None, None], depths[..., None] * f[:, None], Xw)  # camera-frame points
    R, t = rigid_transform_batch(Xw, Xc)
    R[~valid], t[~valid] = np.nan, np.nan
    return R, t, valid


def _refine_p3p_depths(s, ca, cb, cg, a2, b2, c2, iters: int = 2):
    """Newton steps on the three law-of-cosines equations in the depths s (B, k, 3)."""
    ca, cb, cg, a2, b2, c2 = (v[:, None] for v in (ca, cb, cg, a2, b2, c2))

    def equations(s):
        s1, s2, s3 = s[..., 0], s[..., 1], s[..., 2]
        F = np.stack(
            [s1**2 + s2**2 - 2 * cg * s1 * s2 - c2, s1**2 + s3**2 - 2 * cb * s1 * s3 - b2,
             s2**2 + s3**2 - 2 * ca * s2 * s3 - a2], axis=-1,
        )  # fmt: skip
        z = np.zeros_like(s1)
        J = np.stack(
            [np.stack([s1 - cg * s2, s2 - cg * s1, z], -1), np.stack([s1 - cb * s3, z, s3 - cb * s1], -1),
             np.stack([z, s2 - ca * s3, s3 - ca * s2], -1)], axis=-2,
        ) * 2  # fmt: skip
        return F, J

    for _ in range(iters):
        F, J = equations(s)
        ok = np.isfinite(F).all(-1) & np.isfinite(J).all((-1, -2)) & (np.abs(np.linalg.det(np.nan_to_num(J))) > 1e-12)
        step = np.linalg.solve(np.where(ok[..., None, None], J, np.eye(3)), np.where(ok[..., None], F, 0.0)[..., None])
        s_new = s - step[..., 0]
        better = np.abs(equations(s_new)[0]).sum(-1) < np.abs(F).sum(-1)
        s = np.where((ok & better)[..., None], s_new, s)
    return s


def rigid_transform_batch(A: np.ndarray, B: np.ndarray):
    """Least-squares rotation and translation with B ~ R A + t for point sets (..., n, 3) (Kabsch)."""
    ca, cb = A.mean(axis=-2), B.mean(axis=-2)
    H = np.swapaxes(A - ca[..., None, :], -1, -2) @ (B - cb[..., None, :])
    U, _, Vt = np.linalg.svd(H)
    V, Ut = np.swapaxes(Vt, -1, -2), np.swapaxes(U, -1, -2)
    s = np.ones(H.shape[:-1])
    s[..., 2] = np.where(np.linalg.det(V @ Ut) < 0, -1.0, 1.0)  # no reflections
    R = (V * s[..., None, :]) @ Ut
    return R, cb - np.einsum("...ij,...j->...i", R, ca)


def _polymul(p: np.ndarray, q: np.ndarray) -> np.ndarray:
    """Product of batched polynomials (coefficients in increasing degree, (B, m) and (B, n))."""
    out = np.zeros((len(p), p.shape[1] + q.shape[1] - 1))
    for i in range(p.shape[1]):
        out[:, i : i + q.shape[1]] += p[:, i : i + 1] * q
    return out


def _polyval(p: np.ndarray, y: np.ndarray) -> np.ndarray:
    """Evaluate batched polynomials p (B, k) at y (B, m) (Horner)."""
    out = np.broadcast_to(p[:, -1:], y.shape).copy()
    for i in range(p.shape[1] - 2, -1, -1):
        out = out * y + p[:, i : i + 1]
    return out


def _real_roots_quartic(c: np.ndarray, polish: int = 2) -> np.ndarray:
    """Real roots of the quartics c0 + c1 y + ... + c4 y^4 (batch (B, 5)) as eigenvalues of the
    companion matrix, polished by Newton steps. Returns (B, 4); NaN marks complex roots and
    degenerate polynomials."""
    with np.errstate(invalid="ignore", over="ignore"):
        ok = np.isfinite(c).all(axis=1) & (np.abs(c[:, 4]) > 1e-12 * np.abs(c).max(axis=1))
    comp = np.zeros((len(c), 4, 4))
    comp[:, 1, 0] = comp[:, 2, 1] = comp[:, 3, 2] = 1.0
    comp[ok, 0] = -c[ok, 3::-1] / c[ok, 4:5]
    roots = np.linalg.eigvals(comp)
    y = roots.real
    real = ok[:, None] & (np.abs(roots.imag) <= 1e-6 * (1.0 + np.abs(y)))
    dc = c[:, 1:] * np.arange(1, 5)
    with np.errstate(divide="ignore", invalid="ignore", over="ignore"):
        for _ in range(polish):
            y_new = y - _polyval(c, y) / _polyval(dc, y)
            better = np.abs(_polyval(c, y_new)) < np.abs(_polyval(c, y))
            y = np.where(real & better, y_new, y)
    return np.where(real, y, np.nan)
