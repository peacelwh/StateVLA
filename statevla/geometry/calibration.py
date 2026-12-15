"""Camera calibration recovered from organised point maps.

Some datasets store the unprojected point map of every view but not the
camera parameters.  Because the point map of a pinhole camera satisfies
``d [u, v, 1]^T = K R^T (p - C)`` exactly, the projection matrix follows from
a direct linear transform over all pixels, which recovers the intrinsics, the
camera-to-workspace extrinsics and the metric depth of the view.
"""
from __future__ import annotations

import numpy as np
from scipy.linalg import rq


def canonical_camera(k: np.ndarray, extr: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """One camera frame per camera: negative focal lengths, the convention of the simulator calibration.

    The direct linear transform leaves the signs of the two image axes open (K S and R S describe the same
    projection for S = diag(+-1, +-1, 1)).  Fixing them makes the rotation of a view comparable across samples,
    which the end-effector anchor of the wrist view needs; projection and unprojection are unchanged.
    """
    flip = np.diag([-1.0 if k[0, 0] > 0 else 1.0, -1.0 if k[1, 1] > 0 else 1.0, 1.0])
    out = np.array(extr, dtype=np.float64, copy=True)
    out[:3, :3] = out[:3, :3] @ flip
    return np.asarray(k, dtype=np.float64) @ flip, out


def calibrate_from_point_map(points: np.ndarray, stride: int = 4) -> tuple[np.ndarray, np.ndarray, float]:
    """points [H,W,3] workspace-frame point map -> (K [3,3], E [4,4] camera-to-workspace, rms pixel residual)."""
    h, w, _ = points.shape
    rows, cols = np.meshgrid(np.arange(h), np.arange(w), indexing="ij")
    sel = (slice(None, None, stride), slice(None, None, stride))
    x = points[sel].reshape(-1, 3).astype(np.float64)
    u = cols[sel].reshape(-1).astype(np.float64)
    v = rows[sel].reshape(-1).astype(np.float64)
    ok = np.isfinite(x).all(1)
    x, u, v = x[ok], u[ok], v[ok]
    mean, scale = x.mean(0), x.std() + 1e-9
    xn = (x - mean) / scale
    xh = np.concatenate([xn, np.ones((len(xn), 1))], 1)
    zero = np.zeros_like(xh)
    a = np.concatenate([np.concatenate([xh, zero, -u[:, None] * xh], 1), np.concatenate([zero, xh, -v[:, None] * xh], 1)], 0)
    _, _, vt = np.linalg.svd(a.T @ a)
    p = vt[-1].reshape(3, 4)
    # undo the normalisation of the workspace coordinates
    t = np.eye(4)
    t[:3, :3] /= scale
    t[:3, 3] = -mean / scale
    p = p @ t
    m, p4 = p[:, :3], p[:, 3]
    norm = np.linalg.norm(m[2])
    m, p4 = m / norm, p4 / norm
    center = -np.linalg.solve(m, p4)
    if np.median((x - center) @ m[2]) < 0:  # depths must be positive
        m, p4 = -m, -p4
    k, q = rq(m)
    sign = np.diag(np.sign(np.diag(k)))
    sign[2, 2] = 1.0 if k[2, 2] > 0 else -1.0
    # keep K[2] = [0, 0, 1] and q[2] = optical axis; the signs of the focal lengths follow the data
    fix = np.diag([1.0, 1.0, np.sign(k[2, 2])])
    k, q = k @ fix, fix @ q
    k = k / k[2, 2]
    extr = np.eye(4)
    extr[:3, :3] = q.T
    extr[:3, 3] = center
    k, extr = canonical_camera(k, extr)
    q = extr[:3, :3].T
    cam = (x - center) @ q.T
    proj = cam @ k.T
    res = np.sqrt(np.mean((proj[:, 0] / proj[:, 2] - u) ** 2 + (proj[:, 1] / proj[:, 2] - v) ** 2))
    return k, extr, float(res)


def depth_from_point_map(points: np.ndarray, extr: np.ndarray) -> np.ndarray:
    return (points - extr[:3, 3]) @ extr[:3, 2]


_RAY_CACHE: dict = {}


def point_map_from_depth(depth: np.ndarray, k: np.ndarray, extr: np.ndarray) -> np.ndarray:
    """Calibrated unprojection, Eq. (4): p = R^cw D(u) K^-1 [u, v, 1]^T + t^cw."""
    h, w = depth.shape
    if (h, w) not in _RAY_CACHE:
        rows, cols = np.meshgrid(np.arange(h), np.arange(w), indexing="ij")
        _RAY_CACHE[(h, w)] = np.stack([cols, rows, np.ones_like(cols)], -1).astype(np.float64).reshape(-1, 3)
    # rays in the workspace frame: R^cw K^-1 [u, v, 1]^T  (one 3x3 product per view)
    transform = extr[:3, :3].astype(np.float64) @ np.linalg.inv(k.astype(np.float64))
    rays = _RAY_CACHE[(h, w)] @ transform.T
    points = rays * depth.reshape(-1, 1) + extr[:3, 3]
    return points.reshape(h, w, 3)
