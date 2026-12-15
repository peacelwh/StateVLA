"""Rotation utilities.

The readout of the end-effector orientation follows the discretised Euler
parameterisation used by PerAct / RVT-2 / BridgeVLA (5 degree bins, extrinsic
``xyz`` convention).  Angles are always expressed in the workspace frame that
is carried by the vector channels of the persistent state, which keeps the
readout consistent under a rigid re-expression of the state.
"""
from __future__ import annotations

import numpy as np
import torch
from scipy.spatial.transform import Rotation

ROT_RESOLUTION = 5.0
NUM_ROT_BINS = int(360 / ROT_RESOLUTION)


def normalize_quaternion(quat: np.ndarray) -> np.ndarray:
    quat = np.asarray(quat, dtype=np.float64)
    quat = quat / np.linalg.norm(quat, axis=-1, keepdims=True)
    if quat.ndim == 1:
        return -quat if quat[-1] < 0 else quat
    flip = quat[..., -1] < 0
    quat[flip] = -quat[flip]
    return quat


def _gimbal_fix(euler: np.ndarray) -> np.ndarray:
    """Collapse the x/y ambiguity close to y = +-90 degrees (see RVT)."""
    euler = np.array(euler, dtype=np.float64)
    select1 = (89 < euler[..., 1]) & (euler[..., 1] < 91)
    euler[select1, 1] = 90
    select2 = (-91 < euler[..., 1]) & (euler[..., 1] < -89)
    euler[select2, 1] = -90
    import warnings

    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        rotation = Rotation.from_euler("xyz", euler, degrees=True)
        euler = rotation.as_euler("xyz", degrees=True)
    return euler


def quaternion_to_euler(quat: np.ndarray) -> np.ndarray:
    """xyzw quaternion -> Euler angles [deg] in the convention of the discretised orientation target."""
    import warnings

    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        euler = Rotation.from_quat(normalize_quaternion(quat)).as_euler("xyz", degrees=True)
    return _gimbal_fix(euler)


def quaternion_to_discrete_euler(quat: np.ndarray, resolution: float = ROT_RESOLUTION) -> np.ndarray:
    """xyzw quaternion -> three bin indices in [0, 360 / resolution)."""
    euler = Rotation.from_quat(quat).as_euler("xyz", degrees=True)
    euler = _gimbal_fix(euler)
    disc = np.around((euler + 180.0) / resolution).astype(np.int64)
    disc[disc == int(360 / resolution)] = 0
    return disc


def discrete_euler_to_quaternion(disc: np.ndarray, resolution: float = ROT_RESOLUTION) -> np.ndarray:
    euler = np.asarray(disc, dtype=np.float64) * resolution - 180.0
    return Rotation.from_euler("xyz", euler, degrees=True).as_quat()


def quaternion_to_matrix_np(quat: np.ndarray) -> np.ndarray:
    return Rotation.from_quat(quat).as_matrix()


def matrix_to_quaternion_np(matrix: np.ndarray) -> np.ndarray:
    return normalize_quaternion(Rotation.from_matrix(matrix).as_quat())


def yaw_matrix(angle: torch.Tensor) -> torch.Tensor:
    """Rotation about the gravity axis; ``angle`` in radians, shape [...]."""
    cos, sin = torch.cos(angle), torch.sin(angle)
    zero, one = torch.zeros_like(angle), torch.ones_like(angle)
    return torch.stack([cos, -sin, zero, sin, cos, zero, zero, zero, one], -1).reshape(*angle.shape, 3, 3)
