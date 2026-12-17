"""Pure, vectorized, invertible 3D coordinate frame transformations.

All internal computations use ISO 8855 / ROS REP-103 (+X forward, +Y left, +Z up)
in SI units (meters, radians).
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Tuple

import numpy as np
from numpy.typing import ArrayLike, NDArray

from kinematics_core.frames.conventions import AngleUnit, FrameId, LengthUnit

# Rotation matrices FROM ISO_8855 TO target frame (column-vector convention: v_dst = R @ v_src)
_R_ISO_TO_ISO = np.eye(3, dtype=np.float64)

# Godot local: +X right (-Y_iso), +Y up (+Z_iso), +Z back (-X_iso) -> -Z fwd (+X_iso)
_R_ISO_TO_GODOT = np.array(
    [
        [0.0, -1.0, 0.0],
        [0.0, 0.0, 1.0],
        [-1.0, 0.0, 0.0],
    ],
    dtype=np.float64,
)

# SAE J670: +X fwd (+X_iso), +Y right (-Y_iso), +Z down (-Z_iso)
_R_ISO_TO_SAE = np.array(
    [
        [1.0, 0.0, 0.0],
        [0.0, -1.0, 0.0],
        [0.0, 0.0, -1.0],
    ],
    dtype=np.float64,
)

_FROM_ISO_ROTATIONS = {
    FrameId.ISO_8855: _R_ISO_TO_ISO,
    FrameId.GODOT_LOCAL: _R_ISO_TO_GODOT,
    FrameId.SAE_J670: _R_ISO_TO_SAE,
    FrameId.OPTIMUM_K: _R_ISO_TO_ISO,
}


def rotation_matrix(src: FrameId, dst: FrameId) -> NDArray[np.float64]:
    """Return the 3x3 proper orthogonal rotation matrix R such that v_dst = R @ v_src."""
    if src not in _FROM_ISO_ROTATIONS or dst not in _FROM_ISO_ROTATIONS:
        raise ValueError(f"Unsupported frame pair: {src} -> {dst}")
    r_src_to_iso = _FROM_ISO_ROTATIONS[src].T
    r_iso_to_dst = _FROM_ISO_ROTATIONS[dst]
    return (r_iso_to_dst @ r_src_to_iso).copy()


def _apply_rotation(R: NDArray[np.float64], arr: ArrayLike) -> NDArray[np.float64]:
    """Apply 3x3 rotation matrix R to shape (3,) or (..., 3) float64 array."""
    v = np.asarray(arr, dtype=np.float64)
    if v.shape[-1] != 3:
        raise ValueError(f"Expected trailing dimension 3, got shape {v.shape}")
    return v @ R.T


def convert_vector(
    vec: ArrayLike,
    src: FrameId,
    dst: FrameId,
) -> NDArray[np.float64]:
    """Convert a free 3D vector (e.g. velocity, force) between coordinate frames."""
    if src == dst:
        return np.asarray(vec, dtype=np.float64).copy()
    return _apply_rotation(rotation_matrix(src, dst), vec)


def convert_point(
    point: ArrayLike,
    src: FrameId,
    dst: FrameId,
    *,
    origin_offset_src: ArrayLike | None = None,
) -> NDArray[np.float64]:
    """Convert a 3D point between coordinate frames with optional origin shift in src frame."""
    p = np.asarray(point, dtype=np.float64)
    if origin_offset_src is not None:
        p = p - np.asarray(origin_offset_src, dtype=np.float64)
    if src == dst:
        return p.copy()
    return _apply_rotation(rotation_matrix(src, dst), p)


def convert_moment(
    moment: ArrayLike,
    src: FrameId,
    dst: FrameId,
) -> NDArray[np.float64]:
    """Convert a 3D moment/torque pseudovector between right-handed frames.

    Because all supported frames have det(R) = +1, (R r) x (R F) = R (r x F).
    """
    R = rotation_matrix(src, dst)
    if abs(float(np.linalg.det(R)) - 1.0) > 1e-12:
        raise ValueError("Moment transform requires proper rotation det(R) == +1")
    return _apply_rotation(R, moment)


@dataclass(frozen=True)
class OptimumKinematicsAdapter:
    """Parameterized adapter between OptimumKinematics / CAD exports and ISO 8855 (m, rad).

    Default `axis_matrix_iso_from_ext` is identity (OptimumKinematics configured with
    +X fwd, +Y left, +Z up). Custom CAD frames can pass any proper 3x3 axis mapping
    (det = +1) and origin offset in external length units.
    """

    length_unit: LengthUnit = LengthUnit.MM
    angle_unit: AngleUnit = AngleUnit.DEG
    axis_matrix_iso_from_ext: Tuple[
        Tuple[float, float, float],
        Tuple[float, float, float],
        Tuple[float, float, float],
    ] = (
        (1.0, 0.0, 0.0),
        (0.0, 1.0, 0.0),
        (0.0, 0.0, 1.0),
    )
    origin_offset_ext: Tuple[float, float, float] = (0.0, 0.0, 0.0)

    def __post_init__(self) -> None:
        R = np.asarray(self.axis_matrix_iso_from_ext, dtype=np.float64)
        if R.shape != (3, 3):
            raise ValueError(f"axis_matrix_iso_from_ext must be 3x3, got {R.shape}")
        if not np.allclose(R.T @ R, np.eye(3), atol=1e-12):
            raise ValueError("axis_matrix_iso_from_ext must be orthogonal (R^T R = I)")
        if abs(float(np.linalg.det(R)) - 1.0) > 1e-12:
            raise ValueError("axis_matrix_iso_from_ext must be proper (det(R) = +1)")

    @property
    def _length_scale_to_m(self) -> float:
        return 1e-3 if self.length_unit == LengthUnit.MM else 1.0

    @property
    def _angle_scale_to_rad(self) -> float:
        return math.pi / 180.0 if self.angle_unit == AngleUnit.DEG else 1.0

    def to_iso_point(self, point_ext: ArrayLike) -> NDArray[np.float64]:
        """Convert external CAD/OptimumK point to ISO 8855 meters."""
        R = np.asarray(self.axis_matrix_iso_from_ext, dtype=np.float64)
        offset = np.asarray(self.origin_offset_ext, dtype=np.float64)
        p = (np.asarray(point_ext, dtype=np.float64) - offset) * self._length_scale_to_m
        return _apply_rotation(R, p)

    def from_iso_point(self, point_iso_m: ArrayLike) -> NDArray[np.float64]:
        """Convert ISO 8855 meters point back to external CAD/OptimumK units/frame."""
        R = np.asarray(self.axis_matrix_iso_from_ext, dtype=np.float64)
        offset = np.asarray(self.origin_offset_ext, dtype=np.float64)
        p_ext_scaled = _apply_rotation(R.T, point_iso_m) / self._length_scale_to_m
        return p_ext_scaled + offset

    def to_iso_angle(self, angle_ext: ArrayLike) -> NDArray[np.float64] | float:
        """Convert external angle to radians."""
        scale = self._angle_scale_to_rad
        if np.ndim(angle_ext) == 0:
            return float(angle_ext) * scale
        return np.asarray(angle_ext, dtype=np.float64) * scale

    def from_iso_angle(self, angle_rad: ArrayLike) -> NDArray[np.float64] | float:
        """Convert radians back to external angle units."""
        scale = self._angle_scale_to_rad
        if np.ndim(angle_rad) == 0:
            return float(angle_rad) / scale
        return np.asarray(angle_rad, dtype=np.float64) / scale
