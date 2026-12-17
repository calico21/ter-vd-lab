"""Unit tests for pure 3D coordinate frame transformations."""

from __future__ import annotations

import math

import numpy as np
import pytest

from kinematics_core.frames import (
    AngleUnit,
    FrameId,
    LengthUnit,
    OptimumKinematicsAdapter,
    convert_moment,
    convert_point,
    convert_vector,
    rotation_matrix,
)

FRAMES = [FrameId.ISO_8855, FrameId.GODOT_LOCAL, FrameId.SAE_J670, FrameId.OPTIMUM_K]


@pytest.mark.parametrize("src", FRAMES)
@pytest.mark.parametrize("dst", FRAMES)
def test_rotation_orthogonality_and_proper_determinant(src: FrameId, dst: FrameId) -> None:
    R = rotation_matrix(src, dst)
    assert R.shape == (3, 3)
    assert np.allclose(R.T @ R, np.eye(3), atol=1e-12)
    assert abs(float(np.linalg.det(R)) - 1.0) < 1e-12


@pytest.mark.parametrize("src", FRAMES)
@pytest.mark.parametrize("dst", FRAMES)
def test_round_trip_and_moment_cross_product_consistency(src: FrameId, dst: FrameId) -> None:
    rng = np.random.default_rng(12345)
    r_src = rng.normal(size=(5, 3))
    f_src = rng.normal(size=(5, 3))
    m_src = np.cross(r_src, f_src)

    r_dst = convert_point(r_src, src, dst)
    f_dst = convert_vector(f_src, src, dst)
    m_dst = convert_moment(m_src, src, dst)

    # Round-trip < 1e-12
    assert np.allclose(convert_point(r_dst, dst, src), r_src, atol=1e-12)
    assert np.allclose(convert_vector(f_dst, dst, src), f_src, atol=1e-12)
    assert np.allclose(convert_moment(m_dst, dst, src), m_src, atol=1e-12)

    # Cross-product / moment equivariance: (R r) x (R f) == R (r x f)
    assert np.allclose(np.cross(r_dst, f_dst), m_dst, atol=1e-12)


def test_known_axis_signs_iso_to_godot_and_sae() -> None:
    # ISO: +X fwd (1,0,0), +Y left (0,1,0), +Z up (0,0,1)
    fwd_iso = np.array([1.0, 0.0, 0.0])
    left_iso = np.array([0.0, 1.0, 0.0])
    up_iso = np.array([0.0, 0.0, 1.0])

    # Godot: +X right, +Y up, -Z fwd
    assert np.allclose(convert_vector(fwd_iso, FrameId.ISO_8855, FrameId.GODOT_LOCAL), [0.0, 0.0, -1.0])
    assert np.allclose(convert_vector(left_iso, FrameId.ISO_8855, FrameId.GODOT_LOCAL), [-1.0, 0.0, 0.0])
    assert np.allclose(convert_vector(up_iso, FrameId.ISO_8855, FrameId.GODOT_LOCAL), [0.0, 1.0, 0.0])

    # SAE J670: +X fwd, +Y right, +Z down
    assert np.allclose(convert_vector(fwd_iso, FrameId.ISO_8855, FrameId.SAE_J670), [1.0, 0.0, 0.0])
    assert np.allclose(convert_vector(left_iso, FrameId.ISO_8855, FrameId.SAE_J670), [0.0, -1.0, 0.0])
    assert np.allclose(convert_vector(up_iso, FrameId.ISO_8855, FrameId.SAE_J670), [0.0, 0.0, -1.0])


def test_optimum_kinematics_adapter_round_trip() -> None:
    adapter = OptimumKinematicsAdapter(
        length_unit=LengthUnit.MM,
        angle_unit=AngleUnit.DEG,
        origin_offset_ext=(100.0, 0.0, 50.0),
    )
    p_ext = np.array([250.0, 600.0, 250.0])
    p_iso = adapter.to_iso_point(p_ext)
    assert np.allclose(p_iso, [0.15, 0.60, 0.20], atol=1e-12)
    assert np.allclose(adapter.from_iso_point(p_iso), p_ext, atol=1e-12)

    ang_rad = adapter.to_iso_angle(90.0)
    assert math.isclose(float(ang_rad), math.pi / 2.0, abs_tol=1e-12)
    assert math.isclose(float(adapter.from_iso_angle(ang_rad)), 90.0, abs_tol=1e-12)
