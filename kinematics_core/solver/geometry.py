"""Pure NumPy 3D SE(3) geometry primitives and exact circle-sphere intersection."""

from __future__ import annotations

import math
from typing import Tuple

import numpy as np
from numpy.typing import NDArray


def normalize(v: NDArray[np.float64]) -> NDArray[np.float64]:
    n = float(np.linalg.norm(v))
    if n < 1e-15:
        return np.zeros(3, dtype=np.float64)
    return v / n


def skew(v: NDArray[np.float64]) -> NDArray[np.float64]:
    """3x3 skew-symmetric matrix [v]_x such that [v]_x @ w == cross(v, w)."""
    return np.array(
        [
            [0.0, -float(v[2]), float(v[1])],
            [float(v[2]), 0.0, -float(v[0])],
            [-float(v[1]), float(v[0]), 0.0],
        ],
        dtype=np.float64,
    )


def so3_exp(theta: NDArray[np.float64]) -> NDArray[np.float64]:
    """Exponential map so(3) -> SO(3) via Rodrigues formula."""
    ang = float(np.linalg.norm(theta))
    if ang < 1e-12:
        K = skew(theta)
        return np.eye(3, dtype=np.float64) + K + 0.5 * (K @ K)
    axis = theta / ang
    K = skew(axis)
    return np.eye(3, dtype=np.float64) + math.sin(ang) * K + (1.0 - math.cos(ang)) * (K @ K)


def rot_point_axis(
    p: NDArray[np.float64],
    origin: NDArray[np.float64],
    axis: NDArray[np.float64],
    angle: float,
) -> NDArray[np.float64]:
    """Rotate point p around line (origin, unit axis) by angle (rad)."""
    R = so3_exp(axis * angle)
    return origin + R @ (p - origin)


def solve_circle_sphere(
    p0: NDArray[np.float64],
    origin: NDArray[np.float64],
    axis: NDArray[np.float64],
    target: NDArray[np.float64],
    target_dist: float,
    theta_ref: float = 0.0,
) -> Tuple[float, NDArray[np.float64], float]:
    """Exact closed-form intersection of circle (p0 around (origin, axis)) and sphere (target, target_dist).

    Raises ValueError if the circle and sphere do not intersect (discriminant < 0).
    """
    u_ax = normalize(axis)
    r0 = p0 - origin
    d = target - origin
    r_par = float(np.dot(r0, u_ax)) * u_ax
    r_perp = r0 - r_par
    w = np.cross(u_ax, r_perp)

    delta_par = r_par - d
    A = 2.0 * float(np.dot(delta_par, r_perp))
    B = 2.0 * float(np.dot(delta_par, w))
    C = target_dist * target_dist - float(np.dot(delta_par, delta_par)) - float(np.dot(r_perp, r_perp))

    R_ab = math.hypot(A, B)
    if R_ab < 1e-15:
        pt = rot_point_axis(p0, origin, u_ax, theta_ref)
        err = abs(float(np.linalg.norm(pt - target)) - target_dist)
        return theta_ref, pt, err

    ratio = C / R_ab
    if abs(ratio) > 1.0 + 1e-7:
        raise ValueError(
            f"Circle-sphere intersection unreachable: |C|/R_ab = {abs(ratio):.6f} > 1.0"
        )
    ratio = max(-1.0, min(1.0, ratio))
    phi = math.atan2(B, A)
    acos_val = math.acos(ratio)

    def _nearest(cand: float, ref: float) -> float:
        return ref + ((cand - ref + math.pi) % (2.0 * math.pi) - math.pi)

    c1 = _nearest(phi + acos_val, theta_ref)
    c2 = _nearest(phi - acos_val, theta_ref)
    th = c1 if abs(c1 - theta_ref) <= abs(c2 - theta_ref) else c2

    pt = rot_point_axis(p0, origin, u_ax, th)
    for _ in range(4):
        diff = pt - target
        dist = float(np.linalg.norm(diff))
        err = dist - target_dist
        if abs(err) < 1e-15:
            break
        vel = np.cross(u_ax, pt - origin)
        derr = float(np.dot(diff, vel)) / max(dist, 1e-15)
        if abs(derr) < 1e-15:
            break
        th -= err / derr
        pt = rot_point_axis(p0, origin, u_ax, th)

    err_final = abs(float(np.linalg.norm(pt - target)) - target_dist)
    return th, pt, err_final
