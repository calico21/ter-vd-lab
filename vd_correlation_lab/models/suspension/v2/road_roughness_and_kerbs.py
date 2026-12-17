#!/usr/bin/env python3
"""
Pillar 4: Reproducible ISO 8608 Road Roughness (Class A & Class B) + Smooth C-infinity
Autocross Kerbs + Contact Patch Load Variation (CPLV) & Grip Loss Metrics.

ISO 8608 spectral law:
  G_d(n) = G_d(n_0) * (n / n_0)^(-w), n_0 = 0.1 cycles/m, w = 2.0
  - Class A (smooth circuit): G_d(n_0) = 16e-6 m^3
  - Class B (technical / airfield FSG track): G_d(n_0) = 64e-6 m^3 (4x PSD power, 2x RMS amplitude)

Pure ASCII. Strict C-infinity analytical spatial representation z_road(s) usable in
both NumPy and CasADi SX/MX.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any, Dict, Optional, Tuple

import casadi as ca
import numpy as np

from vd_correlation_lab.models.differentiable_casadi.smooth_ops import is_casadi


ISO_CLASS_GD_N0: Dict[str, float] = {
    "A": 16.0e-6,
    "B": 64.0e-6,
    "C": 256.0e-6,
}


class ISO8608RoadProfile:
    """
    Deterministic, seed-reproducible ISO 8608 coherent dual-track road elevation profile.

    Represented as a finite cosine Fourier superposition across spatial frequencies
    n in [n_min, n_max] cycles/m so z_road(s) is C-infinity smooth in traveled distance s.
    """

    def __init__(
        self,
        road_class: str = "B",
        seed: int = 2027,
        n_harmonics: int = 80,
        n_min_cpm: float = 0.02,
        n_max_cpm: float = 4.0,
        w_exponent: float = 2.0,
        gd_n0_override: Optional[float] = None,
    ) -> None:
        cls_key = str(road_class).strip().upper()
        if cls_key not in ISO_CLASS_GD_N0 and gd_n0_override is None:
            raise ValueError(f"Unknown ISO 8608 road class '{road_class}'. Choose A, B, or C.")
        self.road_class = cls_key
        self.seed = int(seed)
        self.n_harmonics = int(n_harmonics)
        self.n_0 = 0.1
        self.w = float(w_exponent)
        self.gd_n0 = float(gd_n0_override if gd_n0_override is not None else ISO_CLASS_GD_N0[cls_key])

        rng = np.random.default_rng(self.seed)
        # Log-spaced spatial frequencies for uniform decade resolution
        n_edges = np.geomspace(n_min_cpm, n_max_cpm, self.n_harmonics + 1)
        self.n_freqs = 0.5 * (n_edges[:-1] + n_edges[1:])
        self.dn = np.diff(n_edges)
        self.omega_s = 2.0 * math.pi * self.n_freqs

        # One-sided displacement PSD G_d(n) = G_d(n0) * (n / n0)^(-w)
        self.psd = self.gd_n0 * (self.n_freqs / self.n_0) ** (-self.w)
        self.amps = np.sqrt(2.0 * self.psd * self.dn)

        # Left and right track phases: low-frequency common heave + higher-frequency roll decorrelation
        phi_common = rng.uniform(0.0, 2.0 * math.pi, size=self.n_harmonics)
        # Coherence decays with spatial frequency n * track_width
        coherence = np.exp(-0.5 * (self.n_freqs / 0.65) ** 2)
        phi_diff = rng.uniform(-math.pi, math.pi, size=self.n_harmonics)
        self.phi_left = phi_common
        self.phi_right = phi_common + (1.0 - coherence) * phi_diff

    def eval_track(self, s_m: Any, is_right: bool = False) -> Any:
        """Evaluate road vertical elevation z_road [m] at station s_m [m]."""
        phases = self.phi_right if is_right else self.phi_left
        if is_casadi(s_m):
            z = 0.0
            for k in range(self.n_harmonics):
                z = z + float(self.amps[k]) * ca.cos(float(self.omega_s[k]) * s_m + float(phases[k]))
            return z
        s_arr = np.asarray(s_m, dtype=np.float64)
        scalar = s_arr.ndim == 0
        s_vec = np.atleast_1d(s_arr)[:, None]
        z_vec = np.sum(self.amps[None, :] * np.cos(s_vec * self.omega_s[None, :] + phases[None, :]), axis=1)
        return float(z_vec[0]) if scalar else z_vec

    def eval_4_corners(self, s_front_m: Any, wheelbase_m: float = 1.540) -> Tuple[Any, Any, Any, Any]:
        """Evaluate wheelbase-filtered road elevations [FL, FR, RL, RR] at front axle station s_front_m."""
        s_rear = s_front_m - wheelbase_m
        z_fl = self.eval_track(s_front_m, is_right=False)
        z_fr = self.eval_track(s_front_m, is_right=True)
        z_rl = self.eval_track(s_rear, is_right=False)
        z_rr = self.eval_track(s_rear, is_right=True)
        return z_fl, z_fr, z_rl, z_rr

    def theoretical_rms_m(self) -> float:
        """Theoretical RMS displacement from Parseval sum sqrt(0.5 * sum(A_k^2))."""
        return float(math.sqrt(0.5 * float(np.sum(self.amps ** 2))))


class SmoothKerbProfile:
    """
    Smooth C-infinity Autocross kerb profile with periodic apex ripples
    for realistic bump/ride-height and CPLV testing.
    """

    def __init__(
        self,
        center_s_m: float = 18.0,
        half_length_m: float = 3.0,
        base_height_m: float = 0.018,
        ripple_amp_m: float = 0.007,
        ripple_wavelength_m: float = 0.45,
        side: str = "left",
    ) -> None:
        self.center_s_m = float(center_s_m)
        self.half_length_m = float(half_length_m)
        self.base_height_m = float(base_height_m)
        self.ripple_amp_m = float(ripple_amp_m)
        self.ripple_wavelength_m = float(ripple_wavelength_m)
        self.side = str(side).lower()

    def eval_height(self, s_m: Any) -> Any:
        """Smooth C-infinity envelope * (base_height + ripple) with peak ~25 mm."""
        u = (s_m - self.center_s_m) / max(self.half_length_m, 0.2)
        if is_casadi(s_m):
            env = ca.exp(-u * u * u * u)
            ripple = 0.5 * (1.0 + ca.cos(2.0 * math.pi * (s_m - self.center_s_m) / self.ripple_wavelength_m))
        else:
            u_arr = np.asarray(u, dtype=np.float64)
            env = np.exp(-u_arr ** 4)
            ripple = 0.5 * (1.0 + np.cos(2.0 * math.pi * (np.asarray(s_m, dtype=np.float64) - self.center_s_m) / self.ripple_wavelength_m))
        return env * (self.base_height_m + self.ripple_amp_m * ripple)


def compute_cplv(fz_history_n: np.ndarray) -> float:
    """
    Compute Contact Patch Load Variation:
      CPLV = std(Fz) / mean(Fz)
    Accepts 1D (N,) or 2D (N, 4) vertical load arrays.
    """
    fz = np.asarray(fz_history_n, dtype=np.float64)
    if fz.ndim == 2:
        vals = [compute_cplv(fz[:, j]) for j in range(fz.shape[1])]
        return float(np.mean(vals))
    mean_fz = float(np.mean(fz))
    if mean_fz <= 1e-6:
        return 1.0
    return float(np.std(fz) / mean_fz)


def effective_grip_loss_from_cplv(cplv: float, load_sensitivity_curv: float = 0.22) -> float:
    """
    Estimate fractional lateral grip loss caused by vertical load fluctuation
    due to concave tire load sensitivity F_y_max(Fz) (d^2 F_y / dFz^2 < 0):
      delta_mu / mu ~ load_sensitivity_curv * CPLV^2 + micro_lift_penalty
    Returns fractional grip loss in [0.0, 0.35].
    """
    c = float(max(cplv, 0.0))
    return float(min(0.35, load_sensitivity_curv * (c * c) + 0.08 * max(c - 0.15, 0.0)))
