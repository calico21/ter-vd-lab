#!/usr/bin/env python3
"""
Port-Hamiltonian PINN (TeR_PH_PINN) 44-State Dynamics & Unconstrained MLP Baseline.

Canonical Port-Hamiltonian formulation:
  x_dot = [J_total(x) - R_total(x)] grad_H(x) + G(x) u
  y     = G(x)^T grad_H(x)

Structural invariants guaranteed by construction:
  1. J_total(x) = J_phys(x) + E (A_theta(x) - A_theta(x)^T) E^T  => J + J^T == 0
  2. R_total(x) = R_phys(x) + E (L_theta(x) L_theta(x)^T) E^T   => R >= 0 (PSD)
  3. 2x64 tanh neural architecture on physical state invariants z(x).

Includes UnconstrainedMLPResidual2x64 (2x64 tanh black-box control baseline without
skew-symmetry or PSD dissipation constraints) trained under the same TeR26 objective
for controlled out-of-distribution extrapolation & LaSalle stability comparison.

Pure ASCII only.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any, Dict, Optional, Sequence, Tuple

import numpy as np
from scipy.optimize import minimize

from vd_correlation_lab.models.port_hamiltonian.hamiltonian_energy import (
    NX_PH,
    HamiltonianConfig,
    VehicleHamiltonian44,
)


# 10 active handling / drivetrain / suspension-damper subspace indices inside NX = 44:
#   6:vx, 7:vy, 8:vz, 9:wx, 10:wy, 11:wz, 20..23:omega_4, 24..27:alpha_rel_4
PH_SUBSPACE_IDX: Tuple[int, ...] = (6, 7, 8, 9, 10, 11, 20, 21, 22, 23, 24, 25, 26, 27)
D_SUB: int = len(PH_SUBSPACE_IDX)  # 14


def _add_skew(J: np.ndarray, i: int, j: int, val: float) -> None:
    """Safely inject strictly skew-symmetric coupling J[i,j] += val, J[j,i] -= val."""
    if i == j or val == 0.0:
        return
    J[i, j] += val
    J[j, i] -= val


def _extract_features(x: np.ndarray, ham_cfg: HamiltonianConfig) -> np.ndarray:
    """Compute bounded 10-D normalized physical invariant feature vector z(x)."""
    vx = float(x[6])
    vy = float(x[7])
    vz = float(x[8])
    wx = float(x[9])
    wy = float(x[10])
    wz = float(x[11])
    phi = float(x[3])
    thp = float(x[4])
    alpha_mean = float(np.mean(x[24:28]))
    t_exc = float(np.mean(x[32:36]) - ham_cfg.t_amb_c)
    return np.array([
        math.tanh(vx / 20.0),
        math.tanh(vy / 6.0),
        math.tanh(vz / 1.5),
        math.tanh(wx / 1.0),
        math.tanh(wy / 1.0),
        math.tanh(wz / 2.0),
        math.tanh(phi / 0.15),
        math.tanh(thp / 0.15),
        math.tanh(alpha_mean / 0.20),
        math.tanh(t_exc / 60.0),
    ], dtype=np.float64)


class PHNeuralResidual2x64:
    """
    2x64 tanh passive neural residual producing strictly skew-symmetric
    Delta_J_theta(x) and positive semi-definite Delta_R_theta(x) = L_theta L_theta^T
    on the D_SUB = 14 dimensional active dynamic subspace using congruence scaling
    E = M_sub^{-1/2} so modal rates are uniformly bounded [rad/s] across states.
    """

    def __init__(
        self,
        d_in: int = 10,
        hidden: int = 64,
        d_sub: int = D_SUB,
        seed: int = 42,
        subspace_inertia: Optional[np.ndarray] = None,
        scale_j: float = 0.25,
        scale_l: float = 0.25,
    ) -> None:
        self.d_in = int(d_in)
        self.hidden = int(hidden)
        self.d_sub = int(d_sub)
        self.scale_j = float(scale_j)
        self.scale_l = float(scale_l)
        self.n_skew = (self.d_sub * (self.d_sub - 1)) // 2  # 91
        self.n_chol = (self.d_sub * (self.d_sub + 1)) // 2  # 105
        self.d_out = self.n_skew + self.n_chol              # 196

        rng = np.random.default_rng(seed)
        self.w1 = rng.normal(0.0, math.sqrt(1.0 / self.d_in), size=(self.hidden, self.d_in))
        self.b1 = np.zeros(self.hidden, dtype=np.float64)
        self.w2 = rng.normal(0.0, math.sqrt(1.0 / self.hidden), size=(self.hidden, self.hidden))
        self.b2 = np.zeros(self.hidden, dtype=np.float64)
        # Zero-initialized output layer guarantees exact unperturbed physical prior at step 0
        self.w3 = np.zeros((self.d_out, self.hidden), dtype=np.float64)
        self.b3 = np.zeros(self.d_out, dtype=np.float64)

        self._tri_r, self._tri_c = np.tril_indices(self.d_sub)
        self._skew_r, self._skew_c = np.triu_indices(self.d_sub, k=1)

        if subspace_inertia is None:
            m_diag = np.ones(self.d_sub, dtype=np.float64)
        else:
            m_diag = np.maximum(np.asarray(subspace_inertia, dtype=np.float64), 1e-3)
        self.s_sub = 1.0 / np.sqrt(m_diag)

        # Congruence-scaled subspace embedding E in R^{44 x d_sub}
        self.E = np.zeros((NX_PH, self.d_sub), dtype=np.float64)
        for col, row in enumerate(PH_SUBSPACE_IDX):
            self.E[row, col] = float(self.s_sub[col])

    def forward_hidden(self, z: np.ndarray) -> np.ndarray:
        """Compute 64-dim latent representation of the 2x64 tanh MLP (vectorized or single)."""
        h1 = np.tanh(z @ self.w1.T + self.b1)
        h2 = np.tanh(h1 @ self.w2.T + self.b2)
        return h2

    def eval_subspace_operators(
        self,
        z: np.ndarray,
        scale_j: Optional[float] = None,
        scale_l: Optional[float] = None,
    ) -> Tuple[np.ndarray, np.ndarray]:
        """Return strictly skew Delta_J_sub and PSD Delta_R_sub = L @ L.T."""
        sj = self.scale_j if scale_j is None else float(scale_j)
        sl = self.scale_l if scale_l is None else float(scale_l)
        h2 = self.forward_hidden(z)
        out = h2 @ self.w3.T + self.b3
        raw_j = np.tanh(out[:self.n_skew]) * sj
        raw_l = np.tanh(out[self.n_skew:]) * sl

        A = np.zeros((self.d_sub, self.d_sub), dtype=np.float64)
        A[self._skew_r, self._skew_c] = raw_j
        dJ_sub = A - A.T

        L = np.zeros((self.d_sub, self.d_sub), dtype=np.float64)
        L[self._tri_r, self._tri_c] = raw_l
        dR_sub = L @ L.T
        return dJ_sub, dR_sub

    def eval_full_operators(self, z: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        """Embed subspace operators into 44x44 preserving exact skew & PSD."""
        dJ_sub, dR_sub = self.eval_subspace_operators(z)
        dJ = self.E @ dJ_sub @ self.E.T
        dR = self.E @ dR_sub @ self.E.T
        # Exact symmetrization for floating-point rounding invariance
        dJ = 0.5 * (dJ - dJ.T)
        return dJ, dR

    def get_output_flat(self) -> np.ndarray:
        return np.concatenate([self.w3.ravel(), self.b3.ravel()])

    def set_output_flat(self, vec: np.ndarray) -> None:
        n_w = self.d_out * self.hidden
        self.w3 = vec[:n_w].reshape(self.d_out, self.hidden).copy()
        self.b3 = vec[n_w : n_w + self.d_out].copy()


class UnconstrainedMLPResidual2x64:
    """
    Black-box 2x64 tanh residual baseline without Port-Hamiltonian structure.
    Predicts unstructured dx_dot_bb(z, u) directly on PH_SUBSPACE_IDX.
    """

    def __init__(self, d_in: int = 15, hidden: int = 64, d_out: int = D_SUB, seed: int = 42) -> None:
        self.d_in = int(d_in)
        self.hidden = int(hidden)
        self.d_out = int(d_out)
        rng = np.random.default_rng(seed)
        self.w1 = rng.normal(0.0, math.sqrt(1.0 / self.d_in), size=(self.hidden, self.d_in))
        self.b1 = np.zeros(self.hidden, dtype=np.float64)
        self.w2 = rng.normal(0.0, math.sqrt(1.0 / self.hidden), size=(self.hidden, self.hidden))
        self.b2 = np.zeros(self.hidden, dtype=np.float64)
        self.w3 = np.zeros((self.d_out, self.hidden), dtype=np.float64)
        self.b3 = np.zeros(self.d_out, dtype=np.float64)

    def _build_input(self, z: np.ndarray, delta_rad: float, u_wheels_4: np.ndarray) -> np.ndarray:
        u_scaled = np.array([
            math.tanh(delta_rad / 0.35),
            math.tanh(float(u_wheels_4[0]) / 400.0),
            math.tanh(float(u_wheels_4[1]) / 400.0),
            math.tanh(float(u_wheels_4[2]) / 400.0),
            math.tanh(float(u_wheels_4[3]) / 400.0),
        ], dtype=np.float64)
        return np.concatenate([z, u_scaled])

    def forward_hidden(self, feats: np.ndarray) -> np.ndarray:
        h1 = np.tanh(feats @ self.w1.T + self.b1)
        return np.tanh(h1 @ self.w2.T + self.b2)

    def eval_residual(self, z: np.ndarray, delta_rad: float, u_wheels_4: np.ndarray) -> np.ndarray:
        f = self._build_input(z, delta_rad, u_wheels_4)
        h2 = self.forward_hidden(f)
        out = np.zeros(NX_PH, dtype=np.float64)
        dx_sub = 35.0 * np.tanh((h2 @ self.w3.T + self.b3) / 35.0)
        for col, row in enumerate(PH_SUBSPACE_IDX):
            out[row] = float(dx_sub[col])
        return out

    def get_output_flat(self) -> np.ndarray:
        return np.concatenate([self.w3.ravel(), self.b3.ravel()])

    def set_output_flat(self, vec: np.ndarray) -> None:
        n_w = self.d_out * self.hidden
        self.w3 = vec[:n_w].reshape(self.d_out, self.hidden).copy()
        self.b3 = vec[n_w : n_w + self.d_out].copy()


@dataclass
class PortHamiltonianVehicle44:
    """
    44-State Port-Hamiltonian Vehicle Digital Twin (TeR_PH_PINN).

    Port inputs u (len = 8):
      u[0..3]: Wheel drive/brake net torques T_FL..RR [Nm], conjugate to y[0..3] = omega_FL..RR [rad/s]
      u[4..7]: Road contact vertical forces F_road_FL..RR = k_tz * z_road [N], conjugate to dz_u_FL..RR [m/s]
    Steering angle delta_rad acts conservatively inside J_phys(x, delta_rad) so ideal
    geometric steering never creates spurious energy (p^T J(x, delta) p == 0).
    """

    ham: VehicleHamiltonian44
    residual: PHNeuralResidual2x64
    blackbox: Optional[UnconstrainedMLPResidual2x64] = None
    use_neural_residual: bool = True
    use_blackbox_baseline: bool = False
    mu_grip: float = 1.45
    kya_scale: float = 0.85
    cd_a: float = 0.95
    c_damp_corner: float = 1650.0
    tire_damp_z: float = 80.0
    c_alpha_corner: float = 13500.0
    c_kappa_corner: float = 18000.0
    lsd_damping_nm_rads: float = 18.0
    dahl_f_stict_n: float = 28.0
    r_cool_w_per_c: float = 0.08
    air_density: float = 1.225

    @classmethod
    def for_vehicle(cls, vehicle_id: str = "ter27_4wd", **kw: Any) -> "PortHamiltonianVehicle44":
        cfg = HamiltonianConfig.for_vehicle(vehicle_id)
        ham = VehicleHamiltonian44(cfg)
        m_sub = np.array([
            cfg.m_sprung_kg, cfg.m_sprung_kg, cfg.m_sprung_kg,
            cfg.i_xx, cfg.i_yy, cfg.i_zz,
            cfg.i_wheel_kgm2, cfg.i_wheel_kgm2, cfg.i_wheel_kgm2, cfg.i_wheel_kgm2,
            cfg.k_carcass_alpha_nmrad, cfg.k_carcass_alpha_nmrad,
            cfg.k_carcass_alpha_nmrad, cfg.k_carcass_alpha_nmrad,
        ], dtype=np.float64)
        res = PHNeuralResidual2x64(seed=42, subspace_inertia=m_sub)
        bb = UnconstrainedMLPResidual2x64(seed=42)
        if "27" in vehicle_id.lower():
            kw.setdefault("mu_grip", 1.38)
            kw.setdefault("kya_scale", 1.0)
            kw.setdefault("cd_a", 1.42)
        return cls(ham=ham, residual=res, blackbox=bb, **kw)

    def build_G(self) -> np.ndarray:
        """Constant input matrix G in R^{44 x 8} mapping wheel torques + road forces."""
        c = self.ham.cfg
        G = np.zeros((NX_PH, 8), dtype=np.float64)
        inv_iw = 1.0 / max(c.i_wheel_kgm2, 1e-3)
        m_u_4 = (c.m_unsprung_f_kg, c.m_unsprung_f_kg, c.m_unsprung_r_kg, c.m_unsprung_r_kg)
        for i in range(4):
            G[20 + i, i] = inv_iw
            G[16 + i, 4 + i] = 1.0 / max(m_u_4[i], 0.5)
        return G

    def build_J_phys(self, x: np.ndarray, delta_rad: float = 0.0, mu_scale: float = 1.0) -> np.ndarray:
        """Exact skew-symmetric physical interconnection operator J_phys (J + J^T == 0)."""
        c = self.ham.cfg
        J = np.zeros((NX_PH, NX_PH), dtype=np.float64)
        m_s = max(c.m_sprung_kg, 10.0)
        inv_ms = 1.0 / m_s
        inv_ixx = 1.0 / max(c.i_xx, 1.0)
        inv_iyy = 1.0 / max(c.i_yy, 1.0)
        inv_izz = 1.0 / max(c.i_zz, 1.0)
        inv_iw = 1.0 / max(c.i_wheel_kgm2, 1e-3)
        m_u_4 = (c.m_unsprung_f_kg, c.m_unsprung_f_kg, c.m_unsprung_r_kg, c.m_unsprung_r_kg)

        vx = float(x[6])
        wz = float(x[11])
        v_eff = math.sqrt(vx * vx + 4.0)

        # 1. Pose <-> velocity conservative symplectic structure (Z/vz, phi/wx, theta_p/wy, z_u/dz_u)
        _add_skew(J, 2, 8, inv_ms)
        _add_skew(J, 3, 9, inv_ixx)
        _add_skew(J, 4, 10, inv_iyy)
        for i in range(4):
            _add_skew(J, 12 + i, 16 + i, 1.0 / max(m_u_4[i], 0.5))

        # 2. Rigid-body Coriolis gyroscopic coupling dvx/dt = +wz*vy, dvy/dt = -wz*vx
        _add_skew(J, 6, 7, wz * inv_ms)

        # 3. Dahl bristle & roll-pitch-heave geometric exchange (conservative bristle loading)
        x_w = (c.l_f_m, c.l_f_m, -c.l_r_m, -c.l_r_m)
        y_w = (0.5 * c.track_f_m, -0.5 * c.track_f_m, 0.5 * c.track_r_m, -0.5 * c.track_r_m)
        for i in range(4):
            _add_skew(J, 40 + i, 16 + i, 1.0 / max(m_u_4[i], 0.5))
            _add_skew(J, 40 + i, 8, -inv_ms)
            _add_skew(J, 40 + i, 9, -y_w[i] * inv_ixx)
            _add_skew(J, 40 + i, 10, +x_w[i] * inv_iyy)

        # 4. Saturated tire lateral/longitudinal carcass elastic exchange (15% elastic lead,
        #    85% carried by Pacejka-saturated slip dissipation in R_phys)
        mu_eff = max(self.mu_grip * mu_scale, 0.1)
        alp_rms = math.sqrt(float(np.mean(x[24:28] ** 2)) + 1e-6)
        fz_nom_corner = 0.25 * c.mass_kg * c.gravity_ms2
        sat_j = 1.0 / math.hypot(1.0, (self.c_alpha_corner * alp_rms) / max(mu_eff * fz_nom_corner, 25.0))
        c_alpha_eff = 0.15 * self.c_alpha_corner * min(mu_eff / 1.45, 1.5) * sat_j
        c_kappa_eff = 0.15 * self.c_kappa_corner * min(mu_eff / 1.45, 1.5)

        # Transfer between carcass elastic energy (alpha_rel, kappa_rel) & chassis/wheel momenta
        # ISO 8855 signs: +alpha_rel -> +Fy on vy/wz & -Fy*sin(delta) on vx;
        # +kappa_rel -> +Fx on vx & -rw*Fx braking reaction on omega.
        ka_scale = c_alpha_eff / max(c.k_carcass_alpha_nmrad * m_s * v_eff, 1.0)
        kk_scale = c_kappa_eff / max(c.k_carcass_kappa_n * m_s * v_eff, 1.0)
        sd_f = math.sin(delta_rad)
        cd_f = math.cos(delta_rad)
        for i in range(4):
            if i < 2:
                _add_skew(J, 7, 24 + i, +ka_scale * cd_f * v_eff)
                _add_skew(J, 24 + i, 6, +ka_scale * sd_f * v_eff)
                _add_skew(J, 11, 24 + i, +ka_scale * x_w[i] * cd_f * v_eff * (m_s * inv_izz))
            else:
                _add_skew(J, 7, 24 + i, +ka_scale * v_eff)
                _add_skew(J, 11, 24 + i, +ka_scale * x_w[i] * v_eff * (m_s * inv_izz))
            # Wheel spin <-> longitudinal carcass spring <-> chassis vx
            _add_skew(J, 28 + i, 20 + i, +kk_scale * c.r_wheel_m * v_eff * (m_s * inv_iw))
            _add_skew(J, 6, 28 + i, +kk_scale * v_eff)

        return J

    def build_R_phys(self, x: np.ndarray, delta_rad: float = 0.0, mu_scale: float = 1.0) -> np.ndarray:
        """Strictly PSD physical dissipation operator R_phys = sum w_k b_k b_k^T + diag(d >= 0)."""
        c = self.ham.cfg
        R = np.zeros((NX_PH, NX_PH), dtype=np.float64)
        m_s = max(c.m_sprung_kg, 10.0)
        inv_ms = 1.0 / m_s
        inv_ixx = 1.0 / max(c.i_xx, 1.0)
        inv_iyy = 1.0 / max(c.i_yy, 1.0)
        inv_izz = 1.0 / max(c.i_zz, 1.0)
        inv_iw = 1.0 / max(c.i_wheel_kgm2, 1e-3)
        m_u_4 = (c.m_unsprung_f_kg, c.m_unsprung_f_kg, c.m_unsprung_r_kg, c.m_unsprung_r_kg)

        vx = float(x[6])
        vy = float(x[7])
        vz = float(x[8])
        wx = float(x[9])
        wy = float(x[10])
        wz = float(x[11])
        v_abs = math.sqrt(vx * vx + vy * vy + 0.04)
        v_eff = max(v_abs, 2.0)

        # 1. Aerodynamic drag + rolling resistance along vx and small stabilizing lateral viscous floor
        f_aero = 0.5 * self.air_density * self.cd_a * v_abs
        R[6, 6] += (f_aero + 2.5) * (inv_ms ** 2)
        # Small global frame damping guarantees strict ISS dissipation at v -> 0
        R[7, 7] += 180.0 * (inv_ms ** 2)

        # 2. 4-corner suspension nonlinear damping (4-way bump/rebound asymmetry) + tire vertical damping
        x_w = (c.l_f_m, c.l_f_m, -c.l_r_m, -c.l_r_m)
        y_w = (0.5 * c.track_f_m, -0.5 * c.track_f_m, 0.5 * c.track_r_m, -0.5 * c.track_r_m)
        for i in range(4):
            inv_mu = 1.0 / max(m_u_4[i], 0.5)
            v_def = float(x[16 + i]) - (vz + y_w[i] * wx - x_w[i] * wy)
            # Rebound stiffer than bump, smooth positive C-inf weight
            c_asym = self.c_damp_corner * (1.15 - 0.25 * math.tanh(v_def / 0.05))
            b_def = np.zeros(NX_PH, dtype=np.float64)
            b_def[16 + i] = +inv_mu
            b_def[8] = -inv_ms
            b_def[9] = -y_w[i] * inv_ixx
            b_def[10] = +x_w[i] * inv_iyy
            R += c_asym * np.outer(b_def, b_def)
            R[16 + i, 16 + i] += self.tire_damp_z * (inv_mu ** 2)

        # 3. Lateral & longitudinal tire-ground slip dissipation (nonlinear Pacejka saturation with mu)
        mu_eff = max(self.mu_grip * mu_scale, 0.1)
        cd_f = math.cos(delta_rad)
        sd_f = math.sin(delta_rad)
        fz_stat = (
            0.5 * c.mass_kg * c.gravity_ms2 * (c.l_r_m / c.wheelbase_m),
            0.5 * c.mass_kg * c.gravity_ms2 * (c.l_r_m / c.wheelbase_m),
            0.5 * c.mass_kg * c.gravity_ms2 * (c.l_f_m / c.wheelbase_m),
            0.5 * c.mass_kg * c.gravity_ms2 * (c.l_f_m / c.wheelbase_m),
        )
        for i in range(4):
            # Ground-frame lateral slip velocity direction v_slip_y = b_y^T grad_H
            v_hub_y = vy + x_w[i] * wz
            v_slip_y = (-vx * sd_f + v_hub_y * cd_f) if i < 2 else v_hub_y
            ca_i = max(self.c_alpha_corner * min(mu_eff / 1.45, 1.5), 100.0)
            fy_max_i = max(mu_eff * fz_stat[i] * 1.10, 25.0)
            # Smooth Pacejka harmonic saturation: c_alpha/v_eff at small slip, mu*Fz/|v_slip| at saturation
            d_y = 1.0 / math.hypot(v_eff / ca_i, abs(v_slip_y) / fy_max_i)
            b_y = np.zeros(NX_PH, dtype=np.float64)
            if i < 2:
                b_y[6] = -sd_f * inv_ms
                b_y[7] = +cd_f * inv_ms
                b_y[11] = +x_w[i] * cd_f * inv_izz
            else:
                b_y[7] = inv_ms
                b_y[11] = +x_w[i] * inv_izz
            R += d_y * np.outer(b_y, b_y)

            # Ground-frame longitudinal slip dissipation b_x = r_w * omega_i - (vx - y_w * wz)
            v_long_diff = c.r_wheel_m * float(x[20 + i]) - (vx - y_w[i] * wz)
            cx_i = max(self.c_kappa_corner * 0.25 * min(mu_eff / 1.45, 1.5), 100.0)
            fx_max_i = max(mu_eff * fz_stat[i] * 1.10, 25.0)
            d_x = 1.0 / math.hypot(v_eff / cx_i, abs(v_long_diff) / fx_max_i)
            b_x = np.zeros(NX_PH, dtype=np.float64)
            b_x[20 + i] = +c.r_wheel_m * inv_iw
            b_x[6] = -inv_ms
            b_x[11] = +y_w[i] * inv_izz
            R += d_x * np.outer(b_x, b_x)
            R[20 + i, 20 + i] += (0.015 * fz_stat[i] * c.r_wheel_m / max(v_eff, 3.0)) * (inv_iw ** 2)

        # 4. Rear mechanical LSD symmetric differential dissipation between RL and RR
        b_lsd = np.zeros(NX_PH, dtype=np.float64)
        b_lsd[22] = +inv_iw
        b_lsd[23] = -inv_iw
        R += self.lsd_damping_nm_rads * np.outer(b_lsd, b_lsd)

        # 5. Rotational roll/pitch aerodynamic/bush damping floor & yaw damping
        R[9, 9] += 60.0 * (inv_ixx ** 2)
        R[10, 10] += 80.0 * (inv_iyy ** 2)
        R[11, 11] += 40.0 * (inv_izz ** 2)

        # 6. Carcass viscoelastic decay, Dahl hysteresis slip decay, and thermal cooling
        R[24:28, 24:28] += np.eye(4) * (18.0 / max(c.k_carcass_alpha_nmrad, 1.0))
        R[28:32, 28:32] += np.eye(4) * (24.0 / max(c.k_carcass_kappa_n, 1.0))
        for i in range(4):
            v_def = float(x[16 + i]) - (vz + y_w[i] * wx - x_w[i] * wy)
            v_dahl_sat = 0.25 * math.tanh(math.sqrt(v_def * v_def + 1e-6) / 0.25)
            rate_dahl = (v_dahl_sat / max(self.dahl_f_stict_n, 1.0)) + 2.0 / max(c.dahl_sigma0_nm, 1.0)
            R[40 + i, 40 + i] += rate_dahl
            R[32 + i, 32 + i] += self.r_cool_w_per_c / max(c.c_th_surf_jk ** 2, 1.0)
            R[36 + i, 36 + i] += (0.25 * self.r_cool_w_per_c) / max(c.c_th_bulk_jk ** 2, 1.0)

        return R

    def evaluate_operators(
        self,
        x: np.ndarray,
        delta_rad: float = 0.0,
        mu_scale: float = 1.0,
    ) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        """Return (J_total, R_total, G, grad_H) at state x."""
        J_phys = self.build_J_phys(x, delta_rad=delta_rad, mu_scale=mu_scale)
        R_phys = self.build_R_phys(x, delta_rad=delta_rad, mu_scale=mu_scale)
        if self.use_neural_residual:
            z = _extract_features(x, self.ham.cfg)
            dJ, dR = self.residual.eval_full_operators(z)
            J_tot = J_phys + dJ
            R_tot = R_phys + dR
        else:
            J_tot = J_phys
            R_tot = R_phys
        G = self.build_G()
        grad_h = self.ham.eval_grad_H(x)
        return J_tot, R_tot, G, grad_h

    def rhs(
        self,
        x: np.ndarray,
        u: np.ndarray,
        delta_rad: float = 0.0,
        mu_scale: float = 1.0,
    ) -> Tuple[np.ndarray, Dict[str, Any]]:
        """Evaluate x_dot and return full operator bundle for exact certification."""
        J_tot, R_tot, G, grad_h = self.evaluate_operators(x, delta_rad=delta_rad, mu_scale=mu_scale)
        y_port = G.T @ grad_h
        x_dot = (J_tot - R_tot) @ grad_h + G @ u
        if self.use_blackbox_baseline and self.blackbox is not None:
            z = _extract_features(x, self.ham.cfg)
            x_dot = x_dot + self.blackbox.eval_residual(z, delta_rad, u[:4])

        # Analytical rate of change dH/dt = grad_H^T x_dot and predicted power y^T u
        h_dot_exact = float(grad_h @ x_dot)
        power_in = float(y_port @ u)
        dissipation = float(grad_h @ (R_tot @ grad_h))
        return x_dot, {
            "J_total": J_tot,
            "R_total": R_tot,
            "G": G,
            "grad_H": grad_h,
            "y_port": y_port,
            "x_dot": x_dot,
            "H_dot": h_dot_exact,
            "power_in": power_in,
            "dissipation": dissipation,
        }

    def step(
        self,
        x: np.ndarray,
        u: np.ndarray,
        dt: float = 0.01,
        delta_rad: float = 0.0,
        mu_scale: float = 1.0,
        rk4_substeps: int = 6,
    ) -> Tuple[np.ndarray, Dict[str, Any]]:
        """Advance state by dt via RK4 and return (x_next, step_info)."""
        h = float(dt) / float(max(rk4_substeps, 1))
        xc = np.asarray(x, dtype=np.float64).copy()
        uv = np.asarray(u, dtype=np.float64).ravel()
        h0 = self.ham.eval_H(xc)
        for _ in range(max(rk4_substeps, 1)):
            k1, _ = self.rhs(xc, uv, delta_rad=delta_rad, mu_scale=mu_scale)
            k2, _ = self.rhs(xc + 0.5 * h * k1, uv, delta_rad=delta_rad, mu_scale=mu_scale)
            k3, _ = self.rhs(xc + 0.5 * h * k2, uv, delta_rad=delta_rad, mu_scale=mu_scale)
            k4, _ = self.rhs(xc + h * k3, uv, delta_rad=delta_rad, mu_scale=mu_scale)
            xc = xc + (h / 6.0) * (k1 + 2.0 * k2 + 2.0 * k3 + k4)

        _, info = self.rhs(xc, uv, delta_rad=delta_rad, mu_scale=mu_scale)
        h1 = self.ham.eval_H(xc)
        info["H_val"] = float(h1)
        info["H_prev"] = float(h0)
        info["H_dot_num"] = float((h1 - h0) / float(dt))
        info["dt"] = float(dt)
        return xc, info

    def fit_residuals_to_calibration(
        self,
        x_samples: np.ndarray,
        u_samples: np.ndarray,
        delta_samples: np.ndarray,
        dx_target: np.ndarray,
        mu_scale: float = 1.0,
        reg_ph: float = 1e-3,
        reg_bb: float = 1e-4,
        maxiter: int = 120,
    ) -> Dict[str, Any]:
        """
        Train both PHNeuralResidual2x64 (output layer weights preserving exact
        J^T=-J and R>=0) and UnconstrainedMLPResidual2x64 (black-box baseline)
        on the same calibration state-derivative residual targets.
        """
        n = len(x_samples)
        # Precompute physical drift features, grad_H_sub, and residual targets on PH_SUBSPACE_IDX
        idx_sub = list(PH_SUBSPACE_IDX)
        feats_ph = np.zeros((n, self.residual.d_in), dtype=np.float64)
        p_sub = np.zeros((n, D_SUB), dtype=np.float64)
        res_tgt = np.zeros((n, D_SUB), dtype=np.float64)
        feats_bb = np.zeros((n, 15), dtype=np.float64) if self.blackbox is not None else None

        was_nr = self.use_neural_residual
        was_bb = self.use_blackbox_baseline
        self.use_neural_residual = False
        self.use_blackbox_baseline = False
        for k in range(n):
            xk = x_samples[k]
            uk = u_samples[k]
            dk = float(delta_samples[k])
            xd_phys, info_k = self.rhs(xk, uk, delta_rad=dk, mu_scale=mu_scale)
            zk = _extract_features(xk, self.ham.cfg)
            feats_ph[k] = zk
            p_sub[k] = info_k["grad_H"][idx_sub]
            res_tgt[k] = dx_target[k, idx_sub] - xd_phys[idx_sub]
            if feats_bb is not None and self.blackbox is not None:
                feats_bb[k] = self.blackbox._build_input(zk, dk, uk[:4])
        self.use_neural_residual = was_nr
        self.use_blackbox_baseline = was_bb

        h2_ph = self.residual.forward_hidden(feats_ph)  # (N, 64)
        n_w_ph = self.residual.d_out * self.residual.hidden
        tri_r, tri_c = self.residual._tri_r, self.residual._tri_c
        sk_r, sk_c = self.residual._skew_r, self.residual._skew_c
        s_sub = self.residual.s_sub
        p_norm = p_sub * s_sub[None, :]
        sj = self.residual.scale_j
        sl = self.residual.scale_l
        n_skew = self.residual.n_skew
        inv_nd = 1.0 / float(n * D_SUB)

        # Optimize PHNeuralResidual2x64 with L-BFGS-B + exact analytical gradient
        def _ph_loss_and_grad(wflat: np.ndarray) -> Tuple[float, np.ndarray]:
            w3 = wflat[:n_w_ph].reshape(self.residual.d_out, self.residual.hidden)
            b3 = wflat[n_w_ph:]
            out = h2_ph @ w3.T + b3
            th_j = np.tanh(out[:, :n_skew])
            th_l = np.tanh(out[:, n_skew:])
            rj = th_j * sj
            rl = th_l * sl

            A = np.zeros((n, D_SUB, D_SUB), dtype=np.float64)
            A[:, sk_r, sk_c] = rj
            dJ = A - np.transpose(A, (0, 2, 1))
            L = np.zeros((n, D_SUB, D_SUB), dtype=np.float64)
            L[:, tri_r, tri_c] = rl
            q_vec = np.einsum("nji,nj->ni", L, p_norm)   # L^T p_norm
            dR_p = np.einsum("nij,nj->ni", L, q_vec)     # (L L^T) p_norm
            dJ_p = np.einsum("nij,nj->ni", dJ, p_norm)
            pred = (dJ_p - dR_p) * s_sub[None, :]
            diff = pred - res_tgt
            loss = float(np.mean(diff * diff) + reg_ph * np.mean(wflat * wflat))

            g_sub = (2.0 * inv_nd) * diff * s_sub[None, :]  # dL / d((dJ - dR) p_norm)
            # Gradients wrt skew entries A[:, sk_r, sk_c]
            d_rj = g_sub[:, sk_r] * p_norm[:, sk_c] - g_sub[:, sk_c] * p_norm[:, sk_r]
            # Gradients wrt Cholesky L[:, tri_r, tri_c] of -g_sub^T L q_vec
            r_vec = np.einsum("nji,nj->ni", L, g_sub)    # L^T g_sub
            d_rl = -(g_sub[:, tri_r] * q_vec[:, tri_c] + p_norm[:, tri_r] * r_vec[:, tri_c])

            d_out = np.empty_like(out)
            d_out[:, :n_skew] = d_rj * sj * (1.0 - th_j * th_j)
            d_out[:, n_skew:] = d_rl * sl * (1.0 - th_l * th_l)

            grad_w3 = d_out.T @ h2_ph
            grad_b3 = np.sum(d_out, axis=0)
            grad_flat = np.concatenate([grad_w3.ravel(), grad_b3]) + (2.0 * reg_ph / float(len(wflat))) * wflat
            return loss, grad_flat

        w0_ph = self.residual.get_output_flat()
        loss_ph_0, _ = _ph_loss_and_grad(w0_ph)
        res_ph = minimize(_ph_loss_and_grad, w0_ph, jac=True, method="L-BFGS-B", options={"maxiter": maxiter})
        self.residual.set_output_flat(res_ph.x)

        bb_info: Dict[str, float] = {}
        if self.blackbox is not None and feats_bb is not None:
            # Closed-form Ridge regression on the 2x64 tanh hidden representation (exact global min for linear head)
            h2_bb = self.blackbox.forward_hidden(feats_bb)  # (N, 64)
            H_aug = np.hstack([h2_bb, np.ones((n, 1), dtype=np.float64)])  # (N, 65)
            reg_mat = n * reg_bb * np.eye(H_aug.shape[1], dtype=np.float64)
            reg_mat[-1, -1] = 1e-8
            W_aug = np.linalg.solve(H_aug.T @ H_aug + reg_mat, H_aug.T @ res_tgt)  # (65, D_SUB)
            self.blackbox.w3 = W_aug[:-1, :].T.copy()
            self.blackbox.b3 = W_aug[-1, :].copy()
            bb_err = H_aug @ W_aug - res_tgt
            bb_info = {
                "bb_mse_before": float(np.mean(res_tgt * res_tgt)),
                "bb_mse_after": float(np.mean(bb_err * bb_err)),
            }

        return {
            "ph_mse_before": float(loss_ph_0),
            "ph_mse_after": float(res_ph.fun),
            "ph_nit": int(res_ph.nit),
            **bb_info,
        }
