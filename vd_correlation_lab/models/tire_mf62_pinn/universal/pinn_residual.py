"""
Layer 4: Physics-Constrained 2x64 Dimensionless Residual PINN + UniversalHybridTire.

Unifies all 4 layers:
  - Layer 1: Buckingham-Pi dimensionless normalization + full Pacejka MF 6.2
  - Layer 2: Identifiable 2-state thermodynamics (T_s flash, T_b bulk, P_hot)
  - Layer 3: Transient carcass relaxation + centrifugal/deflected footprint geometry
  - Layer 4: 2x64 tanh residual PINN with 4 physics constraints + 6-scalar lambda_track

Supports NumPy, CasADi SX/MX, and PyTorch training. Pure ASCII only.
"""

from __future__ import annotations

import json
import math
import sys
from pathlib import Path
from typing import Any, Dict, Optional, Tuple, Union

_REPO_ROOT = Path(__file__).resolve().parents[4]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

import casadi as ca
import numpy as np

from vd_correlation_lab.models.differentiable_casadi.smooth_ops import is_casadi
from vd_correlation_lab.models.tire_mf62_pinn.universal.core_physics import (
    UniversalCorePhysics,
    _exp,
    _sclip,
    _spos,
    _sqrt,
    _tan,
    _tanh,
)
from vd_correlation_lab.models.tire_mf62_pinn.universal.domain_adaptation import (
    TrackAdaptationHead,
)
from vd_correlation_lab.models.tire_mf62_pinn.universal.thermodynamics import (
    ThermoParams,
    TwoStateThermodynamics,
)

CONFIGS_DIR = Path(__file__).resolve().parent / "configs"


class TireConfig:
    """Loader and container for universal tire JSON configurations."""

    def __init__(self, data: Dict[str, Any], path: Optional[Path] = None) -> None:
        self.data = data
        self.path = path
        self.tire_id: str = str(data.get("tire_id", "unknown"))
        self.compound: str = str(data.get("compound", "R20"))

    @classmethod
    def from_json(cls, path: Union[str, Path]) -> "TireConfig":
        p = Path(path)
        if not p.exists():
            candidate = CONFIGS_DIR / str(path)
            if candidate.exists():
                p = candidate
        data = json.loads(p.read_text(encoding="utf-8"))
        return cls(data=data, path=p)

    @classmethod
    def for_compound(cls, compound: str = "R20") -> "TireConfig":
        key = str(compound).strip().lower()
        mapping = {
            "r20": "hoosier_16x75_10_r20.json",
            "hoosier_16x75_10_r20": "hoosier_16x75_10_r20.json",
            "r25b": "hoosier_16x75_10_r25b.json",
            "hoosier_16x75_10_r25b": "hoosier_16x75_10_r25b.json",
            "generic_13in_fsae": "generic_13in_fsae.json",
            "fsae_13in_slick": "generic_13in_fsae.json",
        }
        fname = mapping.get(key, f"{key}.json")
        return cls.from_json(CONFIGS_DIR / fname)


class PINN2x64Residual:
    """
    6 -> 64 -> 64 -> 3 Tanh Residual PINN operating on Buckingham-Pi dimensionless
    inputs [kappa_tilde, alpha_tilde, dfz, dpi, gamma_scaled, T_s_tilde].
    """

    def __init__(self, weights_dict: Optional[Dict[str, Any]] = None) -> None:
        if weights_dict is None:
            # Zero-initialized fallback before training
            self.x_mean = np.zeros(6, dtype=np.float64)
            self.x_std = np.ones(6, dtype=np.float64)
            self.w1 = np.zeros((64, 6), dtype=np.float64)
            self.b1 = np.zeros(64, dtype=np.float64)
            self.w2 = np.zeros((64, 64), dtype=np.float64)
            self.b2 = np.zeros(64, dtype=np.float64)
            self.w3 = np.zeros((3, 64), dtype=np.float64)
            self.b3 = np.zeros(3, dtype=np.float64)
            self.clip_fx_mu = 0.22
            self.clip_fy_mu = 0.10
            self.clip_mz_norm = 0.12
            self.slip_gate_scale = 0.03
            self.gamma_scale_rad = 0.08
            self.enabled = False
        else:
            norm = weights_dict["normalization"]
            w = weights_dict["weights"]
            gates = weights_dict.get("physics_gates", {})
            self.x_mean = np.asarray(norm["x_mean"], dtype=np.float64)
            self.x_std = np.asarray(norm["x_std"], dtype=np.float64)
            self.w1 = np.asarray(w["w1"], dtype=np.float64)
            self.b1 = np.asarray(w["b1"], dtype=np.float64)
            self.w2 = np.asarray(w["w2"], dtype=np.float64)
            self.b2 = np.asarray(w["b2"], dtype=np.float64)
            self.w3 = np.asarray(w["w3"], dtype=np.float64)
            self.b3 = np.asarray(w["b3"], dtype=np.float64)
            self.clip_fx_mu = float(gates.get("clip_fx_mu", 0.22))
            self.clip_fy_mu = float(gates.get("clip_fy_mu", 0.10))
            self.clip_mz_norm = float(gates.get("clip_mz_norm", 0.12))
            self.slip_gate_scale = float(gates.get("slip_gate_scale", 0.03))
            self.gamma_scale_rad = float(gates.get("gamma_scale_rad", 0.08))
            self.enabled = True

    @classmethod
    def from_json(cls, path: Path) -> "PINN2x64Residual":
        return cls(json.loads(Path(path).read_text(encoding="utf-8")))

    def evaluate(
        self,
        kappa_tilde: Any,
        alpha_tilde: Any,
        dfz: Any,
        dpi: Any,
        gamma: Any,
        t_s_tilde: Any,
        fz_n: Any,
        mu_x: Any,
        mu_y: Any,
        r0_m: float,
        fz_gate: Any,
    ) -> Tuple[Any, Any, Any]:
        """
        Evaluate physics-gated residual (dFx [N], dFy [N], dMz [Nm]) in NumPy or CasADi SX.
        Guarantees exact zero output at Fz = 0 and at zero slip + zero camber.
        """
        if not self.enabled:
            if is_casadi(kappa_tilde):
                z = 0.0 * kappa_tilde
                return z, z, z
            z = np.zeros_like(np.asarray(kappa_tilde, dtype=np.float64))
            return z, z, z

        gamma_sc = gamma / self.gamma_scale_rad
        slip_sq = kappa_tilde * kappa_tilde + alpha_tilde * alpha_tilde
        slip_gate = 1.0 - _exp(-slip_sq / self.slip_gate_scale)
        slip_mag = _sqrt(slip_sq + 1e-6)
        high_slip_gate = 1.0 / (1.0 + _exp(_sclip((slip_mag - 2.8) / 0.4, -30.0, 30.0, eps=1e-2)))

        if is_casadi(kappa_tilde):
            x_raw = ca.vertcat(kappa_tilde, alpha_tilde, dfz, dpi, gamma_sc, t_s_tilde)
            x_norm = 6.0 * ca.tanh(((x_raw - ca.DM(self.x_mean)) / ca.DM(self.x_std)) / 6.0)
            h1 = ca.tanh(ca.mtimes(ca.DM(self.w1), x_norm) + ca.DM(self.b1))
            h2 = ca.tanh(ca.mtimes(ca.DM(self.w2), h1) + ca.DM(self.b2))
            raw = ca.mtimes(ca.DM(self.w3), h2) + ca.DM(self.b3)
            r0_out, r1_out, r2_out = raw[0], raw[1], raw[2]
        else:
            kt, at, dfz_a, dpi_a, gsc, tst, fzg, fz_a, mux_a, muy_a = np.broadcast_arrays(
                np.asarray(kappa_tilde, dtype=np.float64),
                np.asarray(alpha_tilde, dtype=np.float64),
                np.asarray(dfz, dtype=np.float64),
                np.asarray(dpi, dtype=np.float64),
                np.asarray(gamma_sc, dtype=np.float64),
                np.asarray(t_s_tilde, dtype=np.float64),
                np.asarray(fz_gate, dtype=np.float64),
                np.asarray(fz_n, dtype=np.float64),
                np.asarray(mu_x, dtype=np.float64),
                np.asarray(mu_y, dtype=np.float64),
            )
            shape = kt.shape
            x_mat = np.column_stack(
                [
                    kt.reshape(-1),
                    at.reshape(-1),
                    dfz_a.reshape(-1),
                    dpi_a.reshape(-1),
                    gsc.reshape(-1),
                    tst.reshape(-1),
                ]
            )
            x_norm = 6.0 * np.tanh(((x_mat - self.x_mean) / self.x_std) / 6.0)
            h1 = np.tanh(x_norm @ self.w1.T + self.b1)
            h2 = np.tanh(h1 @ self.w2.T + self.b2)
            raw = h2 @ self.w3.T + self.b3
            r0_out = raw[:, 0].reshape(shape)
            r1_out = raw[:, 1].reshape(shape)
            r2_out = raw[:, 2].reshape(shape)

        fz_pos = _spos(fz_n, eps=0.5)
        scale_gate = fz_gate * slip_gate * high_slip_gate
        d_fx = scale_gate * fz_pos * mu_x * self.clip_fx_mu * _tanh(r0_out / self.clip_fx_mu)
        d_fy = scale_gate * fz_pos * mu_y * self.clip_fy_mu * _tanh(r1_out / self.clip_fy_mu)
        d_mz = scale_gate * fz_pos * r0_m * self.clip_mz_norm * _tanh(r2_out / self.clip_mz_norm)
        return d_fx, d_fy, d_mz


class UniversalHybridTire:
    """
    Complete 4-layer Universal Hybrid Tire Model (C-infinity smooth, vehicle-agnostic).
    """

    def __init__(
        self,
        config: Union[TireConfig, str, Path],
        adaptation: Optional[TrackAdaptationHead] = None,
        weights_path: Optional[Path] = None,
        use_pinn: bool = True,
    ) -> None:
        if isinstance(config, (str, Path)):
            p = Path(config)
            if p.suffix == ".json" or p.exists():
                self.config = TireConfig.from_json(p)
            else:
                self.config = TireConfig.for_compound(str(config))
        else:
            self.config = config

        self.core = UniversalCorePhysics(self.config.data)
        self.thermo = TwoStateThermodynamics(
            ThermoParams.from_dict(self.config.data["thermodynamics"]),
            p0_pa=self.core.p0_pa,
            fz0_n=self.core.fz0,
        )
        if adaptation is not None:
            self.adaptation = adaptation
        else:
            self.adaptation = TrackAdaptationHead.from_dict(
                self.config.data.get("track_adaptation_default", {})
            )

        self.use_pinn = bool(use_pinn)
        if weights_path is None:
            comp_key = "r25b" if "r25b" in self.config.tire_id.lower() else "r20"
            candidate = CONFIGS_DIR / f"pinn_2x64_weights_{comp_key}.json"
            if candidate.exists():
                weights_path = candidate
        if self.use_pinn and weights_path is not None and Path(weights_path).exists():
            self.pinn = PINN2x64Residual.from_json(Path(weights_path))
        else:
            self.pinn = PINN2x64Residual(None)

    def evaluate(
        self,
        kappa: Any,
        alpha: Any,
        fz_n: Any,
        gamma: Any = 0.0,
        p_hot_pa: Any | None = None,
        t_s_c: Any | None = None,
        t_b_c: Any | None = None,
        v_cx_ms: Any = 15.0,
        omega_rads: Any | None = None,
        side: float = 1.0,
        adaptation: Optional[TrackAdaptationHead] = None,
    ) -> Dict[str, Any]:
        """
        Evaluate steady-state / quasi-instantaneous 4-layer tire forces and moments.
        Works seamlessly on scalars, NumPy arrays, and CasADi SX/MX symbols.
        """
        ad = self.adaptation if adaptation is None else adaptation
        tb = self.thermo.p.T_opt_c if t_b_c is None else t_b_c
        ts = self.thermo.p.T_opt_c if t_s_c is None else t_s_c
        if p_hot_pa is None:
            p_hot = self.thermo.hot_pressure_pa(tb)
        else:
            p_hot = p_hot_pa

        mu_therm = self.thermo.grip_multiplier(ts, lambda_therm=ad.lambda_therm)
        k_stiff = self.thermo.stiffness_multiplier(tb, p_hot)

        mf_out = self.core.evaluate_mf62_and_pi(
            kappa=kappa,
            alpha=alpha,
            fz_n=fz_n,
            gamma=gamma,
            p_hot_pa=p_hot,
            mu_therm=mu_therm,
            k_stiff_therm=k_stiff,
            lambda_mux=1.0,  # Track scaling applied outside MF+PINN per Layer 4 spec
            lambda_muy=1.0,
            lambda_kx=ad.lambda_kx,
            lambda_ky=ad.lambda_ky,
            lambda_mz=1.0,
            v_cx_ms=v_cx_ms,
            side=side,
        )

        t_s_tilde = (ts - self.thermo.p.T_opt_c) / max(self.thermo.p.T_spread_c, 5.0)
        if self.use_pinn and self.pinn.enabled:
            d_fx, d_fy, d_mz = self.pinn.evaluate(
                kappa_tilde=mf_out["kappa_tilde"],
                alpha_tilde=mf_out["alpha_tilde"],
                dfz=mf_out["dfz"],
                dpi=mf_out["dpi"],
                gamma=gamma,
                t_s_tilde=t_s_tilde,
                fz_n=fz_n,
                mu_x=mf_out["mu_x"],
                mu_y=mf_out["mu_y"],
                r0_m=self.core.r0,
                fz_gate=mf_out["fz_gate"],
            )
        else:
            if is_casadi(mf_out["Fx_mf"]):
                d_fx = 0.0 * mf_out["Fx_mf"]
                d_fy = d_fx
                d_mz = d_fx
            else:
                d_fx = np.zeros_like(mf_out["Fx_mf"])
                d_fy = np.zeros_like(mf_out["Fy_mf"])
                d_mz = np.zeros_like(mf_out["Mz_mf"])

        # Apply Layer 4 track adaptation head diag(lambda_track) * [F_MF62 + Fz_gate * N_theta]
        fx_tot = ad.lambda_mux * (mf_out["Fx_mf"] + d_fx)
        fy_tot = ad.lambda_muy * (mf_out["Fy_mf"] + d_fy)
        mz_tot = ad.lambda_mz * (mf_out["Mz_mf"] + d_mz)

        if omega_rads is None:
            om = v_cx_ms / max(self.core.r0, 0.05)
        else:
            om = omega_rads
        geom = self.core.compute_footprint_geometry(fz_n=fz_n, p_hot_pa=p_hot, omega_rads=om)

        return {
            "Fx": fx_tot,
            "Fy": fy_tot,
            "Mz": mz_tot,
            "Mx": mf_out["Mx"],
            "My": mf_out["My"],
            "Fx_mf": mf_out["Fx_mf"],
            "Fy_mf": mf_out["Fy_mf"],
            "Mz_mf": mf_out["Mz_mf"],
            "dFx_pinn": d_fx,
            "dFy_pinn": d_fy,
            "dMz_pinn": d_mz,
            "mu_x": mf_out["mu_x"] * ad.lambda_mux,
            "mu_y": mf_out["mu_y"] * ad.lambda_muy,
            "mu_therm": mu_therm,
            "k_stiff": k_stiff,
            "P_hot_pa": p_hot,
            "Gxa": mf_out["Gxa"],
            "Gyk": mf_out["Gyk"],
            "R_omega": geom["R_omega"],
            "R_l": geom["R_l"],
            "R_e": geom["R_e"],
        }

    def step_dynamics(
        self,
        dt_s: float,
        kappa_t: float,
        alpha_t: float,
        t_s_c: float,
        t_b_c: float,
        kappa_ss: float,
        alpha_ss: float,
        fz_n: float,
        gamma: float = 0.0,
        v_cx_ms: float = 15.0,
        omega_rads: Optional[float] = None,
        p_cold_pa: Optional[float] = None,
        q_brake_rim_w: float = 0.0,
        side: float = 1.0,
    ) -> Dict[str, float]:
        """
        Advance one time step of Layer 2 (2-state thermodynamics) + Layer 3 (transient relaxation).
        """
        om = (v_cx_ms / max(self.core.r0, 0.05)) if omega_rads is None else float(omega_rads)
        p_hot = float(self.thermo.hot_pressure_pa(t_b_c, p_cold_pa=p_cold_pa))
        sigma_k, sigma_a = self.core.compute_relaxation_lengths(fz_n, p_hot)
        v_eff = math.sqrt(float(v_cx_ms) ** 2 + self.core.v_low ** 2)
        # Unconditionally stable exact exponential integration for first-order relaxation
        decay_k = math.exp(-dt_s * v_eff / max(float(sigma_k), 1e-3))
        decay_a = math.exp(-dt_s * v_eff / max(float(sigma_a), 1e-3))
        kappa_next = float(kappa_ss + (kappa_t - kappa_ss) * decay_k)
        alpha_next = float(alpha_ss + (alpha_t - alpha_ss) * decay_a)

        res = self.evaluate(
            kappa=kappa_next,
            alpha=alpha_next,
            fz_n=fz_n,
            gamma=gamma,
            p_hot_pa=p_hot,
            t_s_c=t_s_c,
            t_b_c=t_b_c,
            v_cx_ms=v_cx_ms,
            omega_rads=om,
            side=side,
        )
        v_sx = -kappa_next * abs(v_cx_ms)
        v_sy = -math.tan(max(min(alpha_next, 1.2), -1.2)) * abs(v_cx_ms)
        d_ts, d_tb, _ = self.thermo.derivatives(
            t_s_c=t_s_c,
            t_b_c=t_b_c,
            fz_n=fz_n,
            fx_n=float(res["Fx"]),
            fy_n=float(res["Fy"]),
            v_sx=v_sx,
            v_sy=v_sy,
            omega_rads=om,
            v_car_ms=abs(v_cx_ms),
            p_cold_pa=p_cold_pa,
            q_brake_rim_w=q_brake_rim_w,
        )
        ts_next = float(np.clip(t_s_c + dt_s * float(d_ts), -10.0, 180.0))
        tb_next = float(np.clip(t_b_c + dt_s * float(d_tb), -10.0, 150.0))
        p_hot_next = float(self.thermo.hot_pressure_pa(tb_next, p_cold_pa=p_cold_pa))

        return {
            "kappa_t": kappa_next,
            "alpha_t": alpha_next,
            "T_s_c": ts_next,
            "T_b_c": tb_next,
            "P_hot_pa": p_hot_next,
            "Fx": float(res["Fx"]),
            "Fy": float(res["Fy"]),
            "Mz": float(res["Mz"]),
            "Mx": float(res["Mx"]),
            "My": float(res["My"]),
            "mu_therm": float(res["mu_therm"]),
            "R_e": float(res["R_e"]),
        }

    def build_casadi_function(self, name: str = "universal_hybrid_tire") -> ca.Function:
        """Build standalone CasADi SX Function for single-wheel evaluation."""
        kappa = ca.SX.sym("kappa")
        alpha = ca.SX.sym("alpha")
        fz = ca.SX.sym("fz")
        gamma = ca.SX.sym("gamma")
        p_hot_pa = ca.SX.sym("p_hot_pa")
        t_s_c = ca.SX.sym("t_s_c")
        t_b_c = ca.SX.sym("t_b_c")
        v_cx_ms = ca.SX.sym("v_cx_ms")
        lam_mux = ca.SX.sym("lambda_mux")
        lam_muy = ca.SX.sym("lambda_muy")
        lam_kx = ca.SX.sym("lambda_kx")
        lam_ky = ca.SX.sym("lambda_ky")
        lam_mz = ca.SX.sym("lambda_mz")
        lam_th = ca.SX.sym("lambda_therm")

        ad = TrackAdaptationHead(
            lambda_mux=lam_mux,
            lambda_muy=lam_muy,
            lambda_kx=lam_kx,
            lambda_ky=lam_ky,
            lambda_mz=lam_mz,
            lambda_therm=lam_th,
        )
        out = self.evaluate(
            kappa=kappa,
            alpha=alpha,
            fz_n=fz,
            gamma=gamma,
            p_hot_pa=p_hot_pa,
            t_s_c=t_s_c,
            t_b_c=t_b_c,
            v_cx_ms=v_cx_ms,
            adaptation=ad,
        )
        return ca.Function(
            name,
            [kappa, alpha, fz, gamma, p_hot_pa, t_s_c, t_b_c, v_cx_ms, lam_mux, lam_muy, lam_kx, lam_ky, lam_mz, lam_th],
            [out["Fx"], out["Fy"], out["Mz"], out["Mx"], out["My"], out["R_e"]],
            ["kappa", "alpha", "fz", "gamma", "p_hot_pa", "t_s_c", "t_b_c", "v_cx_ms",
             "lambda_mux", "lambda_muy", "lambda_kx", "lambda_ky", "lambda_mz", "lambda_therm"],
            ["Fx", "Fy", "Mz", "Mx", "My", "R_e"],
        )


def train_pinn_2x64_for_compound(
    compound: str = "R20",
    epochs: int = 900,
    batch_size: int = 1024,
    lr: float = 2.5e-3,
    seed: int = 42,
) -> Dict[str, Any]:
    """
    Train the 6 -> 64 -> 64 -> 3 Tanh PINN residual on Calspan TTC data with
    4 hard/soft physics constraints:
      1. Exact zero-load & zero-slip gates (by construction)
      2. Dissipation passivity: Fx * v_sx + Fy * v_sy <= 0
      3. Load sensitivity concavity: d^2(mu)/dFz^2 <= 0
      4. Hessian smoothness regularization: ||grad^2 N_theta||_F^2
    """
    import pandas as pd
    import torch
    import torch.nn as nn

    torch.manual_seed(seed)
    np.random.seed(seed)

    comp = str(compound).upper()
    repo_root = Path(__file__).resolve().parents[4]
    ttc_16 = repo_root / "data" / "ttc_tire" / "Hoosier_16x7.5-10" / "Processed"
    ttc_18 = repo_root / "data" / "ttc_tire" / "Hoosier_18x6.0-10" / "Processed"

    cfg = TireConfig.for_compound(comp)
    base_tire = UniversalHybridTire(cfg, use_pinn=False)

    # Load 16x7.5-10 lateral + combined Mz training dataset
    df_lat = pd.read_csv(ttc_16 / f"{comp}_train.csv")
    df_lat = df_lat[df_lat["f_z"] > 40.0].reset_index(drop=True)

    # Load 18x6.0-10 Drive/Brake + combined-slip training splits for Fx supervision
    df_c = pd.read_csv(ttc_18 / "R20_18x6_combined_slip.csv")
    df_c = df_c[(df_c["split"] == "train") & (df_c["f_z"] > 40.0)].reset_index(drop=True)
    df_l = pd.read_csv(ttc_18 / "R20_18x6_pure_longitudinal.csv")
    df_l = df_l[(df_l["split"] == "train") & (df_l["f_z"] > 40.0)].reset_index(drop=True)
    df_fx_all = pd.concat([df_c, df_l], ignore_index=True)

    def build_features_and_targets(df: pd.DataFrame, is_18x6: bool) -> Dict[str, np.ndarray]:
        n = len(df)
        kappa = df["kappa"].to_numpy(dtype=np.float64) if "kappa" in df.columns else np.zeros(n)
        alpha = df["alpha"].to_numpy(dtype=np.float64)
        fz = df["f_z"].to_numpy(dtype=np.float64)
        gamma = df["gamma"].to_numpy(dtype=np.float64)
        p_pa = df["p_kpa"].to_numpy(dtype=np.float64) * 1000.0
        t_s = df["t_center"].to_numpy(dtype=np.float64) if "t_center" in df.columns else np.full(n, base_tire.thermo.p.T_opt_c)
        vx = df["v_x"].to_numpy(dtype=np.float64)

        out = base_tire.evaluate(
            kappa=kappa,
            alpha=alpha,
            fz_n=fz,
            gamma=gamma,
            p_hot_pa=p_pa,
            t_s_c=t_s,
            t_b_c=t_s,
            v_cx_ms=vx,
        )
        mf_pi = base_tire.core.evaluate_mf62_and_pi(
            kappa=kappa,
            alpha=alpha,
            fz_n=fz,
            gamma=gamma,
            p_hot_pa=p_pa,
            mu_therm=out["mu_therm"],
            k_stiff_therm=out["k_stiff"],
            v_cx_ms=vx,
        )
        t_s_tilde = (t_s - base_tire.thermo.p.T_opt_c) / max(base_tire.thermo.p.T_spread_c, 5.0)
        x = np.column_stack(
            [
                mf_pi["kappa_tilde"],
                mf_pi["alpha_tilde"],
                mf_pi["dfz"],
                mf_pi["dpi"],
                gamma / 0.08,
                t_s_tilde,
            ]
        )
        slip_sq = mf_pi["kappa_tilde"] ** 2 + mf_pi["alpha_tilde"] ** 2
        slip_mag = np.sqrt(slip_sq + 1e-6)
        high_slip_gate = 1.0 / (1.0 + np.exp(np.clip((slip_mag - 2.8) / 0.4, -30.0, 30.0)))
        slip_gate = (1.0 - np.exp(-slip_sq / 0.03)) * high_slip_gate
        return {
            "x": x,
            "fz": fz,
            "kappa": kappa,
            "alpha": alpha,
            "mu_x": mf_pi["mu_x"],
            "mu_y": mf_pi["mu_y"],
            "fz_gate": mf_pi["fz_gate"],
            "slip_gate": slip_gate,
            "fx_mf": out["Fx_mf"],
            "fy_mf": out["Fy_mf"],
            "mz_mf": out["Mz_mf"],
            "fx_exp": df["f_x"].to_numpy(dtype=np.float64),
            "fy_exp": df["f_y"].to_numpy(dtype=np.float64),
            "mz_exp": df["m_z"].to_numpy(dtype=np.float64),
            "w_fx": np.full(n, 1.0 if is_18x6 else 0.0),
            "w_fy": np.full(n, 0.0 if is_18x6 else 1.0),
            "w_mz": np.full(n, 0.0 if is_18x6 else 1.0),
        }

    d_lat = build_features_and_targets(df_lat, is_18x6=False)
    # Subsample 18x6 train to balance lateral vs longitudinal batch coverage
    rng = np.random.default_rng(seed)
    idx_fx = rng.choice(len(df_fx_all), size=min(len(df_fx_all), len(df_lat)), replace=False)
    d_fx = build_features_and_targets(df_fx_all.iloc[idx_fx].reset_index(drop=True), is_18x6=True)

    # Concatenate into unified training pool
    pool: Dict[str, np.ndarray] = {
        k: np.concatenate([d_lat[k], d_fx[k]], axis=0) for k in d_lat.keys()
    }
    x_all = pool["x"]
    x_mean = np.mean(x_all, axis=0)
    x_std = np.maximum(np.std(x_all, axis=0), 0.1)

    class ResidualNet(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.fc1 = nn.Linear(6, 64)
            self.fc2 = nn.Linear(64, 64)
            self.fc3 = nn.Linear(64, 3)
            nn.init.xavier_uniform_(self.fc1.weight)
            nn.init.xavier_uniform_(self.fc2.weight)
            nn.init.zeros_(self.fc3.weight)
            nn.init.zeros_(self.fc3.bias)

        def forward(self, x_raw: torch.Tensor, xm: torch.Tensor, xs: torch.Tensor) -> torch.Tensor:
            xn = 6.0 * torch.tanh(((x_raw - xm) / xs) / 6.0)
            h1 = torch.tanh(self.fc1(xn))
            h2 = torch.tanh(self.fc2(h1))
            return self.fc3(h2)

    device = torch.device("cpu")
    net = ResidualNet().to(device)
    xm_t = torch.tensor(x_mean, dtype=torch.float32, device=device)
    xs_t = torch.tensor(x_std, dtype=torch.float32, device=device)
    r0_m = float(base_tire.core.r0)
    fz0_n = float(base_tire.core.fz0)
    fz_min_gate = float(base_tire.core.fz_min_gate)

    # Convert pool to tensors
    t_pool = {k: torch.tensor(v, dtype=torch.float32, device=device) for k, v in pool.items()}
    n_total = len(x_all)

    opt = torch.optim.AdamW(net.parameters(), lr=lr, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs, eta_min=1e-4)

    fx_weight = 1.0 if comp == "R20" else 0.35
    last_metrics: Dict[str, float] = {}

    for ep in range(1, epochs + 1):
        perm = torch.randperm(n_total)
        # Mini-batch loop (4-8 batches per epoch for fast convergence)
        step_size = max(batch_size, n_total // 12)
        for start in range(0, n_total, step_size):
            b = perm[start : start + step_size]
            xb = t_pool["x"][b]
            fzb = t_pool["fz"][b]
            muxb = t_pool["mu_x"][b]
            muyb = t_pool["mu_y"][b]
            gateb = t_pool["fz_gate"][b] * t_pool["slip_gate"][b]

            raw = net(xb, xm_t, xs_t)
            dfx = gateb * fzb * muxb * 0.22 * torch.tanh(raw[:, 0] / 0.22)
            dfy = gateb * fzb * muyb * 0.10 * torch.tanh(raw[:, 1] / 0.10)
            dmz = gateb * fzb * r0_m * 0.12 * torch.tanh(raw[:, 2] / 0.12)

            fx_pred = t_pool["fx_mf"][b] + dfx
            fy_pred = t_pool["fy_mf"][b] + dfy
            mz_pred = t_pool["mz_mf"][b] + dmz

            l_fx = torch.mean(t_pool["w_fx"][b] * ((fx_pred - t_pool["fx_exp"][b]) / 120.0) ** 2)
            l_fy = torch.mean(t_pool["w_fy"][b] * ((fy_pred - t_pool["fy_exp"][b]) / 100.0) ** 2)
            l_mz = torch.mean(t_pool["w_mz"][b] * ((mz_pred - t_pool["mz_exp"][b]) / 8.0) ** 2)

            # Constraint 2: Dissipation passivity on batch
            # ISO sign: v_sx_norm = -kappa, v_sy_norm = -tan(alpha) => Fx*(-k) + Fy*(-tan(a)) <= 0
            tan_a = torch.tan(torch.clamp(t_pool["alpha"][b], -1.2, 1.2))
            diss = -(fx_pred * t_pool["kappa"][b] + fy_pred * tan_a)
            l_pass = torch.mean(torch.relu(diss / 100.0) ** 2)

            # Constraint 3 & 4 on collocation grid (128 points)
            n_col = 128
            kt_c = (torch.rand(n_col) * 2.0 - 1.0) * 2.5
            at_c = (torch.rand(n_col) * 2.0 - 1.0) * 2.5
            fz_c = (torch.rand(n_col) * 1300.0 + 80.0).requires_grad_(True)
            dfz_c = (fz_c - fz0_n) / fz0_n
            dpi_c = (torch.rand(n_col) * 2.0 - 1.0) * 0.35
            gam_c = (torch.rand(n_col) * 2.0 - 1.0) * 0.8
            ts_c = (torch.rand(n_col) * 2.0 - 1.0) * 1.2
            x_col = torch.stack([kt_c, at_c, dfz_c, dpi_c, gam_c, ts_c], dim=1)

            raw_c = net(x_col, xm_t, xs_t)
            # Load-sensitivity concavity wrt Fz on dimensionless mu correction
            fz_gate_c = torch.tanh(fz_c / fz_min_gate)
            mu_corr_norm = fz_gate_c * torch.sqrt(raw_c[:, 0] ** 2 + raw_c[:, 1] ** 2 + 1e-4)
            d1 = torch.autograd.grad(mu_corr_norm.sum(), fz_c, create_graph=True)[0]
            d2 = torch.autograd.grad(d1.sum(), fz_c, create_graph=True)[0]
            l_concav = torch.mean(torch.relu(d2 * (fz0_n ** 2)) ** 2)

            # Constraint 4: Hessian smoothness ||grad^2 N_theta||_F^2 via directional finite diff
            h_fd = 0.05
            v_rad = torch.randint(0, 2, x_col.shape, dtype=torch.float32) * 2.0 - 1.0
            with torch.no_grad():
                pass
            raw_p = net(x_col + h_fd * v_rad, xm_t, xs_t)
            raw_m = net(x_col - h_fd * v_rad, xm_t, xs_t)
            hess_est = (raw_p - 2.0 * raw_c + raw_m) / (h_fd * h_fd)
            l_hess = torch.mean(hess_est ** 2)
            l_out_reg = torch.mean(raw_c ** 2)

            loss = fx_weight * l_fx + 1.4 * l_fy + 1.0 * l_mz + 5.0 * l_pass + 0.05 * l_concav + 0.004 * l_hess + 0.08 * l_out_reg
            opt.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(net.parameters(), 2.0)
            opt.step()

        sched.step()
        if ep % 150 == 0 or ep == epochs:
            last_metrics = {
                "epoch": ep,
                "loss": round(float(loss.item()), 5),
                "l_fx": round(float(l_fx.item()), 5),
                "l_fy": round(float(l_fy.item()), 5),
                "l_mz": round(float(l_mz.item()), 5),
                "l_pass": round(float(l_pass.item()), 6),
                "l_concav": round(float(l_concav.item()), 6),
                "l_hess": round(float(l_hess.item()), 6),
            }
            print(f"[pinn-train {comp}] ep={ep}/{epochs} {last_metrics}", flush=True)

    sd = net.state_dict()
    weights_out = {
        "schema_version": 2,
        "compound": comp,
        "architecture": {
            "input_dim": 6,
            "hidden_layers": [64, 64],
            "output_dim": 3,
            "activation": "tanh",
            "features": ["kappa_tilde", "alpha_tilde", "dfz", "dpi", "gamma_scaled", "t_s_tilde"],
            "outputs": ["d_mu_x", "d_mu_y", "d_mz_norm"],
        },
        "normalization": {
            "x_mean": [float(v) for v in x_mean],
            "x_std": [float(v) for v in x_std],
        },
        "physics_gates": {
            "clip_fx_mu": 0.22,
            "clip_fy_mu": 0.10,
            "clip_mz_norm": 0.12,
            "slip_gate_scale": 0.03,
            "gamma_scale_rad": 0.08,
        },
        "training_metrics": last_metrics,
        "weights": {
            "w1": sd["fc1.weight"].detach().cpu().numpy().tolist(),
            "b1": sd["fc1.bias"].detach().cpu().numpy().tolist(),
            "w2": sd["fc2.weight"].detach().cpu().numpy().tolist(),
            "b2": sd["fc2.bias"].detach().cpu().numpy().tolist(),
            "w3": sd["fc3.weight"].detach().cpu().numpy().tolist(),
            "b3": sd["fc3.bias"].detach().cpu().numpy().tolist(),
        },
    }
    out_path = CONFIGS_DIR / f"pinn_2x64_weights_{comp.lower()}.json"
    out_path.write_text(json.dumps(weights_out, indent=2), encoding="utf-8")
    print(f"[pinn-train {comp}] Saved weights -> {out_path}", flush=True)
    return weights_out


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description="Train 2x64 physics-constrained PINN residual.")
    parser.add_argument("--compound", default="ALL", choices=["R20", "R25B", "ALL"])
    parser.add_argument("--epochs", type=int, default=600)
    args = parser.parse_args()
    comps = ["R20", "R25B"] if args.compound == "ALL" else [args.compound]
    for c in comps:
        train_pinn_2x64_for_compound(compound=c, epochs=args.epochs)
