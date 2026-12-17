"""Legacy tire model package (v1 Pacejka MF 6.2 + 4->16->16->2 PINN)."""

from __future__ import annotations

from typing import Any, Dict, Tuple, Union
import numpy as np

from vd_correlation_lab.models.differentiable_casadi.tire_mf62_pinn_casadi import (
    TireMF62PINNCasADi,
)


class LegacyTireMF62PINN:
    """
    Uniform NumPy/scalar wrapper around the v1 TireMF62PINNCasADi model
    for direct apples-to-apples comparison against UniversalHybridTire (v2).
    """

    def __init__(self, compound: str = "R20", use_pinn: bool = True) -> None:
        self.compound = str(compound).upper()
        self.use_pinn = bool(use_pinn)
        self._casadi_tire = TireMF62PINNCasADi(compound=self.compound, use_pinn=self.use_pinn)
        self._fn = self._casadi_tire.build_casadi_function(name=f"legacy_tire_{self.compound.lower()}")

    @property
    def fnomin(self) -> float:
        return self._casadi_tire.fnomin

    @property
    def pinom(self) -> float:
        return self._casadi_tire.pinom

    @property
    def r0(self) -> float:
        return self._casadi_tire.r0

    def evaluate(
        self,
        kappa: Union[float, np.ndarray],
        alpha: Union[float, np.ndarray],
        fz: Union[float, np.ndarray],
        gamma: Union[float, np.ndarray] = 0.0,
        p_kpa: Union[float, np.ndarray] = 83.0,
        lmux: float = 1.0,
        lmuy: float = 1.0,
        side: float = 1.0,
    ) -> Dict[str, np.ndarray]:
        """Evaluate v1 Legacy MF6.2 + 16x16 PINN over scalars or NumPy arrays."""
        k_arr, a_arr, fz_arr, g_arr, p_arr = np.broadcast_arrays(
            np.asarray(kappa, dtype=np.float64),
            np.asarray(alpha, dtype=np.float64),
            np.asarray(fz, dtype=np.float64),
            np.asarray(gamma, dtype=np.float64),
            np.asarray(p_kpa, dtype=np.float64),
        )
        shape = k_arr.shape
        n = k_arr.size
        k_f = k_arr.reshape(-1)
        a_f = a_arr.reshape(-1)
        fz_f = fz_arr.reshape(-1)
        g_f = g_arr.reshape(-1)
        p_f = p_arr.reshape(-1)

        # Evaluate vectorized via CasADi map or loop-compiled DM batch
        res = self._fn.map(n)(
            k_f[None, :],
            a_f[None, :],
            fz_f[None, :],
            g_f[None, :],
            np.full((1, n), float(lmux)),
            np.full((1, n), float(lmuy)),
            p_f[None, :],
        )
        fx = np.asarray(res[0]).reshape(shape)
        fy = np.asarray(res[1]).reshape(shape)
        mz = np.asarray(res[2]).reshape(shape)
        muy = np.asarray(res[3]).reshape(shape)
        gyk = np.asarray(res[4]).reshape(shape)

        # Overturning moment Mx (computed analytically from MF62 params)
        d = self._casadi_tire.d
        dfz = (np.maximum(fz_arr, 0.0) - self.fnomin) / self.fnomin
        dpi = (p_arr - self.pinom) / self.pinom
        mx = (
            self.r0
            * np.maximum(fz_arr, 0.0)
            * (1.0 + float(d.get("PPMX1", 0.0)) * dpi)
            * (
                float(d.get("QSX1", 0.0))
                - float(d.get("QSX2", 0.0)) * g_arr
                + float(d.get("QSX3", 0.0)) * (fy / self.fnomin)
            )
        )
        return {
            "Fx": fx,
            "Fy": fy,
            "Mz": mz,
            "Mx": mx,
            "mu_y": muy,
            "Gyk": gyk,
        }


__all__ = ["LegacyTireMF62PINN", "TireMF62PINNCasADi"]
