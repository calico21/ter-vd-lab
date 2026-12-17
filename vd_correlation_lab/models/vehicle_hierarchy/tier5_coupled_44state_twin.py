#!/usr/bin/env python3
"""
Tier 5 Vehicle Model: Complete 44-State Coupled Digital Twin
(DifferentiableVehicle14Dof + UniversalHybridTire v2 + PINN 2x64 + 2-State
Thermodynamics + TeR_Suspension v2 3D Wishbone + 6x6 Compliance + Dahl Damper).

Pure ASCII only.
"""

from __future__ import annotations

from typing import Optional

from vd_correlation_lab.models.differentiable_casadi import DifferentiableVehicle14Dof
from vd_correlation_lab.models.tire_mf62_pinn.universal import TrackAdaptationHead
from vd_correlation_lab.models.vehicle_hierarchy.base import (
    TierMetadata,
    VehicleHierarchyParams,
)
from vd_correlation_lab.models.vehicle_hierarchy.tier4_full_14dof_linear_susp import (
    _CasadiVehicleWrapper,
)


class Tier5Coupled44StateTwin(_CasadiVehicleWrapper):
    """
    Tier 5: Full 44-state high-fidelity TeR26 digital twin wrapping
    DifferentiableVehicle14Dof with UniversalHybridTire v2 + TeR_Suspension v2.
    """

    metadata = TierMetadata(
        tier="tier5",
        name="Tier 5: 44-State Full Digital Twin",
        n_states=44,
        state_names=(
            "X", "Y", "Z", "phi", "theta_p", "psi",
            "vx", "vy", "vz", "wx", "wy", "wz",
            "z_u_4", "dz_u_4", "omega_4",
            "alpha_rel_4", "kappa_rel_4",
            "t_surf_4", "t_bulk_4", "dahl_damper_4",
        ),
        subsystems=(
            "6dof_sprung_chassis",
            "4_unsprung_vertical_masses",
            "ter_suspension_v2_3d_wishbone",
            "elastokinematics_6x6_compliance",
            "nonlinear_4way_dahl_damper",
            "universal_hybrid_tire_v2_mf62_pinn",
            "transient_carcass_relaxation",
            "tire_2state_thermodynamics",
            "mechanical_lsd_rwd",
        ),
        active_params=(
            "all_30_calibrated_phi_v2_parameters",
        ),
        description="Full 44-state digital twin coupling UniversalHybridTire v2 (MF6.2+PINN+thermo+relaxation) and TeR_Suspension v2.",
    )

    def __init__(
        self,
        params: Optional[VehicleHierarchyParams] = None,
        dt: float = 0.01,
        rk4_substeps: int = 2,
    ) -> None:
        super().__init__(params or VehicleHierarchyParams.from_phi_calibrated_v2(), dt=dt)
        model = DifferentiableVehicle14Dof(
            vehicle_id="ter26_rwd",
            suspension_mode="3d_double_wishbone_lut",
            use_pinn=True,
            grip_profile="COLD_TEST_OCT",
            dt=self.dt,
            rk4_substeps=max(int(rk4_substeps), 1),
            use_universal_tire=True,
            include_thermal_states=True,
            use_suspension_v2=True,
            universal_adaptation=TrackAdaptationHead(1.0, 1.0, 1.0, 1.0, 1.0, 1.0),
        )
        self._init_casadi_runtime(model, self.params.theta_28)
