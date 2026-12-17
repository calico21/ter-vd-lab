"""Universal 4-layer Hybrid Tire package."""

from vd_correlation_lab.models.tire_mf62_pinn.universal.core_physics import UniversalCorePhysics
from vd_correlation_lab.models.tire_mf62_pinn.universal.domain_adaptation import TrackAdaptationHead
from vd_correlation_lab.models.tire_mf62_pinn.universal.pinn_residual import (
    PINN2x64Residual,
    TireConfig,
    UniversalHybridTire,
    train_pinn_2x64_for_compound,
)
from vd_correlation_lab.models.tire_mf62_pinn.universal.thermodynamics import (
    ThermoParams,
    TwoStateThermodynamics,
)

__all__ = [
    "PINN2x64Residual",
    "ThermoParams",
    "TireConfig",
    "TrackAdaptationHead",
    "TwoStateThermodynamics",
    "UniversalCorePhysics",
    "UniversalHybridTire",
    "train_pinn_2x64_for_compound",
]
