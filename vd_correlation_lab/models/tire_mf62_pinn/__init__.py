"""Package vd_correlation_lab/models/tire_mf62_pinn (legacy v1 + universal v2)."""

from vd_correlation_lab.models.tire_mf62_pinn.legacy import (
    LegacyTireMF62PINN,
    TireMF62PINNCasADi,
)
from vd_correlation_lab.models.tire_mf62_pinn.universal import (
    PINN2x64Residual,
    ThermoParams,
    TireConfig,
    TrackAdaptationHead,
    TwoStateThermodynamics,
    UniversalCorePhysics,
    UniversalHybridTire,
)

__all__ = [
    "LegacyTireMF62PINN",
    "PINN2x64Residual",
    "ThermoParams",
    "TireConfig",
    "TireMF62PINNCasADi",
    "TrackAdaptationHead",
    "TwoStateThermodynamics",
    "UniversalCorePhysics",
    "UniversalHybridTire",
]
