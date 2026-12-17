"""Port-Hamiltonian PINN (TeR_PH_PINN) 44-State Digital Twin Package."""

from vd_correlation_lab.models.port_hamiltonian.hamiltonian_energy import (
    NX_PH,
    HamiltonianConfig,
    VehicleHamiltonian44,
)
from vd_correlation_lab.models.port_hamiltonian.lyapunov_passivity_certifier import (
    certify_step,
    certify_trajectory,
)
from vd_correlation_lab.models.port_hamiltonian.ph_pinn_dynamics import (
    D_SUB,
    PH_SUBSPACE_IDX,
    PHNeuralResidual2x64,
    PortHamiltonianVehicle44,
    UnconstrainedMLPResidual2x64,
)

__all__ = [
    "D_SUB",
    "HamiltonianConfig",
    "NX_PH",
    "PHNeuralResidual2x64",
    "PH_SUBSPACE_IDX",
    "PortHamiltonianVehicle44",
    "UnconstrainedMLPResidual2x64",
    "VehicleHamiltonian44",
    "certify_step",
    "certify_trajectory",
]
