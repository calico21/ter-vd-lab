"""Subsystem schemas and cross-file Vehicle SSOT bundle validation."""

from __future__ import annotations

from typing import Any, Dict, Optional

from pydantic import BaseModel, ConfigDict, Field, model_validator

from kinematics_core.schemas.compliance import ComplianceSchema
from kinematics_core.schemas.hardpoints import Hardpoints3DSchema
from kinematics_core.schemas.manifest import TireVariant, VehicleManifest
from kinematics_core.schemas.packaging import PackagingConstraintsSchema


class InertiaTensorSchema(BaseModel):
    model_config = ConfigDict(extra="allow")

    ixx: float = Field(gt=0.0)
    iyy: float = Field(gt=0.0)
    izz: float = Field(gt=0.0)
    ixz: float = 0.0


class VehicleCoreSchema(BaseModel):
    """`vehicle.json` core mass, geometry, and inertia."""

    model_config = ConfigDict(extra="allow")

    vehicle_id: str = Field(min_length=2)
    display_name: str = Field(min_length=1)
    mass: float = Field(gt=50.0, lt=2000.0)
    sprung_mass: float = Field(gt=30.0, lt=2000.0)
    unsprung_mass: float = Field(gt=1.0, lt=200.0)
    wheelbase: float = Field(gt=0.5, lt=4.0)
    track_front: float = Field(gt=0.5, lt=2.5)
    track_rear: float = Field(gt=0.5, lt=2.5)
    cg_height: float = Field(gt=0.05, lt=1.5)
    front_weight_distribution: float = Field(gt=0.1, lt=0.9)
    inertia: InertiaTensorSchema


class SuspensionSchema(BaseModel):
    """`suspension.json` springs, dampers, ARBs, and kinematic tables."""

    model_config = ConfigDict(extra="allow")

    spring_stiffness_front: float = Field(gt=0.0)
    spring_stiffness_rear: float = Field(gt=0.0)
    motion_ratio_front: float = Field(gt=0.0, le=5.0)
    motion_ratio_rear: float = Field(gt=0.0, le=5.0)
    arb_stiffness_front: float = Field(ge=0.0)
    arb_stiffness_rear: float = Field(ge=0.0)


class SteeringSchema(BaseModel):
    """`steering.json` rack/column ratios, limits, and FFB parameters."""

    model_config = ConfigDict(extra="allow")

    max_steer_angle_rad: float = Field(gt=0.0, le=1.5)
    steering_ratio: float = Field(gt=0.1, le=30.0)
    ackermann_factor: float = Field(ge=-1.0, le=1.5)
    rack_travel_max_m: Optional[float] = Field(default=None, gt=0.0, le=0.2)
    pinion_radius_m: Optional[float] = Field(default=None, gt=0.0, le=0.1)


class TiresSchema(BaseModel):
    """`tires.json` with strict `R20` / `R25B` variant enforcement."""

    model_config = ConfigDict(extra="allow")

    wheel_radius: float = Field(gt=0.1, lt=0.6)
    wheel_inertia: float = Field(gt=0.01, lt=10.0)
    tire_compound: TireVariant
    tire_variant: Optional[TireVariant] = None
    use_neural_tire: bool = False

    @model_validator(mode="after")
    def _check_variant_consistency(self) -> "TiresSchema":
        if self.tire_variant is not None and self.tire_variant != self.tire_compound:
            raise ValueError(
                f"Tire variant mismatch in tires.json: tire_compound={self.tire_compound.value} "
                f"vs tire_variant={self.tire_variant.value}"
            )
        return self


class BrakesSchema(BaseModel):
    """`brakes.json` brake system parameters."""

    model_config = ConfigDict(extra="allow")

    outboard_brakes_front: Optional[bool] = None
    outboard_brakes_rear: Optional[bool] = None


class PowertrainSchema(BaseModel):
    """`powertrain.json` motor, inverter, drivetrain, and differential parameters."""

    model_config = ConfigDict(extra="allow")

    in_wheel_motors: Optional[bool] = None
    in_wheel_drive_front: Optional[bool] = None
    in_wheel_drive_rear: Optional[bool] = None


class AeroSchema(BaseModel):
    """`aero.json` downforce, drag, and aero balance parameters."""

    model_config = ConfigDict(extra="allow")


class SensorCalibrationSchema(BaseModel):
    """`sensor_calibration.json` sensor hygiene / EKF calibration metadata."""

    model_config = ConfigDict(extra="allow")

    calibration_present: bool = False
    source_file: Optional[str] = None
    channels: Dict[str, Any] = Field(default_factory=dict)


class VehicleSSOTBundle(BaseModel):
    """Complete validated SSOT bundle for a single vehicle directory."""

    model_config = ConfigDict(extra="forbid")

    manifest: VehicleManifest
    hardpoints_3d: Hardpoints3DSchema
    vehicle: VehicleCoreSchema
    suspension: SuspensionSchema
    steering: SteeringSchema
    tires: TiresSchema
    brakes: BrakesSchema
    powertrain: PowertrainSchema
    aero: AeroSchema
    compliance: ComplianceSchema
    sensor_calibration: SensorCalibrationSchema
    packaging_constraints: PackagingConstraintsSchema = Field(
        default_factory=PackagingConstraintsSchema
    )

    @model_validator(mode="after")
    def _cross_validate(self) -> "VehicleSSOTBundle":
        if self.manifest.vehicle_id != self.vehicle.vehicle_id:
            raise ValueError(
                f"vehicle_id mismatch: manifest='{self.manifest.vehicle_id}' "
                f"vs vehicle.json='{self.vehicle.vehicle_id}'"
            )
        if self.manifest.tire_variant != self.tires.tire_compound:
            raise ValueError(
                f"Strict tire variant mismatch: manifest declares '{self.manifest.tire_variant.value}' "
                f"but tires.json declares '{self.tires.tire_compound.value}'. Mixing R20/R25B is forbidden."
            )
        if abs(self.hardpoints_3d.wheelbase_m - self.vehicle.wheelbase) > 0.05:
            raise ValueError(
                f"Wheelbase mismatch > 5 cm: hardpoints_3d={self.hardpoints_3d.wheelbase_m} m "
                f"vs vehicle.json={self.vehicle.wheelbase} m"
            )
        return self
