"""Unit tests for `packaging_constraints.json`, immutable revisions, and `VehicleStore`."""

from __future__ import annotations

import shutil
from pathlib import Path

import pytest

from api.storage.vehicle_store import FrozenVehicleError, VehicleStore
from kinematics_core.schemas.manifest import VehicleStatus
from kinematics_core.schemas.packaging import (
    CylinderEnvelopeConstraint,
    HalfspacePolytopeConstraint,
    PackagingConstraintsSchema,
    SegmentClearanceConstraint,
)
from kinematics_core.schemas.revisions import VehicleRevisionCreate

LAB_ROOT = Path(__file__).resolve().parents[2]
VEHICLES_DIR = LAB_ROOT / "vehicles"


def test_packaging_constraints_schema_and_frozen_block(tmp_path: Path) -> None:
    v_root = tmp_path / "vehicles"
    v_root.mkdir()
    shutil.copytree(VEHICLES_DIR / "_template", v_root / "_template")
    shutil.copytree(VEHICLES_DIR / "ter27_4wd", v_root / "ter27_4wd")

    store = VehicleStore(v_root)
    store.create_or_clone(vehicle_id="ter28_draft", source_vehicle_id="ter27_4wd", display_name="TeR28 Draft")

    # 1. Put valid packaging constraints
    pkg = PackagingConstraintsSchema(
        defined=True,
        halfspace_polytopes=[
            HalfspacePolytopeConstraint(
                id="monocoque_lca",
                hardpoint="lca_front",
                A=[[0.0, -1.0, 0.0]],
                b=[-0.15],
            )
        ],
        cylinder_envelopes=[
            CylinderEnvelopeConstraint(
                id="rim_10in",
                target="lbj",
                axis_origin_m=(0.0, 0.615, 0.2032),
                axis_dir=(0.0, 1.0, 0.0),
                radius_min_m=0.0,
                radius_max_m=0.115,
                axial_min_m=-0.1,
                axial_max_m=0.1,
            )
        ],
        segment_clearances=[
            SegmentClearanceConstraint(
                id="pr_vs_uca",
                link_a=("pushrod_wishbone", "pushrod_rocker"),
                link_b=("uca_front", "ubj"),
                radius_a_m=0.008,
                radius_b_m=0.010,
                min_clearance_m=0.005,
            )
        ],
    )
    saved = store.put_constraints("ter28_draft", pkg)
    assert saved.defined is True

    # 2. Revisions + exact mm diff
    rev1 = store.create_revision("ter28_draft", VehicleRevisionCreate(label="Baseline"))
    hp = store.get_hardpoints("ter28_draft").model_copy(deep=True)
    c0 = list(hp.front_left.tie_inner.coords_m)
    c0[2] += 0.005  # +5.0 mm
    hp.front_left.tie_inner.coords_m = tuple(c0)  # type: ignore[assignment]
    store.put_hardpoints("ter28_draft", hp)
    rev2 = store.create_revision("ter28_draft", VehicleRevisionCreate(label="Raised tie_inner +5mm"))

    diff = store.diff_revisions("ter28_draft", rev1.revision_id, rev2.revision_id)
    assert len(diff.hardpoint_deltas) == 1
    assert diff.hardpoint_deltas[0].hardpoint == "tie_inner"
    assert abs(diff.hardpoint_deltas[0].delta_mm[2] - 5.0) < 1e-3

    # 3. Freeze and verify 409/FrozenVehicleError on mutation
    store.patch_manifest("ter28_draft", {"status": VehicleStatus.FROZEN_RELEASE.value})
    with pytest.raises(FrozenVehicleError):
        store.put_hardpoints("ter28_draft", hp)
    with pytest.raises(FrozenVehicleError):
        store.put_setup("ter28_draft", "s1", {"foo": 1})
