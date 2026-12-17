#!/usr/bin/env python3
"""Validate all Vehicle SSOT directories under `ter-vd-lab/vehicles/`."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

LAB_ROOT = Path(__file__).resolve().parents[1]
if str(LAB_ROOT) not in sys.path:
    sys.path.insert(0, str(LAB_ROOT))

from kinematics_core.io.ssot_loader import (
    compute_vehicle_sha256,
    list_vehicle_ids,
    load_vehicle_ssot,
)


def main() -> int:
    parser = argparse.ArgumentParser(description="Validate Vehicle SSOT schemas.")
    parser.add_argument(
        "--vehicles-dir",
        type=Path,
        default=LAB_ROOT / "vehicles",
        help="Path to vehicles SSOT directory.",
    )
    parser.add_argument(
        "--include-template",
        action="store_true",
        default=True,
        help="Also validate _template directory.",
    )
    args = parser.parse_args()

    vehicle_ids = list_vehicle_ids(args.vehicles_dir, include_templates=args.include_template)
    if not vehicle_ids:
        print(f"ERROR: No vehicle directories found in {args.vehicles_dir}", file=sys.stderr)
        return 1

    errors = 0
    for vid in vehicle_ids:
        vdir = args.vehicles_dir / vid
        try:
            bundle = load_vehicle_ssot(vdir)
            sha = compute_vehicle_sha256(vdir)[:12]
            hp_f = bundle.hardpoints_3d.front_left.defined
            hp_r = bundle.hardpoints_3d.rear_left.defined
            print(
                f"[OK] {vid:<20} status={bundle.manifest.status.value:<14} "
                f"tire={bundle.manifest.tire_variant.value:<4} "
                f"hp3d=(F:{hp_f}, R:{hp_r}) sha256={sha}"
            )
        except Exception as exc:
            errors += 1
            print(f"[FAIL] {vid}: {exc}", file=sys.stderr)

    return 1 if errors else 0


if __name__ == "__main__":
    raise SystemExit(main())
