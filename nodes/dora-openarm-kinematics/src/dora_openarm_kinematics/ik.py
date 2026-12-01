# Copyright 2026 Enactic, Inc.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""Dora node: mink-based differential IK solver for OpenArm.

Accepts end-effector pose targets and solves joint angles via mink's QP-based
differential IK. Both arms share one mink.Configuration and one QP solve per
step.

Pose convention:  float32[8] = [px, py, pz, qw, qx, qy, qz, gripper_angle]
Inputs:
  target_right – [{"pose": float32[8]}]  right EE target pose + gripper angle
  target_left  – [{"pose": float32[8]}]  left  EE target pose + gripper angle
  position     – [{"qpos": float32[16]}] current joint state right[8]+left[8]
                 (optional sync)
  Flat float32 arrays are also accepted for all inputs.

Outputs:
  position_right – [{"qpos": float32[8]}] solved right arm joint angles
  position_left  – [{"qpos": float32[8]}] solved left arm joint angles
  status         – ["ready"] on startup
"""

from __future__ import annotations

import argparse
from pathlib import Path
import os
import time

import dora
import numpy as np
import pyarrow as pa
import yaml

from openarm_control import (
    Kinematics,
    register_common_args,
    register_ik_args,
    ik_params_from_args,
    setup_from_args,
)


_QPOS_STRUCT_TYPE = pa.struct({"qpos": pa.list_(pa.float32())})


def build_qpos_output(qpos: np.ndarray) -> pa.Array:
    """Wrap joint angles as a length-1 StructArray: [{"qpos": [...]}]."""
    return pa.array([{"qpos": qpos}], type=_QPOS_STRUCT_TYPE)


def extract_values(value: pa.Array, key: str) -> np.ndarray:
    """Read `key` from a length-1 StructArray, or a flat array as-is."""
    if pa.types.is_struct(value.type):
        value = value.field(key)[0].values
    return np.array(value, dtype=np.float32)


def read_v1_joint_lead(config: Path) -> float:
    """Read the hardware IK lead cap from the V1 driver profile."""
    profile = yaml.safe_load(config.read_text())["v1_posvel"]
    lead = float(profile.get("ik_joint_lead_rad", 0.05))
    if not np.isfinite(lead) or lead <= 0:
        raise ValueError("ik_joint_lead_rad must be finite and positive")
    return lead


def _run(args: argparse.Namespace) -> None:
    kin = Kinematics(setup_from_args(args), ik_params_from_args(args))

    node = dora.Node()
    node.send_output("status", pa.array(["ready"]))

    tracking_timestamp = {}
    for event in node:
        if event["type"] != "INPUT":
            continue

        eid = event["id"]

        if eid == "position":
            values = extract_values(event["value"], "qpos")
            if values.shape == (16,):
                kin.sync(values)
            continue

        if eid == "target_right" and "right" in kin.setup.sides:
            values = extract_values(event["value"], "pose")
            if values.shape != (8,):
                print(
                    f"Warning: expected target_right[8], got {values.shape}. Skipping."
                )
                continue
            pose = values[:7]
            gripper_angle = values[7]
            kin.set_target("right", pose)
            kin.set_gripper("right", gripper_angle)
            tracking_timestamp["right"] = event["metadata"].get("tracking_timestamp_ns")

        elif eid == "target_left" and "left" in kin.setup.sides:
            values = extract_values(event["value"], "pose")
            if values.shape != (8,):
                print(
                    f"Warning: expected target_left[8], got {values.shape}. Skipping."
                )
                continue
            pose = values[:7]
            gripper_angle = values[7]
            kin.set_target("left", pose)
            kin.set_gripper("left", gripper_angle)
            tracking_timestamp["left"] = event["metadata"].get("tracking_timestamp_ns")

        else:
            continue

        if not kin.ready():
            continue

        result = kin.solve()
        if result is None:
            continue

        timestamp = time.time_ns()
        for side, position in (("right", result[:8]), ("left", result[8:16])):
            metadata = {"timestamp": timestamp}
            if tracking_timestamp.get(side) is not None:
                metadata["tracking_timestamp_ns"] = tracking_timestamp[side]
            node.send_output(f"position_{side}", build_qpos_output(position), metadata)


def main() -> None:
    """Inverse kinematics for OpenArm."""
    parser = argparse.ArgumentParser(
        description="OpenArm IK Dora node – end-effector pose → joint angles"
    )
    register_common_args(parser)
    register_ik_args(parser)
    parser.add_argument(
        "--ik-backend", choices=("mink", "pyroki"),
        help="IK backend (defaults to the IK environment variable or mink)",
    )
    parser.add_argument(
        "--v1-driver-config", type=Path, default=Path("modules/openarm-v1-driver.yaml"),
        help="V1 hardware profile containing the IK joint lead cap",
    )
    args = parser.parse_args()
    args.ik_backend = args.ik_backend or os.environ.get("IK", "mink")
    if args.ik_backend not in ("mink", "pyroki"):
        parser.error(f"unknown IK backend {args.ik_backend!r}; choose mink or pyroki")

    robot = os.environ.get("ROBOT")
    if args.ik_backend == "pyroki":
        if robot not in ("mujoco", "v1"):
            parser.error("PyRoki requires ROBOT=mujoco or ROBOT=v1 with the V1 model")
        try:
            from . import pyroki_ik  # noqa: F401
        except ImportError as exc:
            parser.error(f"PyRoki dependencies unavailable ({exc}); run uv sync --extra pyroki")

    if robot == "v1":
        from .relative_ik import run_relative_ik

        mapping = os.environ.get("V1_POSE_MAPPING", "absolute")
        if mapping not in ("absolute", "relative"):
            parser.error("V1_POSE_MAPPING must be absolute or relative")
        args.absolute_targets = mapping == "absolute"
        try:
            args.joint_lead_rad = read_v1_joint_lead(args.v1_driver_config)
        except (OSError, ValueError, TypeError, KeyError, AttributeError, yaml.YAMLError) as exc:
            parser.error(f"invalid V1 driver profile {args.v1_driver_config}: {exc}")
        run_relative_ik(args)
    elif args.ik_backend == "pyroki":
        from .relative_ik import run_mujoco_pyroki

        run_mujoco_pyroki(args)
    else:
        _run(args)


if __name__ == "__main__":
    main()
