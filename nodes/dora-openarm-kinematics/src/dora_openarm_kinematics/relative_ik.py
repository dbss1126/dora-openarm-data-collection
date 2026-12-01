"""Measured-pose controller alignment for OpenArm V1 hardware."""

from argparse import Namespace
import time

import dora
import numpy as np
import pyarrow as pa

from openarm_control import Kinematics, ik_params_from_args, setup_from_args
from openarm_control.geometry.poses import pose_to_se3

from .ik import build_qpos_output, extract_values


SIDES = ("right", "left")
TRACKING_TIMEOUT_NS = 250_000_000
FEEDBACK_TIMEOUT_NS = 150_000_000
SOLVE_HZ = 50
SOLVE_PERIOD_NS = 1_000_000_000 // SOLVE_HZ
MAX_JOINT_LEAD_RAD = 0.05
CLOSED_TRIGGER_M = 0.0044


def _rotation(pose: np.ndarray):
    return pose_to_se3(pose).rotation()


class RelativeArm:
    def __init__(self, args: Namespace, side: str):
        args = Namespace(**vars(args))
        args.mode = side
        args.tick_hz = SOLVE_HZ
        self.kinematics = Kinematics(setup_from_args(args), ik_params_from_args(args))
        self.side = side
        self.output_slice = slice(0, 8) if side == "right" else slice(8, 16)
        setup = self.kinematics.setup
        self.seed = {
            key: np.r_[setup.joint_resolver.get_driver(setup.data.qpos, key)[0], 0.0]
            for key in SIDES
        }
        self.status = "stopped"
        self.epoch = None
        self.feedback = None
        self.reset()

    def reset(self):
        self.trigger_released = False
        self.gripper_enabled = False
        self.tracking_ns = None
        self.last_solve_ns = None
        self.hand_anchor = None
        self.robot_anchor = None
        self.anchor_joints = None

    def set_status(self, status, epoch):
        if status != self.status or epoch != self.epoch:
            if status != "aligned" or epoch != self.epoch:
                self.reset()
        if status == "stopped" or epoch != self.epoch:
            self.feedback = None
        self.status = status
        self.epoch = epoch

    def set_feedback(self, position, epoch, observation_ns):
        if (
            self.status in ("started", "aligned")
            and epoch == self.epoch
            and type(observation_ns) is int
            and position.shape == (8,)
            and np.all(np.isfinite(position))
            and (self.feedback is None or observation_ns > self.feedback[1])
        ):
            self.feedback = position, observation_ns

    def process(self, pose, tracking_ns, now_ns, wall_ns):
        if (
            self.feedback is None
            or not 0 <= wall_ns - self.feedback[1] <= FEEDBACK_TIMEOUT_NS
            or type(tracking_ns) is not int
            or not 0 <= now_ns - tracking_ns <= TRACKING_TIMEOUT_NS
            or pose.shape != (8,)
            or not np.all(np.isfinite(pose))
            or np.linalg.norm(pose[3:7]) < 1e-6
        ):
            return None
        if self.tracking_ns is not None:
            if tracking_ns <= self.tracking_ns:
                return None
            if tracking_ns - self.tracking_ns > TRACKING_TIMEOUT_NS:
                self.reset()
        self.tracking_ns = tracking_ns
        if self.last_solve_ns is not None and now_ns - self.last_solve_ns < SOLVE_PERIOD_NS:
            return None
        self.last_solve_ns = now_ns

        measured = self.feedback[0]
        metadata = {
            "timestamp": wall_ns,
            "tracking_timestamp_ns": tracking_ns,
            "start_epoch": self.epoch,
        }
        if self.status == "started":
            if self.hand_anchor is None:
                if pose[-1] > CLOSED_TRIGGER_M:
                    self.trigger_released = True
                    return None
                if not self.trigger_released:
                    return None
                self.anchor_joints = measured.copy()
                self.hand_anchor = pose[:7].copy()
                self.robot_anchor = self.kinematics.fk(self.side, measured).copy()
            metadata["relative_anchor"] = True
            return self.anchor_joints, metadata

        if self.status != "aligned" or self.hand_anchor is None:
            return None

        target = self.robot_anchor.copy()
        target[:3] += pose[:3] - self.hand_anchor[:3]
        rotation = _rotation(pose) @ _rotation(self.hand_anchor).inverse()
        target[3:7] = (rotation @ _rotation(self.robot_anchor)).wxyz
        self.gripper_enabled |= pose[-1] > CLOSED_TRIGGER_M
        self.seed[self.side] = measured
        self.kinematics.sync(np.concatenate([self.seed[side] for side in SIDES]))
        self.kinematics.set_target(self.side, target)
        self.kinematics.set_gripper(
            self.side, pose[-1] if self.gripper_enabled else self.anchor_joints[-1]
        )
        result = self.kinematics.solve()
        if result is None:
            return None
        joints = result[self.output_slice]
        # Bound the command's lead over feedback even when the controller
        # requests a distant pose and the real motor is speed-limited.
        joints[:7] = measured[:7] + np.clip(
            joints[:7] - measured[:7], -MAX_JOINT_LEAD_RAD, MAX_JOINT_LEAD_RAD
        )
        return joints, metadata


def run_relative_ik(args: Namespace) -> None:
    arms = {side: RelativeArm(args, side) for side in SIDES}
    node = dora.Node()
    node.send_output("status", pa.array(["ready"]))
    for event in node:
        if event["type"] != "INPUT":
            continue
        source, _, side = event["id"].rpartition("_")
        if side not in arms:
            continue
        arm = arms[side]
        metadata = event["metadata"]
        if source == "arm_status":
            arm.set_status(event["value"][0].as_py(), metadata.get("start_epoch"))
        elif source == "arm_state":
            arm.set_feedback(
                extract_values(event["value"], "qpos"),
                metadata.get("start_epoch"),
                metadata.get("observation_timestamp"),
            )
        elif source == "target":
            command = arm.process(
                extract_values(event["value"], "pose"),
                metadata.get("tracking_timestamp_ns"),
                time.perf_counter_ns(),
                time.time_ns(),
            )
            if command is not None:
                position, parameters = command
                node.send_output(
                    f"position_{side}", build_qpos_output(position), parameters
                )
