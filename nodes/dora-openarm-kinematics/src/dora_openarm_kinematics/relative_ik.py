"""Feedback-seeded WebXR IK for OpenArm V1."""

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
DEFAULT_JOINT_LEAD_RAD = 0.05
CLOSED_TRIGGER_M = 0.0044


def _rotation(pose: np.ndarray):
    return pose_to_se3(pose).rotation()


def _fresh(timestamp_ns, now_ns, timeout_ns):
    return type(timestamp_ns) is int and 0 <= now_ns - timestamp_ns <= timeout_ns


def _valid_pose(pose):
    return (
        pose.shape == (8,)
        and np.all(np.isfinite(pose))
        and np.linalg.norm(pose[3:7]) >= 1e-6
    )


class RelativeArm:
    def __init__(self, args: Namespace, side: str):
        args = Namespace(**vars(args))
        args.mode = side
        self.absolute_targets = getattr(args, "absolute_targets", False)
        self.joint_lead_rad = getattr(args, "joint_lead_rad", DEFAULT_JOINT_LEAD_RAD)
        # The solver's integration step must match the hardware command cadence.
        args.tick_hz = SOLVE_HZ
        setup = setup_from_args(args)
        self.pyroki = None
        if getattr(args, "ik_backend", "mink") == "pyroki":
            from .pyroki_ik import PyrokiArm

            self.pyroki = PyrokiArm(setup, side)
        self.kinematics = Kinematics(
            setup, ik_params_from_args(args) if self.pyroki is None else None
        )
        self.side = side
        self.output_slice = slice(0, 8) if side == "right" else slice(8, 16)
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
            or not _fresh(self.feedback[1], wall_ns, FEEDBACK_TIMEOUT_NS)
            or not _fresh(tracking_ns, now_ns, TRACKING_TIMEOUT_NS)
            or not _valid_pose(pose)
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
            if self.anchor_joints is None:
                if pose[-1] > CLOSED_TRIGGER_M:
                    self.trigger_released = True
                    return None
                if not self.trigger_released:
                    return None
                self.anchor_joints = measured.copy()
                if not self.absolute_targets:
                    self.hand_anchor = pose[:7].copy()
                    self.robot_anchor = self.kinematics.fk(self.side, measured).copy()
            metadata["relative_anchor"] = True
            return self.anchor_joints, metadata

        if self.status != "aligned" or self.anchor_joints is None:
            return None

        target = pose[:7]
        if not self.absolute_targets:
            target = self.robot_anchor.copy()
            target[:3] += pose[:3] - self.hand_anchor[:3]
            rotation = _rotation(pose) @ _rotation(self.hand_anchor).inverse()
            target[3:7] = (rotation @ _rotation(self.robot_anchor)).wxyz
        self.gripper_enabled |= pose[-1] > CLOSED_TRIGGER_M
        grip = pose[-1] if self.gripper_enabled else self.anchor_joints[-1]
        if self.pyroki is not None:
            joints = self.pyroki.solve(target, measured[:7], max_lead=self.joint_lead_rad)
            return None if joints is None else (np.append(joints, grip), metadata)

        self.seed[self.side] = measured
        self.kinematics.sync(np.concatenate([self.seed[side] for side in SIDES]))
        self.kinematics.set_target(self.side, target)
        self.kinematics.set_gripper(self.side, grip)
        result = self.kinematics.solve()
        if result is None:
            return None
        joints = result[self.output_slice]
        # Bound the command's lead over feedback even when the controller
        # requests a distant pose and the real motor is speed-limited.
        joints[:7] = measured[:7] + np.clip(
            joints[:7] - measured[:7], -self.joint_lead_rad, self.joint_lead_rad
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
        elif source == "target" and not any(
            a.status in ("zeroing", "zeroed", "homing") for a in arms.values()
        ):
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


def run_mujoco_pyroki(args: Namespace) -> None:
    """Drive the simulation from absolute WebXR targets and simulated feedback."""
    from .pyroki_ik import PyrokiArm

    setup = setup_from_args(args)
    arms = {side: PyrokiArm(setup, side) for side in setup.sides}
    feedback = {}
    last_solve = {}
    last_tracking = {}
    node = dora.Node()
    node.send_output("status", pa.array(["ready"]))
    for event in node:
        if event["type"] != "INPUT":
            continue
        source, _, side = event["id"].rpartition("_")
        if side not in arms:
            continue
        metadata = event["metadata"]
        if source == "arm_state":
            position = extract_values(event["value"], "qpos")
            observed = metadata.get("observation_timestamp")
            if (
                position.shape == (8,)
                and np.all(np.isfinite(position))
                and type(observed) is int
                and (side not in feedback or observed > feedback[side][1])
            ):
                feedback[side] = position, observed
            continue
        if source != "target" or side not in feedback:
            continue

        now = time.perf_counter_ns()
        tracking = metadata.get("tracking_timestamp_ns")
        measured, observed = feedback[side]
        if (
            not _fresh(observed, time.time_ns(), FEEDBACK_TIMEOUT_NS)
            or not _fresh(tracking, now, TRACKING_TIMEOUT_NS)
            or tracking <= last_tracking.get(side, -1)
            or now - last_solve.get(side, -SOLVE_PERIOD_NS) < SOLVE_PERIOD_NS
        ):
            continue
        pose = extract_values(event["value"], "pose")
        if not _valid_pose(pose):
            continue
        last_tracking[side] = tracking
        last_solve[side] = now
        joints = arms[side].solve(pose[:7], measured[:7], max_lead=DEFAULT_JOINT_LEAD_RAD)
        if joints is not None:
            node.send_output(
                f"position_{side}",
                build_qpos_output(np.append(joints, pose[-1])),
                {"timestamp": time.time_ns(), "tracking_timestamp_ns": tracking},
            )
