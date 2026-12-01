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

"""Driver for OpenArm."""

import logging
import time
from collections.abc import Iterator

import numpy as np
from numpy.typing import ArrayLike
import openarm_can as oa

from .config import Config, get_default_config
from .base_safety import Checker, CompositeChecker
from .safety import (
    JointPosChecker,
    JointDeltaPosChecker,
    JointVelocityChecker,
)


logger = logging.getLogger(__name__)

MAX_COMMAND_DT_S = 0.04
V1_FINGER_START_TOLERANCE_M = 0.00005
SAFETY_STOP_WARNING_INTERVAL_S = 2.0

# How long an axis may go without a reply before it is reported as silent.
# Deliberately generous: this only decides when a line is logged, never how the
# arm is driven, so it should not fire on an ordinary single missed frame.
AXIS_STALE_TIMEOUT_S = 0.2

# Shortest gap between two health checks. set_latest_state runs every
# control cycle, and reading the diagnostics costs about as much as the rest
# of that function; at this interval the cost is negligible and the delay is
# still far below AXIS_STALE_TIMEOUT_S, which is what decides when anything
# is reported.
HEALTH_CHECK_INTERVAL_S = 0.02

# Shortest gap between two reports of the same bus counter. Counters that
# advance once per failed frame would otherwise produce a line per frame for
# as long as the fault lasts.
FAULT_LOG_COOLDOWN_S = 5.0

# openarm_can.BusStatus fields that are ErrorCounter (count + seconds_ago()).
# Listed explicitly so a name that disappears upstream shows up as "stops being
# logged" during review rather than as a surprise at runtime.
_BUS_COUNTER_NAMES = (
    "bus_off",
    "error_passive",
    "error_warning",
    "tx_overflow",
    "rx_overflow",
    "ack_error",
    "tx_timeout",
    "restarted",
    "write_net_down",
    "write_no_buffer",
    "write_other",
)


class _IncrementReporter:
    """Reports growth of monotonically increasing counters, keyed by name.

    A counter is reported the first time it moves, and at most once per
    `cooldown_s` after that. Write failures advance once per failed frame, so
    reporting every increment means a line per frame for as long as the fault
    lasts. Suppressed increments are accumulated into the next report rather
    than dropped, so the totals stay honest.
    """

    def __init__(self, cooldown_s: float):
        self._cooldown_s = cooldown_s
        self._reported: dict = {}
        self._reported_at: dict = {}

    def take(self, key, count: int, now: float) -> int | None:
        """Growth since the last report, or None if there is nothing to say."""
        reported = self._reported.get(key, 0)
        if count <= reported:
            return None
        at = self._reported_at.get(key)
        if at is not None and now - at < self._cooldown_s:
            return None
        self._reported[key] = count
        self._reported_at[key] = now
        return count - reported


def _create_default_checker(arm_side: str, config: Config) -> CompositeChecker:
    """Create basic checker with joint limits."""
    joint_limits = config.get_joint_limits(arm_side)
    delta_limits = config.get_joint_delta_position_limits()
    checkers = [
        JointPosChecker(joint_limits),
        JointDeltaPosChecker(delta_limits),
    ]
    velocity_limits = config.get_joint_velocity_limits()
    if velocity_limits is not None:
        checkers.append(JointVelocityChecker(velocity_limits))
    return CompositeChecker(checkers)


class SingleArmDriver:
    """Driver for single arm."""

    def __init__(
        self,
        arm_side: str,
        config: Config | None = None,
        kps: ArrayLike | None = None,
        kds: ArrayLike | None = None,
        safety_checker: Checker | None = None,
        can_interface: str | None = None,
    ):
        """Initialize single arm driver.

        Args:
            arm_side: "left_arm" or "right_arm".
            config: Driver configuration. Uses default if None.
            kps: Proportional gains. Uses config defaults if None.
            kds: Derivative gains. Uses config defaults if None.
            safety_checker: Safety checker to use. If None, creates a basic
                           checker with joint limits.
            can_interface: SocketCAN interface to use, overriding the config.
                           Interface names are a property of the machine
                           rather than of the arm, so a host that renames
                           them can point at one without editing the config.

        """
        self.config = config if config is not None else get_default_config()
        self.arm_side = arm_side
        self.can_interface = (
            self.config.get_can_interface(self.arm_side)
            if can_interface is None
            else can_interface
        )
        self.v1_posvel = self.config.get_v1_posvel()
        if self.v1_posvel is not None:
            self._configure_v1()
        self.openarm = oa.OpenArm(self.can_interface, self.v1_posvel is None)
        self.latest_state = None
        self.started = False
        self._safety_stop_reason: str | None = None
        self._last_safety_warning_time_s: float | None = None

        # Load joint offsets from config
        self.joint_offsets = self.config.get_joint_offsets(self.arm_side)

        # Load motor configuration from config
        motor_type_strs = self.config.get_motor_types()
        motor_types = [getattr(oa.MotorType, mt) for mt in motor_type_strs]
        send_ids = self.config.get_send_ids()
        recv_ids = self.config.get_recv_ids()
        self.gripper_posforce = (
            self.v1_posvel is None and self.config.get_gripper_posforce()
        )
        self.gripper_posforce_limits = self.config.get_gripper_posforce_limits()

        # Initialize motors
        if self.gripper_posforce:
            self.num_mit_motors = 7
            self.openarm.init_arm_motors(motor_types[:-1], send_ids[:-1], recv_ids[:-1])
            self.openarm.init_gripper_motor(
                motor_types[-1], send_ids[-1], recv_ids[-1], oa.ControlMode.POS_FORCE
            )
        else:
            self.num_mit_motors = 8
            self.openarm.init_arm_motors(motor_types, send_ids, recv_ids)

        if self.v1_posvel is not None:
            self.openarm.get_arm().set_host_control_mode_all(oa.ControlMode.POS_VEL)
        self.openarm.set_callback_mode_all(oa.CallbackMode.STATE)

        # Use provided gains or defaults from config
        if self.v1_posvel is None:
            self.kps = self.config.get_default_kps() if kps is None else np.array(kps)
            self.kds = self.config.get_default_kds() if kds is None else np.array(kds)

        # If no checker is provided, use the default safety checks.
        self.safety_checker = (
            _create_default_checker(arm_side, self.config)
            if safety_checker is None
            else safety_checker
        )

        # get_arm()/get_gripper() return references to the same underlying
        # collections for the life of self.openarm, so these are resolved
        # once. Axes carry an index into _health_collections rather than the
        # collection itself, so that the motor list of each can be fetched
        # once per cycle instead of once per axis. The per-axis history below
        # is indexed the same way as _health_axes.
        self._health_collections = [self.openarm.get_arm()]
        self._health_axes = [(f"arm[{i}]", 0, i) for i in range(self.num_mit_motors)]
        if self.gripper_posforce:
            self._health_collections.append(self.openarm.get_gripper())
            self._health_axes.append(("gripper", 1, 0))
        self._axis_was_stale = [False] * len(self._health_axes)
        self._axis_had_error = [False] * len(self._health_axes)
        # Delivery counts as of the previous report, and when the current run
        # of unanswered commands started. Silence is judged from these rather
        # than from the time of the last reply, so that an axis nothing has
        # asked anything of is not mistaken for one that stopped answering.
        self._axis_last_sent = [0] * len(self._health_axes)
        self._axis_last_recv = [0] * len(self._health_axes)
        self._axis_unanswered_since: list[float | None] = [None] * len(
            self._health_axes
        )
        self._bus_counter_log = _IncrementReporter(FAULT_LOG_COOLDOWN_S)
        self._unmatched_log = _IncrementReporter(FAULT_LOG_COOLDOWN_S)
        self._link_was_down = False
        self._health_checked_at = 0.0

        if self.v1_posvel is None:
            # Iterate until communication is stable.
            for _ in range(20):
                time.sleep(0.01)
                self.last_command = self.fetch_position(refresh=True)
        # Monotonic time drives rate limits; wall time correlates external events.
        self.last_command_time_s = time.monotonic()
        self.last_command_dispatch_timestamp_ns: int | None = None

    def _configure_v1(self):
        profile = self.v1_posvel
        if profile.get("calibration_verified") is not True:
            raise ValueError("V1 hardware profile requires verified encoder calibration")
        if not hasattr(oa.ArmComponent, "set_host_control_mode_all"):
            raise RuntimeError("V1 hardware profile requires the local CAN bindings")
        self.v1_motor_speed = np.asarray(profile["motor_speed_rad_s"], dtype=float)
        self.v1_homing_motor_speed = np.asarray(
            profile.get("homing_motor_speed_rad_s", self.v1_motor_speed), dtype=float
        )
        reference = profile["gripper_motor_rad"][self.arm_side]
        closed, opened = np.asarray(reference, dtype=float)
        limits = self.config.get_joint_limits(self.arm_side)
        offsets = np.asarray(self.config.get_joint_offsets(self.arm_side), dtype=float)
        delta = np.asarray(self.config.get_joint_delta_position_limits(), dtype=float)
        velocity = np.asarray(self.config.get_joint_velocity_limits(), dtype=float)
        homing_velocity = np.asarray(
            profile.get("homing_joint_velocity_limits", velocity), dtype=float
        )
        if (
            limits.shape != (8, 2)
            or not np.all(np.isfinite(limits))
            or np.any(limits[:, 0] >= limits[:, 1])
            or offsets.shape != (8,)
            or not np.all(np.isfinite(offsets))
            or any(
                bound.shape != (8,)
                or not np.all(np.isfinite(bound))
                or np.any(bound <= 0.0)
                for bound in (delta, velocity, homing_velocity)
            )
        ):
            raise ValueError("Invalid V1 joint limits, offsets, or rate limits")
        finger_range = limits[-1]
        if (
            any(
                speed.shape != (8,)
                or not np.all(np.isfinite(speed))
                or np.any(speed <= 0.0)
                for speed in (self.v1_motor_speed, self.v1_homing_motor_speed)
            )
            or not np.all(np.isfinite((closed, opened)))
            or opened == closed
            or finger_range[0] != 0.0
            or not np.isfinite(finger_range[1])
            or finger_range[1] <= 0.0
            or self.config.get_start_config()["moves"]
            or self.config.get_stop_config()["moves"]
        ):
            raise ValueError("Invalid V1 speed, gripper calibration, or preset motion")
        startup_finger_max = float(profile.get("startup_finger_max_m", finger_range[1]))
        startup_j4_min = float(
            profile.get("startup_j4_min_rad", {}).get(self.arm_side, limits[3, 0])
        )
        if (
            not np.all(np.isfinite([startup_finger_max, startup_j4_min]))
            or startup_finger_max < finger_range[1]
            or startup_j4_min > limits[3, 0]
        ):
            raise ValueError("Invalid V1 startup feedback limits")
        self.v1_startup_limits = limits.copy()
        self.v1_startup_limits[3, 0] = startup_j4_min
        self.v1_startup_limits[7] = [
            finger_range[0] - V1_FINGER_START_TOLERANCE_M,
            startup_finger_max + V1_FINGER_START_TOLERANCE_M,
        ]
        self.v1_gripper_closed = closed
        self.v1_gripper_rad_per_m = (opened - closed) / finger_range[1]
        self.v1_homing_speed_scale = homing_velocity / velocity

    def _v1_feedback_valid(self, expected_status):
        return self._v1_feedback_problem(expected_status) is None

    def _v1_feedback_problem(self, expected_status):
        if not self.openarm.is_link_running():
            return f"{self.can_interface} is down"
        collection = self.openarm.get_arm()
        faults = []
        for i, motor in enumerate(collection.get_motors()):
            label = f"J{i + 1}" if i < 7 else "gripper"
            if collection.get_link_stats(i).is_stale(AXIS_STALE_TIMEOUT_S):
                faults.append(f"{label} stale")
            elif (code := motor.get_error_code()) != expected_status:
                faults.append(f"{label} reports {oa.motor_error_to_string(code)}")
        return ", ".join(faults) or None

    def _v1_refresh_start_state(self, expected_status):
        collection = self.openarm.get_arm()
        previous = [collection.get_link_stats(i).responses for i in range(8)]
        self.openarm.refresh_all()
        deadline = time.monotonic() + 0.05
        while time.monotonic() < deadline:
            self.set_latest_state(timeout_us=2000)
            if all(
                collection.get_link_stats(i).responses > count
                for i, count in enumerate(previous)
            ):
                return self._v1_feedback_valid(expected_status)
        return False

    def _v1_modes_match(self):
        register = oa.MotorVariable.CTRL_MODE.value
        expected = oa.ControlMode.POS_VEL.value
        collection = self.openarm.get_arm()
        previous = [collection.get_link_stats(i).responses for i in range(8)]
        self.openarm.set_callback_mode_all(oa.CallbackMode.PARAM)
        try:
            self.openarm.query_param_all(register)
            deadline = time.monotonic() + 0.05
            while time.monotonic() < deadline:
                self.openarm.recv_all(2000)
                if all(
                    collection.get_link_stats(i).responses > count
                    for i, count in enumerate(previous)
                ):
                    modes = [motor.get_param(register) for motor in collection.get_motors()]
                    return modes == [expected] * len(previous)
            return False
        finally:
            self.openarm.set_callback_mode_all(oa.CallbackMode.STATE)

    def _start_v1(self):
        if not self._v1_modes_match():
            self._safety_stop_reason = "Could not verify POS_VEL on every V1 motor"
            return False
        if not self._v1_refresh_start_state(oa.MotorError.DISABLED.value):
            self._safety_stop_reason = "Missing or invalid disabled motor feedback"
            return False
        limits = self.config.get_joint_limits(self.arm_side)
        if self._v1_start_position(limits) is None:
            self._safety_stop_reason = "Measured starting pose is outside V1 joint limits"
            return False
        try:
            self.openarm.enable_all()
            if not self._v1_refresh_start_state(oa.MotorError.ENABLED.value):
                self._safety_stop_reason = "Missing or invalid enabled motor feedback"
                return False
            position = self._v1_start_position(limits)
            if position is None:
                self._safety_stop_reason = "Enabled pose is outside V1 joint limits"
                return False
            self.last_command = position
            self.last_command_time_s = time.monotonic()
            self.last_command_dispatch_timestamp_ns = None
            self.started = True
            return True
        finally:
            if not self.started:
                self.openarm.disable_all()

    def _v1_start_position(self, limits):
        qpos = self.latest_state["qpos"]
        if (
            not np.all(np.isfinite(qpos))
            or np.any(qpos < self.v1_startup_limits[:, 0])
            or np.any(qpos > self.v1_startup_limits[:, 1])
        ):
            return None
        # Only seed commands within the narrower MJCF limits during recovery.
        return np.clip(qpos, limits[:, 0], limits[:, 1])

    @property
    def safety_stop_reason(self) -> str | None:
        """Return the safety-stop reason, or None when no stop is latched."""
        return self._safety_stop_reason

    def start(self) -> bool:
        """Start the arm and report whether its startup trajectory completed."""
        self.started = False
        self._safety_stop_reason = None
        self._last_safety_warning_time_s = None
        if self.v1_posvel is not None:
            return self._start_v1()
        self.openarm.set_callback_mode_all(oa.CallbackMode.STATE)
        self.openarm.enable_all()
        self.set_latest_state(timeout_us=500)
        self.openarm.refresh_all()
        self.set_latest_state(timeout_us=500)
        self.last_command = self.latest_state["qpos"].copy()
        self.last_command_time_s = time.monotonic()
        # Do not expose command metadata from a previous enable session.
        self.last_command_dispatch_timestamp_ns = None
        # Accept legacy None-returning hooks while retaining any latched failure.
        if self._on_start() is False or self._safety_stop_reason is not None:
            if self._safety_stop_reason is None:
                self._safety_stop_reason = "Start trajectory was interrupted"
            logger.warning(
                "%s: startup incomplete: %s; position commands blocked until stop/start",
                self.arm_side,
                self._safety_stop_reason,
            )
            return False
        self.started = True
        return True

    def stop(self):
        """Stop the arm."""
        if self._safety_stop_reason is None:
            if self._on_stop() is False or self._safety_stop_reason is not None:
                logger.warning(
                    "%s: stop trajectory interrupted; disabling motors",
                    self.arm_side,
                )
        else:
            logger.warning(
                "%s: skipping stop trajectory after safety stop: %s; disabling motors",
                self.arm_side,
                self._safety_stop_reason,
            )
        self.openarm.disable_all()
        self.set_latest_state(timeout_us=1000)
        time.sleep(1)
        self.started = False

    def get_health(self) -> tuple[list[str], dict]:
        """Return the current per-axis status and bus state.

        For callers outside this class (e.g. a dora node publishing it
        alongside qpos) that want the current picture rather than a log line.
        Axis silence is read from the same tracking `_log_health_if_changed`
        already maintains rather than recomputed here, so this never
        disagrees with what was just logged -- and a caller does not need to
        know about openarm_can's API to get it, only this method's.

        Returns:
            (motor_status, bus): `motor_status` has one entry per axis, in
            qpos order (joints, then gripper) -- the motor's own status name,
            or "SILENT" if it has stopped answering. `bus` has `carrier`
            (bool) plus a count for each fault class in `_BUS_COUNTER_NAMES`.

        """
        motor_status = []
        for idx, (_, ci, i) in enumerate(self._health_axes):
            if self._axis_was_stale[idx]:
                motor_status.append("SILENT")
                continue
            motor = self._health_collections[ci].get_motors()[i]
            motor_status.append(oa.motor_error_to_string(motor.get_error_code()))

        bus = self.openarm.get_bus_status()
        bus_state = {"carrier": not self._link_was_down}
        for name in _BUS_COUNTER_NAMES:
            bus_state[name] = getattr(bus, name).count
        return motor_status, bus_state

    # Detection only. These report what openarm_can already knows about the
    # bus and each motor; whether a given fault should stop the arm depends on
    # context this class cannot see, so that decision is left to the caller.
    #
    # Logged on change rather than every call, because this runs from
    # set_latest_state, which a control loop reaches every cycle. A standing
    # fault would otherwise repeat one line hundreds of times a second.

    def _log_health_if_changed(self):
        # One clock reading for the whole report, so the bus and the axes are
        # judged against the same instant, and so the throttle below costs a
        # single call rather than a second one.
        now = time.monotonic()
        if now - self._health_checked_at < HEALTH_CHECK_INTERVAL_S:
            return
        self._health_checked_at = now
        self._log_bus_health(now)
        self._log_axis_health(now)

    def _log_bus_health(self, now):
        bus = self.openarm.get_bus_status()
        for name in _BUS_COUNTER_NAMES:
            counter = getattr(bus, name)
            delta = self._bus_counter_log.take(name, counter.count, now)
            if delta is not None:
                logger.warning(
                    "%s: bus %s %s +%d (total %d, latest %.2fs ago)",
                    self.arm_side,
                    self.can_interface,
                    name,
                    delta,
                    counter.count,
                    counter.seconds_ago(),
                )

        link_running = self.openarm.is_link_running()
        if not link_running and not self._link_was_down:
            logger.warning(
                "%s: interface %s lost carrier (bus-off with no auto-restart, "
                "or unplugged)",
                self.arm_side,
                self.can_interface,
            )
        elif link_running and self._link_was_down:
            logger.info(
                "%s: interface %s carrier restored",
                self.arm_side,
                self.can_interface,
            )
        self._link_was_down = not link_running

        for can_id, count in self.openarm.get_unmatched_frames().items():
            delta = self._unmatched_log.take(can_id, count, now)
            if delta is not None:
                logger.warning(
                    "%s: unmatched reply on id 0x%02X +%d (a motor's master id, "
                    "RID 7, is likely misconfigured)",
                    self.arm_side,
                    can_id,
                    delta,
                )

    def _log_axis_health(self, now):
        # get_motors() copies and builds the whole list, and is the only
        # by-collection motor accessor openarm_can exposes to Python, so it is
        # called once per collection rather than once per axis.
        motors_per_collection = [c.get_motors() for c in self._health_collections]
        for idx, (label, ci, i) in enumerate(self._health_axes):
            collection = self._health_collections[ci]
            link = collection.get_link_stats(i)

            # An unplugged motor raises no bus error at all: CAN acknowledges
            # a frame if any node hears it, so a missing axis is only visible
            # as replies that stop arriving.
            #
            # Judged on "asked and not answered" rather than on time since the
            # last reply. MotorLinkStats.is_stale() reports an axis with no
            # replies yet as stale, which every axis is for the first cycle,
            # and it cannot tell an axis that went quiet from one this loop
            # stopped addressing.
            sent, recv = link.commands_sent, link.responses
            answered = recv > self._axis_last_recv[idx]
            asked = sent > self._axis_last_sent[idx]
            self._axis_last_sent[idx] = sent
            self._axis_last_recv[idx] = recv

            if answered:
                self._axis_unanswered_since[idx] = None
                if self._axis_was_stale[idx]:
                    logger.info("%s: %s responding again", self.arm_side, label)
                    self._axis_was_stale[idx] = False
            elif asked:
                started = self._axis_unanswered_since[idx]
                if started is None:
                    self._axis_unanswered_since[idx] = now
                elif (
                    not self._axis_was_stale[idx]
                    and now - started > AXIS_STALE_TIMEOUT_S
                ):
                    logger.warning(
                        "%s: %s went silent (no reply for %.2fs, %d/%d commands "
                        "answered overall)",
                        self.arm_side,
                        label,
                        now - started,
                        recv,
                        sent,
                    )
                    self._axis_was_stale[idx] = True
            # Neither asked nor answered: nothing was addressed to this axis
            # since the last report, so there is nothing to conclude.

            motor = motors_per_collection[ci][i]
            has_error = motor.has_error()
            if has_error and not self._axis_had_error[idx]:
                logger.warning(
                    "%s: %s reports %s",
                    self.arm_side,
                    label,
                    oa.motor_error_to_string(motor.get_error_code()),
                )
            elif self._axis_had_error[idx] and not has_error:
                logger.info("%s: %s error cleared", self.arm_side, label)
            self._axis_had_error[idx] = has_error

    def set_latest_state(self, timeout_us=300):
        """Update the state."""
        self.openarm.recv_all(timeout_us)
        self._log_health_if_changed()
        motor_values = (
            (
                m.get_position(),
                m.get_velocity(),
                m.get_torque(),
                m.get_state_tmos(),
                m.get_state_trotor(),
            )
            for m in self._iter_motors()
        )
        qpos, qvel, qtau, tmos, trotor = zip(*motor_values)
        position = np.array(qpos, dtype=float) - self.joint_offsets
        velocity = np.array(qvel, dtype=float)
        if self.v1_posvel is not None:
            position[-1] = (qpos[-1] - self.v1_gripper_closed) / self.v1_gripper_rad_per_m
            velocity[-1] /= self.v1_gripper_rad_per_m
        self.latest_state = {
            "qpos": position,
            "qvel": velocity,
            "qtorque": np.array(qtau, dtype=float),
            "tmos": np.array(tmos, dtype=int),
            "trotor": np.array(trotor, dtype=int),
        }

    def fetch_state(self, refresh=True) -> dict[str, np.ndarray]:
        """Fetch the state."""
        if refresh:
            self.openarm.refresh_all()
        # TODO: maybe ?
        self.set_latest_state(timeout_us=300)
        return self.latest_state

    def fetch_position(self, refresh=True) -> np.ndarray:
        """Fetch the position."""
        return self.fetch_state(refresh=refresh)["qpos"]

    def fetch_velocity(self, refresh=True) -> np.ndarray:
        """Fetch the velocity."""
        return self.fetch_state(refresh=refresh)["qvel"]

    def fetch_torque(self, refresh=True) -> np.ndarray:
        """Fetch the torque."""
        return self.fetch_state(refresh=refresh)["qtorque"]

    def fetch_mos_temperature(self, refresh=True) -> np.ndarray:
        """Fetch the MOS temperature for each motor."""
        return self.fetch_state(refresh=refresh)["tmos"]

    def fetch_rotor_temperature(self, refresh=True) -> np.ndarray:
        """Fetch the rotor temperature for each motor."""
        return self.fetch_state(refresh=refresh)["trotor"]

    def send_position(self, position: ArrayLike, *, homing: bool = False) -> bool:
        """Dispatch a checked position target and report whether it was sent."""
        if homing and self.v1_posvel is None:
            raise ValueError("Homing speed is only configured for V1")
        velocity_scale = self.v1_homing_speed_scale if homing else 1.0
        command_time_s = time.monotonic()
        if self._safety_stop_reason is not None:
            self._warn_safety_stop(command_time_s)
            return False
        if self.v1_posvel is not None:
            if not self.started:
                return False
            problem = self._v1_feedback_problem(oa.MotorError.ENABLED.value)
            if problem:
                self._safety_stop_reason = f"Missing or invalid motor feedback ({problem})"
                self._warn_safety_stop(command_time_s)
                return False

        elapsed_s = max(command_time_s - self.last_command_time_s, 0.0)
        dt_s = min(elapsed_s, MAX_COMMAND_DT_S)
        checked_result = self.safety_checker.check(
            position,
            driver=self,
            dt_s=dt_s,
            velocity_scale=velocity_scale,
        )
        if not checked_result.is_safe:
            if checked_result.force_stop:
                self._safety_stop_reason = checked_result.message
                self._warn_safety_stop(command_time_s)
                return False
            if checked_result.fixed_joint_positions is not None:
                position = checked_result.fixed_joint_positions

        target_pos = np.array(position, dtype=float)
        motor_targets = target_pos + self.joint_offsets
        arm = self.openarm.get_arm()
        if self.v1_posvel is not None:
            motor_targets[-1] = (
                self.v1_gripper_closed + target_pos[-1] * self.v1_gripper_rad_per_m
            )
            params = [
                oa.PosVelParam(q, speed)
                for q, speed in zip(
                    motor_targets,
                    self.v1_homing_motor_speed if homing else self.v1_motor_speed,
                    strict=True,
                )
            ]
            dispatch_timestamp_ns = time.time_ns()
            arm.posvel_control_all(params)
        else:
            params = [
                oa.MITParam(self.kps[i], self.kds[i], motor_targets[i], 0, 0)
                for i in range(self.num_mit_motors)
            ]
            dispatch_timestamp_ns = time.time_ns()
            arm.mit_control_all(params)
        if self.gripper_posforce:
            # TODO: Now We should multiply 10 to convert Nm to pu?
            self.openarm.get_gripper().set_position(
                target_pos[-1] + self.joint_offsets[-1],
                speed_rad_s=self.gripper_posforce_limits[0],
                torque_pu=self.gripper_posforce_limits[1] / 4.5,
            )

        self.last_command = target_pos
        self.last_command_time_s = command_time_s
        self.last_command_dispatch_timestamp_ns = dispatch_timestamp_ns
        self.set_latest_state(timeout_us=300)
        return True

    def _warn_safety_stop(self, command_time_s: float):
        last_warning = self._last_safety_warning_time_s
        if (
            last_warning is None
            or command_time_s - last_warning >= SAFETY_STOP_WARNING_INTERVAL_S
        ):
            logger.warning(
                "Safety stop: %s; ignoring position commands until stop/start",
                self._safety_stop_reason,
            )
            self._last_safety_warning_time_s = command_time_s

    def smooth_move(
        self,
        position: ArrayLike,
        hz: float,
        duration: float,
    ) -> bool:
        """Send an interpolated trajectory, returning False on safety rejection."""
        num_steps = int(hz * duration)
        if num_steps <= 0:
            raise ValueError(
                f"smooth_move step calc error: hz {hz}, duration: {duration}"
            )
        for smoothed_position in self._interpolate(
            np.array([np.array(self.last_command), np.array(position)]),
            num_steps=num_steps,
        ):
            if self.send_position(smoothed_position) is False:
                return False
            time.sleep(1.0 / hz)
        return True

    def move_to_start_position(self) -> bool:
        """Send the configured start moves, stopping on safety rejection."""
        start_config = self.config.get_start_config()
        if start_config["moves"]:
            for move in start_config["moves"]:
                completed = self.smooth_move(
                    move["position"][self.arm_side],
                    hz=move["hz"],
                    duration=move["duration"],
                )
                if completed is False:
                    return False
        return True

    def move_to_stop_position(self) -> bool:
        """Send the configured stop moves, stopping on safety rejection."""
        end_config = self.config.get_stop_config()
        if end_config["moves"]:
            for move in end_config["moves"]:
                completed = self.smooth_move(
                    move["position"][self.arm_side],
                    hz=move["hz"],
                    duration=move["duration"],
                )
                if completed is False:
                    return False
        return True

    def _interpolate(
        self, positions: np.ndarray, num_steps: int
    ) -> Iterator[np.ndarray]:
        for a0, a1 in zip(positions[:-1], positions[1:]):
            yield from np.linspace(a0, a1, num_steps)

    def _iter_motors(self) -> Iterator:
        yield from self.openarm.get_arm().get_motors()
        if self.gripper_posforce:
            yield self.openarm.get_gripper().get_motors()[0]

    def _on_start(self):
        return self.move_to_start_position()

    def _on_stop(self):
        return self.move_to_stop_position()
