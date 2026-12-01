"""Offline checks for the physical V1 startup move."""

import sys
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock, Mock

import mujoco
import numpy as np
import pyarrow as pa
import pytest
import yaml

from dora_openarm import main
from dora_openarm.main import V1_HOME_LEAD, V1StartupContactCheck, advance_v1_home


ROOT = Path(__file__).resolve().parents[3]
HOME = np.asarray(
    yaml.safe_load((ROOT / "modules/openarm-v1-driver.yaml").read_text())
    ["v1_posvel"]["home_position"]
)
XML = str(ROOT.parent / "openarm_mujoco/v1/openarm_bimanual.xml")


def test_config_matches_both_mujoco_home_poses():
    model = mujoco.MjModel.from_xml_path(XML)
    for side in ("right", "left"):
        names = [f"openarm_{side}_joint{i}" for i in range(1, 8)]
        names.append(f"openarm_{side}_finger_joint1")
        indices = [model.joint(name).qposadr.item() for name in names]
        np.testing.assert_array_equal(HOME, model.key("home").qpos[indices])


def test_home_advances_toward_keyframe_and_requires_measured_arrival():
    arm = SimpleNamespace(send_position=Mock(return_value=True))
    assert not advance_v1_home(arm, np.zeros(8), HOME, 0.1)
    assert arm.send_position.call_args.kwargs == {"homing": True}
    np.testing.assert_array_equal(arm.send_position.call_args.args[0], HOME.clip(0, V1_HOME_LEAD))
    assert advance_v1_home(arm, HOME.copy(), HOME, 15.0)
    np.testing.assert_array_equal(arm.send_position.call_args.args[0], HOME)


@pytest.mark.parametrize(
    "measured,elapsed,reason",
    [(np.full(8, np.nan), 1, "Invalid"), (np.ones(8), 1, "near-neutral"), (HOME, 30, "Timed out")],
)
def test_invalid_home_step_does_not_send(measured, elapsed, reason):
    arm = SimpleNamespace(send_position=Mock(), last_command=HOME)
    with pytest.raises(RuntimeError, match=reason):
        advance_v1_home(arm, measured, HOME, elapsed)
    arm.send_position.assert_not_called()


def test_home_stops_when_driver_rejects_target():
    arm = SimpleNamespace(
        send_position=Mock(return_value=False), safety_stop_reason="Invalid motor feedback"
    )
    with pytest.raises(RuntimeError, match="Invalid motor feedback"):
        advance_v1_home(arm, np.zeros(8), HOME, 1.0)


def test_timeout_reports_elbow_and_gripper_errors():
    measured = HOME.copy()
    measured[3] -= np.deg2rad(0.5)
    measured[7] -= 0.002
    arm = SimpleNamespace(send_position=Mock(), last_command=HOME)
    with pytest.raises(
        RuntimeError, match=r"J4=\+0\.50°.*finger=\+2\.000 mm.*last commanded:.*J4=\+90\.00°"
    ):
        advance_v1_home(arm, measured, HOME, 30.0)
    arm.send_position.assert_not_called()


@pytest.mark.parametrize("measured_elbow_deg", [86.30, 87.13])
def test_reported_elbow_stalls_can_request_full_home(measured_elbow_deg):
    measured = HOME.copy()
    measured[3] = np.deg2rad(measured_elbow_deg)
    arm = SimpleNamespace(send_position=Mock(return_value=True))
    assert not advance_v1_home(arm, measured, HOME, 12.0)
    np.testing.assert_array_equal(arm.send_position.call_args.args[0], HOME)


def test_zeroing_moves_j5_to_zero_and_preserves_gripper():
    measured = np.r_[np.zeros(7), 0.02]
    arm = SimpleNamespace(send_position=Mock(return_value=True), last_command=measured.copy())
    measured[4] = np.deg2rad(10.02)
    assert not advance_v1_home(arm, measured, HOME, 1.0, zeroing=True)
    target = arm.send_position.call_args.args[0]
    assert 0 <= target[4] < measured[4]
    assert target[-1] == measured[-1]
    measured[:7] = 0.0
    assert advance_v1_home(arm, measured, HOME, 2.0, zeroing=True)


def test_zeroing_waits_for_open_gripper_to_reenter_command_range():
    measured = np.r_[np.zeros(7), 0.05]
    arm = SimpleNamespace(send_position=Mock(return_value=True), last_command=measured.copy())
    arm.last_command[7] = 0.044
    assert not advance_v1_home(arm, measured, HOME, 1.0, zeroing=True)
    assert arm.send_position.call_args.args[0][7] == pytest.approx(0.044)
    measured[7] = 0.044
    assert advance_v1_home(arm, measured, HOME, 2.0, zeroing=True)


def test_startup_contact_guard_checks_both_arms():
    guard = V1StartupContactCheck(XML, "left")
    left = np.r_[np.deg2rad([3.84, 1.17, -7.84, 7.16, 8.93, 2.61, -2.33]), 0.044]
    right = np.r_[np.deg2rad([0.30, 0.12, -1.10, 6.52, 9.52, -2.22, -0.45]), 0.044]
    zero = np.r_[np.zeros(7), 0.044]
    guard.check(left, zero, right)

    blocked = np.r_[np.deg2rad([7.79, 6.0, -6.7, 13.57, 5.09, -0.44, -9.59]), 0.044]
    with pytest.raises(RuntimeError, match="model contact"):
        guard.check(blocked, zero, right)


@pytest.mark.parametrize(
    "measured, pause, peer_phases, statuses, command_count",
    [
        ([np.zeros(8), HOME], False, None, ["stopped", "zeroing", "homing", "started"], 2),
        ([np.full(8, 0.1)], True, None, ["stopped", "zeroing", "stopped"], 1),
        ([np.ones(8)], False, None, ["stopped", "zeroing", "faulted"], 0),
        (
            [np.zeros(8), np.zeros(8), HOME],
            False,
            ["zeroing", "zeroed", "homing"],
            ["stopped", "zeroing", "zeroed", "homing", "started"],
            3,
        ),
    ],
)
def test_home_event_lifecycle(monkeypatch, measured, pause, peer_phases, statuses, command_count):
    def event(source, value=None):
        return dict(type="INPUT", id=source, metadata={}, value=value)

    driver = Mock()
    driver.start.return_value = True
    driver.last_command = np.zeros(8)
    driver.get_health.return_value = (["ENABLED"] * 8, {})
    driver.fetch_state.side_effect = [
        {
            "qpos": position,
            "qvel": np.zeros(8),
            "qtorque": np.zeros(8),
            "tmos": np.zeros(8, dtype=int),
            "trotor": np.zeros(8, dtype=int),
        }
        for position in measured
    ]
    driver.send_position.return_value = True

    events = [
        event("command", pa.array(["start"])),
        event("move_position", main.build_qpos_output(HOME)),
    ]
    profile = {"home_position": HOME}
    if peer_phases is None:
        events.extend(event("request_state") for _ in measured)
    else:
        profile["startup_mjcf"] = XML
        monkeypatch.setattr(main.time, "time_ns", lambda: 123)
        peer_state = main.build_state_output(
            dict(qpos=np.zeros(8), qvel=np.zeros(8), qtorque=np.zeros(8),
                 tmos=np.zeros(8), trotor=np.zeros(8)),
            (["ENABLED"] * 8, {}),
        )
        for phase in peer_phases:
            incoming = event("peer_state", peer_state)
            incoming["metadata"] = {"arm_status": phase, "observation_timestamp": 123}
            events.extend([incoming, event("request_state")])
    if pause:
        events.extend([event("command", pa.array(["stop"])), event("request_state")])
    events.append({"type": "STOP"})

    config = SimpleNamespace(
        get_v1_posvel=lambda: profile,
        get_joint_limits=lambda side: np.tile([-2.0, 2.0], (8, 1)),
    )
    node = MagicMock()
    node.__iter__.return_value = iter(events)
    monkeypatch.setattr(main.dora, "Node", lambda: node)
    monkeypatch.setattr(main.openarm_driver, "Config", lambda path: config)
    monkeypatch.setattr(main.openarm_driver, "SingleArmDriver", lambda *_, **__: driver)
    monkeypatch.setattr(
        sys, "argv", ["dora-openarm", "--side", "right", "--align-trigger", "parallel-gripper"]
    )
    main.main()

    emitted_statuses = [
        call.args[1][0].as_py()
        for call in node.send_output.call_args_list
        if call.args[0] == "status"
    ]
    assert emitted_statuses == statuses
    assert driver.send_position.call_count == command_count
    driver.stop.assert_called_once()
