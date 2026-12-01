"""Offline regression checks for the V1 PyRoki backend."""

import argparse
from importlib.util import find_spec
from pathlib import Path
import unittest
from unittest.mock import patch

import numpy as np
from scipy.spatial.transform import Rotation

from openarm_control import (
    Kinematics,
    ik_params_from_args,
    register_common_args,
    register_ik_args,
    setup_from_args,
)

from dora_openarm_kinematics.ik import read_v1_joint_lead
from dora_openarm_kinematics.relative_ik import (
    DEFAULT_JOINT_LEAD_RAD,
    SOLVE_HZ,
    SOLVE_PERIOD_NS,
    TRACKING_TIMEOUT_NS,
    RelativeArm,
)


def model_args():
    xml = Path(__file__).resolve().parents[4] / "openarm_mujoco/v1/openarm_bimanual.xml"
    parser = argparse.ArgumentParser()
    register_common_args(parser)
    register_ik_args(parser)
    return parser.parse_args(["--mode", "bimanual", "--xml", str(xml)])


def orientation_error(a, b):
    first = Rotation.from_quat(a, scalar_first=True)
    second = Rotation.from_quat(b, scalar_first=True)
    return (first.inv() * second).magnitude()


class MinkMappingTests(unittest.TestCase):
    def test_load_hardware_ik_lead(self):
        path = Path(__file__).resolve().parents[3] / "modules/openarm-v1-driver.yaml"
        self.assertEqual(read_v1_joint_lead(path), 1.0)

    def test_absolute_mapping_uses_webxr_pose_after_trigger_gate(self):
        args = model_args()
        args.absolute_targets = True
        args.tick_hz = 250
        with patch(
            "dora_openarm_kinematics.relative_ik.ik_params_from_args",
            wraps=ik_params_from_args,
        ) as params:
            arm = RelativeArm(args, "right")
        self.assertEqual(params.call_args.args[0].tick_hz, SOLVE_HZ)
        measured = np.array([0, 0, 0, 1.570796, 0, 0, 0, 0.044])
        pose = np.append(arm.kinematics.fk("right", measured), 0.03)
        pose[0] += 0.03
        now = 1_000_000_000
        arm.set_status("homing", 1)
        arm.set_feedback(measured, 1, now)
        self.assertIsNone(arm.process(pose, now, now, now))
        arm.set_status("started", 1)
        arm.set_feedback(measured, 1, now)
        self.assertIsNone(arm.process(pose, now, now, now))
        pose[-1] = 0
        now += SOLVE_PERIOD_NS
        anchor, metadata = arm.process(pose, now, now, now)
        np.testing.assert_array_equal(anchor, measured)
        self.assertTrue(metadata["relative_anchor"])

        arm.set_status("aligned", 1)
        now += SOLVE_PERIOD_NS
        with patch.object(arm.kinematics, "set_target", wraps=arm.kinematics.set_target) as target:
            command, _ = arm.process(pose, now, now, now)
        np.testing.assert_array_equal(target.call_args.args[1], pose[:7])
        self.assertLessEqual(
            np.max(np.abs(command[:7] - measured[:7])), DEFAULT_JOINT_LEAD_RAD + 1e-6
        )


@unittest.skipUnless(find_spec("pyroki"), "install the PyRoki extra")
class PyrokiTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        from dora_openarm_kinematics.pyroki_ik import PyrokiArm

        cls.setup = setup_from_args(model_args())
        cls.fk = Kinematics(cls.setup)
        cls.backends = {side: PyrokiArm(cls.setup, side) for side in cls.setup.sides}

    def test_control_site_fk_matches_mujoco(self):
        rng = np.random.default_rng(42)
        for side, backend in self.backends.items():
            home, _ = self.setup.joint_resolver.get_driver(self.setup.data.qpos, side)
            samples = rng.uniform(backend.lower, backend.upper, size=(50, 7))
            for sample in (home, *samples):
                expected = self.fk.fk(side, np.append(sample, 0.02))
                actual = backend.forward(sample)
                self.assertLess(np.linalg.norm(actual[:3] - expected[:3]), 1e-4)
                self.assertLess(
                    orientation_error(actual[3:], expected[3:]), np.deg2rad(0.1)
                )

    def test_unreachable_target_and_nonfinite_result(self):
        for backend in self.backends.values():
            seed = (backend.lower + backend.upper) / 2
            target = backend.forward(seed)
            target[0] += 10.0
            bounded = backend.solve(target, seed, max_lead=DEFAULT_JOINT_LEAD_RAD)
            self.assertIsNotNone(bounded)
            self.assertLessEqual(
                np.max(np.abs(bounded - seed)), DEFAULT_JOINT_LEAD_RAD + 1e-6
            )
            self.assertTrue(np.all((backend.lower <= bounded) & (bounded <= backend.upper)))

            with patch("dora_openarm_kinematics.pyroki_ik._solve", return_value=np.full(7, np.nan)):
                self.assertIsNone(
                    backend.solve(target, seed, max_lead=DEFAULT_JOINT_LEAD_RAD)
                )
            self.assertIsNone(
                backend.solve(target, backend.upper + 0.1, max_lead=DEFAULT_JOINT_LEAD_RAD)
            )

    def test_relative_alignment_and_tracking_loss(self):
        args = model_args()
        args.ik_backend = "pyroki"
        arm = RelativeArm(args, "right")
        setup = arm.kinematics.setup
        joints, _ = setup.joint_resolver.get_driver(setup.data.qpos, "right")
        measured = np.append(joints, 0.01)
        pose = np.append(setup.read_ee_pose("right"), 0.03)
        now = 1_000_000_000

        arm.set_status("started", 1)
        arm.set_feedback(measured, 1, now)
        self.assertIsNone(arm.process(pose, now, now, now))
        now += SOLVE_PERIOD_NS
        pose[-1] = 0.0
        anchor, metadata = arm.process(pose, now, now, now)
        np.testing.assert_array_equal(anchor, measured)
        self.assertTrue(metadata["relative_anchor"])

        arm.set_status("aligned", 1)
        now += SOLVE_PERIOD_NS
        pose[0] += 0.01
        pose[-1] = 0.02
        command, metadata = arm.process(pose, now, now, now)
        self.assertEqual(metadata["start_epoch"], 1)
        self.assertAlmostEqual(command[-1], pose[-1])
        self.assertIsNone(arm.process(pose, now, now, now))

        stale = now
        now += TRACKING_TIMEOUT_NS + 1
        arm.set_feedback(measured, 1, now)
        self.assertIsNone(arm.process(pose, stale, now, now))
        self.assertIsNone(arm.process(pose, now, now, now))
        self.assertIsNone(arm.hand_anchor)


if __name__ == "__main__":
    unittest.main()
