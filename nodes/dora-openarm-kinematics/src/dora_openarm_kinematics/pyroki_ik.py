"""PyRoki IK for the seven-joint chains in the OpenArm V1 MJCF."""

import jax_dataclasses as jdc
import jaxlie
import jaxls
import mujoco
import numpy as np
import pyroki
import yourdfpy
from jax import numpy as jnp

from openarm_control import ArmSetup
from openarm_control.config import ARM_JOINT_VELOCITY_LIMITS_RAD_S


@jdc.jit
def _solve(robot, tip, target, seed):
    joint = robot.joint_var_cls(0)
    pose = jaxlie.SE3.from_rotation_and_translation(
        jaxlie.SO3(target[3:]), target[:3]
    )
    costs = [
        pyroki.costs.pose_cost_analytic_jac(
            robot, joint, pose, tip, pos_weight=50.0, ori_weight=10.0
        ),
        pyroki.costs.rest_cost(joint, rest_pose=seed, weight=1.0),
        pyroki.costs.limit_cost(robot, joint, weight=100.0),
    ]
    result = jaxls.LeastSquaresProblem(costs, [joint]).analyze().solve(
        initial_vals=jaxls.VarValues.make([joint.with_value(seed)]),
        linear_solver="dense_cholesky",
        trust_region=jaxls.TrustRegionConfig(lambda_initial=1.0),
        termination=jaxls.TerminationConfig(max_iterations=12),
        verbose=False,
    )
    return result[joint]


def _transform(position, rotation):
    transform = np.eye(4)
    transform[:3, :3] = rotation.reshape(3, 3)
    transform[:3, 3] = position
    return transform


def _chain_model(setup: ArmSetup, side: str, names: list[str]):
    """Express the named MJCF hinges and control site in a meshless URDF."""
    model = setup.model
    data = mujoco.MjData(model)
    mujoco.mj_forward(model, data)
    ids = [model.joint(name).id for name in names]
    qpos = model.jnt_qposadr[ids]
    bodies = model.jnt_bodyid[ids]
    tip_id = setup.frame_ids[side]
    origin_id = setup.origin_id
    if (
        setup.frame_types[side] != "site"
        or setup.origin_type != "site"
        or origin_id is None
        or model.site_bodyid[tip_id] != bodies[-1]
        or not np.array_equal(model.body_parentid[bodies[1:]], bodies[:-1])
        or not np.all(model.body_jntnum[bodies] == 1)
        or not np.all(model.jnt_type[ids] == mujoco.mjtJoint.mjJNT_HINGE)
        or not np.all(model.jnt_limited[ids])
        or not np.array_equal(qpos, setup.joint_resolver.arm_qpos_indices(side))
        or np.any(model.qpos0[qpos] != 0)
        or np.any(model.jnt_pos[ids] != 0)
    ):
        raise ValueError(f"{side}: PyRoki requires the V1 hinge chain and control sites")

    bounds = model.jnt_range[ids].copy()
    chain = yourdfpy.Robot(name=f"openarm_v1_{side}", links=[yourdfpy.Link("origin")])
    parent = "origin"
    parent_pose = _transform(data.site_xpos[origin_id], data.site_xmat[origin_id])
    for name, joint_id, body_id, (lower, upper), velocity in zip(
        names, ids, bodies, bounds, ARM_JOINT_VELOCITY_LIMITS_RAD_S, strict=True
    ):
        child = model.body(body_id).name
        child_pose = _transform(data.xpos[body_id], data.xmat[body_id])
        chain.links.append(yourdfpy.Link(child))
        chain.joints.append(
            yourdfpy.Joint(
                name=name,
                type="revolute",
                parent=parent,
                child=child,
                origin=np.linalg.solve(parent_pose, child_pose),
                axis=model.jnt_axis[joint_id].copy(),
                limit=yourdfpy.Limit(lower=lower, upper=upper, velocity=velocity),
            )
        )
        parent, parent_pose = child, child_pose

    tip_pose = _transform(data.site_xpos[tip_id], data.site_xmat[tip_id])
    chain.links.append(yourdfpy.Link("tip"))
    chain.joints.append(
        yourdfpy.Joint(
            name="control_site",
            type="fixed",
            parent=parent,
            child="tip",
            origin=np.linalg.solve(parent_pose, tip_pose),
        )
    )
    return yourdfpy.URDF(robot=chain, load_meshes=False), bounds


class PyrokiArm:
    """Seed each solve from arm feedback and constrain the emitted joint target."""

    def __init__(self, setup: ArmSetup, side: str):
        names = [f"openarm_{side}_joint{i}" for i in range(1, 8)]
        urdf, bounds = _chain_model(setup, side, names)
        self.robot = pyroki.Robot.from_urdf(urdf)
        if self.robot.joints.actuated_names != tuple(names):
            raise ValueError(f"{side}: unexpected PyRoki joint order")
        self.tip_index = self.robot.links.names.index("tip")
        self.tip = jnp.asarray(self.tip_index, dtype=jnp.int32)
        self.lower, self.upper = bounds.T

        home, _ = setup.joint_resolver.get_driver(setup.data.qpos, side)
        if self.solve(setup.read_ee_pose(side), home, max_lead=0.0) is None:
            raise RuntimeError(f"{side}: PyRoki could not solve its warmup pose")

    def forward(self, joints: np.ndarray) -> np.ndarray:
        """Return the control-site pose as xyz followed by wxyz."""
        wxyz_xyz = np.asarray(
            self.robot.forward_kinematics(jnp.asarray(joints, dtype=jnp.float32))
        )[self.tip_index]
        return np.concatenate((wxyz_xyz[4:], wxyz_xyz[:4]))

    def solve(
        self, target: np.ndarray, measured: np.ndarray, *, max_lead: float
    ) -> np.ndarray | None:
        """Return a finite joint target within the model limits and feedback lead."""
        lower = np.maximum(self.lower, measured - max_lead)
        upper = np.minimum(self.upper, measured + max_lead)
        if np.any(lower > upper):
            return None
        target = target.astype(np.float64, copy=True)
        target[3:] /= np.linalg.norm(target[3:])
        result = np.asarray(
            _solve(
                self.robot,
                self.tip,
                jnp.asarray(target, dtype=jnp.float32),
                jnp.asarray(measured, dtype=jnp.float32),
            )
        )
        if result.shape != (7,) or not np.all(np.isfinite(result)):
            return None
        return np.clip(result, lower, upper)
