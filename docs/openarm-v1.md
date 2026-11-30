# OpenArm 1.0 WebXR simulation

Run from this repository's directory, with `../openarm_mujoco/v1/openarm_bimanual.xml` available:

```bash
LEADER=webxr ROBOT=mujoco scripts/dora-envsubst run dataflow.yaml --uv
```

The V1 path and frame names are set in `modules/leader-webxr.yaml` and
`modules/robot-mujoco.yaml`. The WebXR node's `--gripper-mode parallel` maps
trigger 0 (released) to a 0.044 m finger slide and trigger 1 (pressed) to 0 m.
The MuJoCo node renders V1's `front_camera` as the mono `camera_head_right`
stream. Cameras without an MJCF resolution render at 640 × 480. The other
four camera outputs have no source in this V1 model.

## Verified from local source and headless checks

- The V1 model loads in MuJoCo 3.13 with `nq=18`, `nv=18`, `nu=16`.
- The name based `JointResolver` maps left joints to qpos 0–6, right joints
  to 9–15, and each arm's first finger to 7 or 16. Both fingers have an
  equality constraint. Actuator names match the resolver.
- Bimanual IK accepts both V1 end effector sites at the `home` pose and passes
  a 0.022 m gripper value through to its 16 element output.
- The V1 `front_camera` rendered a JPEG through the mono output at 640 × 480
  using EGL. These checks did not exercise the Quest or a full Dora graph.
- The V1 and V2 models give joint 5 opposite local axes: V1 `[0, 0, 1]`,
  V2 `[0, 0, -1]`. Both have zero model reference and approximately ±π/2
  limits. Their end effector sites have different local quaternions: V1
  `[0, 1, 0, 0]`, V2 `[1, 0, 0, 0]`. IK and rendering use the V1 sites
  directly; no additional frame or joint 5 transform has been introduced.

## Before any hardware use

The current `robot-cell.yaml` and `robot-pedestal.yaml` use V2 driver
configurations and must not be selected for this V1 robot. A V1 configuration
requires measured motor IDs and CAN interface assignments for each arm,
motor types, joint zero offsets in the existing firmware calibration,
physical joint limits, gripper position conversion (motor radians versus
MJCF finger meters), safe gains, and startup/stop positions. The MJCF limits
alone do not establish these hardware values. No V1 hardware configuration
or activation is provided yet.

WebXR's 0.25 s pose timeout stops publishing targets after tracking is lost;
it does not actively stop a motor. Verify command watchdog behavior, joint
limits, and emergency stop with the V1 driver before connecting hardware.
Do not change motor firmware or zero calibration for this simulation work.
