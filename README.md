# Data collection configurations for OpenArm with dora-rs

This repository provides data collection configurations for [OpenArm](https://openarm.dev/) with [dora-rs](https://dora-rs.ai/).

## Setup (PC)

Install [uv](https://docs.astral.sh/uv/getting-started/installation/) and Git,
then run the following from the repository root after cloning:

```bash
git submodule update --init --recursive
uv sync --locked
source .venv/bin/activate
```

Check setup
```bash
LEADER=dummy ROBOT=dummy scripts/dora-envsubst run dataflow.yaml --uv
```
then access ```http://localhost:8000``` locally

Setup Openarm V1 xml.
Clone from ```https://github.com/enactic/openarm_mujoco.git```
The folder structure will be
```
openarm-teleop/
├── dora-openarm-data-collection/
│   ├── modules/
│   │   └── leader-webxr.yaml
│   └── dataflow.yaml
└── openarm_mujoco/
    └── v1/
        └── openarm_bimanual.xml
```

## Setup (Meta quest)
In host PC, run to check local IP
```bash
hostname -I
```

In host PC, generate the TLS certificate

```bash
./nodes/dora-openarm-webxr/example/prepare_tls.sh "$(hostname).local"
```

In meta quest 3, access
```
https://{ip}:8443/
```

## Firewall error
allow access from local network
```bash
sudo ufw allow from 192.168.1.0/24 to any port 8443 proto tcp
```

if still blocked, temporarily allow UDP traffic specifically from Quest's IP
```bash
sudo ufw allow from 192.168.{Quest ip} to any proto udp
```

## Teleop Test
In host PC, run
```bash
LEADER=webxr ROBOT=mujoco scripts/dora-envsubst run dataflow.yaml --uv
```

### Choose an IK backend

The WebXR launch uses Mink by default. To try PyRoki with the V1 MuJoCo model,
install the optional dependencies and launch with `IK=pyroki`.

```bash
uv sync --locked --extra pyroki
source .venv/bin/activate
LEADER=webxr ROBOT=mujoco IK=pyroki scripts/dora-envsubst run dataflow.yaml --uv
```

Use `IK=mink` to switch back. For direct node invocation, pass
`--ik-backend {mink,pyroki}` to `dora-openarm-ik` with the corresponding robot
environment and model arguments.

PyRoki uses the same V1 control sites and joint limits as MuJoCo. It solves each
arm independently and favors joint postures close to the latest feedback.
The parallel gripper still uses the trigger.

Offline replay on the robot PC kept both solvers within the 20 ms IK period.
Across 181 matched reachable targets, PyRoki's warmed-up two-arm p95 solve time
was 2.04 ms (Mink 2.24 ms). PyRoki's p95 end-effector error was 0.02 mm and 0.007°.
The p95 elbow deviation from the joint trajectory used to generate the targets was
27.9 mm with PyRoki and 30.1 mm with Mink. The replay used each command as the
next encoder reading. A live Quest trial is still needed to judge teleoperation
feel and tracking.

Run the offline regression tests after installing the PyRoki extra.

```bash
python -m unittest discover -s nodes/dora-openarm-kinematics/tests -v
```

## OpenArm V1 hardware development

The V1 hardware graph also accepts the IK selector. Complete a Quest trial
with PyRoki in MuJoCo before selecting it for the physical arms.

The V1 hardware module uses Classical CAN at 1 Mbps with the motors' existing
`POS_VEL` mode. The right arm is on `can0` and the left arm is on `can1`.
The module uses the existing WebXR/V1 IK pipeline and no camera devices.

The V1 profile in `modules/openarm-v1-driver.yaml` is configured for this
supplier-calibrated unit. The joint limits come from the V1 bimanual MJCF. This unit
uses its existing supplier V1 motor zeros with zero additional software offset.
The owner confirmed the official V1 demo works. The gripper conversion uses
measured encoder endpoints and a linear fit. The eighth target and its feedback
position are finger travel in meters. Its reported torque is motor-side
telemetry. Firmware position/velocity loop gains are retained. The teleop
profile caps arm target slew and motor speed at 3.0 rad/s, gripper target
slew at 3 mm/s per finger, and the IK target lead at 1.0 rad per arm joint.
Edit `modules/openarm-v1-driver.yaml` and restart Dora to change them. The
lead is set by `v1_posvel.ik_joint_lead_rad`. Set the first seven entries of
both `v1_posvel.motor_speed_rad_s` and `joint_velocity_limits` to change the
arm speed. Homing has its own motor speed and slew settings. The driver's
0.25 rad command-jump check can still reject a large target. The raised
teleop caps still need a controlled hardware trial.

Launching the V1 dataflow keeps both arms stopped. The local UI's **Start Arm**
button enables both arms and shows **ZEROING** while all seven joints move
toward their existing 0° references. The grippers hold their opening within the
commanded range. A fully open gripper at 50 mm per finger returns to 44 mm.
Both arms must reach zero within 1° before either begins **HOMING**. Homing
moves J4 to the MuJoCo `home` keyframe's 90° angle and opens each finger to
44 mm. **Pause Arm** interrupts either phase.
Start within the configured startup feedback limits with the work envelope clear. Startup
uses feedback from both arms and checks each commanded segment for contacts in
the V1 model. Zeroing accepts up to 15° on the joints other than J4. These
startup moves use the existing encoder calibration.
Homing is capped at 0.45 rad/s for arm joints and 9 mm/s per finger. The driver
checks feedback and keeps the commissioning joint limits. An arm that fails to
reach home within 30 seconds reports **FAULTED**.

Once both arms show **STARTED**, bring the hand controllers near the robot's
starting end-effector poses, then release and squeeze the triggers to align.
On the next tracked frame, the physical V1 follows the same absolute WebXR
targets as MuJoCo. The grippers start following the triggers after release.
Use `V1_POSE_MAPPING=relative` to use measured-pose-relative tracking.
After a tracking gap the affected hand must re-align. The robot can continue
holding its last target, so use the physical emergency stop for unexpected
motion.

The V1-only Python dependencies load from `.v1-deps`. The modified Enactic
components are vendored in this repository. Build the CAN and driver packages
from their directories using the same Python ABI as the project environment,
a C++ compiler, and CLI11 development headers. With the project virtual
environment activated:

```bash
v1_wheels=$(mktemp -d)
uv build --wheel --out-dir "$v1_wheels" lib/openarm_can/python
uv pip install --target .v1-deps --no-deps "$v1_wheels"/openarm_can-*.whl ./lib/openarm_driver
LEADER=webxr ROBOT=v1 scripts/dora-envsubst validate dataflow.yaml
```

### Commissioning status

- Verified with simulated feedback: startup checks, command limits, and
  tracking-loss re-alignment.
- Confirmed by the operator on the physical robot: emergency-stop power cut,
  manual **Start Arm** and **Pause Arm**, and small-motion Quest tests on both
  arms using measured-pose alignment. Exiting the Quest session moved the
  aligned right arm back to `STARTED` while it held its position.
- Simultaneous small-motion WebXR teleop passed on the physical robot. The
  operator confirmed both arms followed together. The UI showed both arms
  `ALIGNED` during the run and `STOPPED` after pausing.
- The logs show separate startup refusals for missing POS_VEL readback and a
  left-arm pose outside the configured range.
