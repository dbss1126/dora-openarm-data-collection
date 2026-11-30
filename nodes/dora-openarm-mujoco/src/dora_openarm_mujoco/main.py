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

"""
dora-openarm-mujoco — MuJoCo simulation node for OpenArm bimanual
========================================================================

This dora node simulates the OpenArm bimanual in MuJoCo.  It replaces
the physical follower arms and cameras in a dataflow, accepting joint-position
commands and publishing arm observations and JPEG camera frames.

Dataflow configuration
----------------------
Minimal (headless, no cameras)::

    - id: openarm-mujoco
      build: pip install -e .
      path: dora-openarm-mujoco
      args: "--viewer ..."
      inputs:
        move_position_right: leader/follower_position_right
        move_position_left:  leader/follower_position_left
        request_position: dora/timer/millis/4
      outputs:
        - status
        - position_right
        - position_left

Inputs
------
move_position_right / move_position_left : float32[8] or struct{qpos: float32[8]}
    Target joint positions for each arm: joints 1–7 followed by the gripper
    finger joint.  Accepts either a plain float32 array or a StructArray
    with a ``qpos`` or ``new_position`` field.

pose_right / pose_left : float32[8]
    VR controller pose as [x, y, z, qw, qx, qy, qz, gripper], expressed in the
    ``--origin-frame`` frame (default: the scene's ``arm_origin`` site).  Only
    used for the ``--debug-frames`` overlay; ignored otherwise.

button_x : bool[1]
    X button state from the VR controller.  On press every scene joint
    (anything other than the arms) is snapped back to the ``--keyframe``
    pose (default: ``home``): freejoint objects as well as articulated
    fixtures such as drawers and doors.  With ``--randomize-objects``
    the freejoint objects land at a randomized pose instead.
    The trigger is edge-detected: the button must be released before the
    next reset can fire.

request_position : any
    Sample both arms and publish canonical position outputs only. The payload
    is ignored. ``observation_timestamp`` records the snapshot time in Unix
    nanoseconds. Request metadata is preserved except for ``timestamp``, which
    Dora supplies for the output message. No prior command is needed.

request_state : any
    Sample both arms and publish canonical state outputs only. The payload
    is ignored. ``observation_timestamp`` records the snapshot time in Unix
    nanoseconds shared by all outputs of the request. Request metadata is
    preserved except for ``timestamp``, which Dora supplies for each output.
    No prior command is needed.
    Arm observations are published only in response to these request inputs.

Outputs
-------
status : string["ready"]
    Published once on startup so downstream nodes know the sim is live.

position_right / position_left : struct{qpos: float32[8]}
    Joint positions sampled on each ``request_position`` event.

state_right / state_left : struct{qpos, qvel, qtorque, tmos, trotor, motor_status, bus}
    Eight-motor state sampled on each ``request_state`` event: joints 1-7 then
    finger_joint1. Positions, velocities, and generalized actuator forces come
    from MuJoCo; the two temperature arrays are int32 zeros. Motor status is
    ENABLED for existing joints or SILENT for missing joints. Bus diagnostics
    are simulation placeholders: carrier is true and all fault counters are zero.

camera_wrist_right / camera_wrist_left / camera_head_left / camera_head_right / camera_ceiling : uint8[N]
    JPEG-encoded frames at ~30 Hz.  Only published when ``--render`` is set.
    Each output carries ``metadata={"encoding": "jpeg"}``.

CLI arguments (set via ``args:`` in the dataflow YAML)
--------------------------------------------------------
Every argument's default can also be set via an environment variable named
``DORA_OPENARM_MUJOCO_`` + the upper-cased argument name (e.g. ``--keyframe``
→ ``DORA_OPENARM_MUJOCO_KEYFRAME``).  Boolean flags accept ``1/0``,
``true/false``, ``yes/no`` and ``on/off``; ``DORA_OPENARM_MUJOCO_VIEWER``
additionally accepts an FPS number.  Explicit CLI arguments override the
environment; boolean flags gain a ``--no-*`` form (e.g. ``--no-render``,
``--no-viewer``) to turn an environment-enabled option back off.

--xml PATH
    MJCF scene file.  Defaults to the bundled openarm_cell scene.

--scene NAME
    Bundled scene to load when --xml is not set.  Choices: {cell, demo, pedestal}.

--keyframe NAME  (default: "home")
    Name of the keyframe in the MJCF to reset to on startup.

--randomize-objects [RANGE_M]
    Randomize freejoint scene objects (e.g. cubes) on startup and on each
    ``button_x`` reset: uniform xy offset within ±RANGE_M metres of the
    keyframe pose plus a uniform yaw about the vertical axis.  z and
    articulated fixtures (drawers, doors) are unchanged.  RANGE_M defaults
    to 0.05 when the flag is given without a value.

--enable-collision
    Enable contact/collision detection.  Disabled by default for speed and
    to avoid unexpected joint-locking during teleoperation.

--ctrl
    Write incoming positions to ``data.ctrl`` and advance the physics
    simulation (``mj_step``).  The default is to write directly to
    ``data.qpos`` (``mj_forward`` only), which is faster and kinematically
    exact but ignores actuator dynamics.

--viewer [FPS]
    Open the interactive MuJoCo viewer window (default: off).  When FPS is
    omitted, the target simulation loop frame rate defaults to 30 Hz.  This
    also sets viewer sync, camera publish checks, and control stepping cadence;
    in --ctrl mode the effective cadence is snapped to the MuJoCo timestep.

--render
    Enable offscreen camera rendering and publish JPEG frames.  Adds latency;
    leave off if cameras are not needed.

--debug-frames
    Draw the VR controller coordinate frames as coloured arrows in the viewer.
    Only visible when ``--viewer`` is also set.

--origin-frame NAME  (default: "arm_origin")
    Frame incoming ``pose_right``/``pose_left`` are relative to.  The overlay
    composes each pose with this frame's live world pose before drawing, and
    the reference axes are drawn at the frame.  Pass ``world`` for raw
    world-frame poses.  If the frame is missing from the loaded scene a
    warning is printed and poses are treated as world-frame.

--origin-frame-type {body,site,geom}  (default: "site")
    MuJoCo object type of ``--origin-frame``.
"""

import argparse
import math
import os
import signal
import sys
import threading
import time
import traceback

import cv2
import dora
import mujoco
import mujoco.viewer
import numpy as np
import openarm_mujoco.v2 as openarm_mujoco
import pyarrow as pa
from openarm_mujoco.v2 import JointResolver

from dora_openarm_mujoco._draw import (
    compose_pose,
    draw_frame,
    draw_world_frame,
    origin_world_pose,
)

_SCENE_RESOLVERS = {
    "cell": openarm_mujoco.openarm_cell_xml,
    "demo": openarm_mujoco.openarm_demo_xml,
    "pedestal": openarm_mujoco.openarm_pedestal_xml,
}
_DEFAULT_SCENE = "cell"
_DEFAULT_VIEWER_FPS = 30.0

_DEFAULT_ORIGIN_FRAME = "arm_origin"
_DEFAULT_ORIGIN_FRAME_TYPE = "site"

# Sentinel --origin-frame value: no origin frame, poses stay world-relative.
_WORLD_FRAME = "world"

_FRAME_OBJ = {
    "body": mujoco.mjtObj.mjOBJ_BODY,
    "site": mujoco.mjtObj.mjOBJ_SITE,
    "geom": mujoco.mjtObj.mjOBJ_GEOM,
}

# Arm control rate (matches quittable-tick-leader: 2ms = 500Hz)
_ARM_HZ = 500
_ARM_DT = 1.0 / _ARM_HZ

# Camera rendering rate (matches quittable-tick-camera: 33ms ≈ 30Hz)
_CAM_HZ = 30
_CAM_DT = 1.0 / _CAM_HZ
_JPEG_QUALITY = 90

_CAMERAS = [
    "camera_wrist_right",
    "camera_wrist_left",
    "camera_head_left",
    "camera_head_right",
    "camera_ceiling",
]

# Maps dora input IDs to arm sides for position events.
_ARM_INPUT_SIDES = {"move_position_right": "right", "move_position_left": "left"}

_QPOS_TYPE = pa.struct([("qpos", pa.list_(pa.float32()))])
_BUS_TYPE = pa.struct(
    [
        ("carrier", pa.bool_()),
        ("bus_off", pa.int64()),
        ("error_passive", pa.int64()),
        ("error_warning", pa.int64()),
        ("ack_error", pa.int64()),
        ("tx_overflow", pa.int64()),
        ("rx_overflow", pa.int64()),
        ("net_down", pa.int64()),
    ]
)
_STATE_TYPE = pa.struct(
    [
        ("qpos", pa.list_(pa.float32())),
        ("qvel", pa.list_(pa.float32())),
        ("qtorque", pa.list_(pa.float32())),
        ("tmos", pa.list_(pa.int32())),
        ("trotor", pa.list_(pa.int32())),
        ("motor_status", pa.list_(pa.string())),
        ("bus", _BUS_TYPE),
    ]
)


# ── helpers ────────────────────────────────────────────────────────────────────


def extract_values(value: pa.Array, key: str) -> np.ndarray:
    """Read `key` from a length-1 StructArray, or a flat array as-is."""
    if pa.types.is_struct(value.type):
        value = value.field(key)[0].values
    return np.array(value, dtype=np.float32)


def _lock(viewer, fallback: threading.Lock):
    """Return viewer.lock() when the viewer is active, otherwise the fallback lock."""
    if viewer is not None:
        return viewer.lock()
    return fallback


# ── observation extraction ─────────────────────────────────────────────────────


def _get_arm_joint_ids(model: mujoco.MjModel, side: str) -> list[int]:
    """Resolve joints 1-7 and finger_joint1 in driver order."""
    joint_names = [f"openarm_{side}_joint{i}" for i in range(1, 8)]
    joint_names.append(f"openarm_{side}_finger_joint1")
    return [
        mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, name)
        for name in joint_names
    ]


def _get_arm_qpos(model: mujoco.MjModel, data: mujoco.MjData, side: str) -> np.ndarray:
    """Extract current joint positions (7 arm + 1 gripper = 8 elements)."""
    qpos = np.zeros(8, dtype=np.float32)
    for index, joint_id in enumerate(_get_arm_joint_ids(model, side)):
        if joint_id >= 0:
            qpos[index] = data.qpos[model.jnt_qposadr[joint_id]]
    return qpos


def _get_arm_state(
    model: mujoco.MjModel,
    data: mujoco.MjData,
    side: str,
) -> dict[str, object]:
    """Extract a canonical eight-motor state snapshot for one arm."""
    qpos = np.zeros(8, dtype=np.float32)
    qvel = np.zeros(8, dtype=np.float32)
    qtorque = np.zeros(8, dtype=np.float32)
    motor_status = ["SILENT"] * 8
    for index, joint_id in enumerate(_get_arm_joint_ids(model, side)):
        if joint_id < 0:
            continue
        motor_status[index] = "ENABLED"
        qpos_address = model.jnt_qposadr[joint_id]
        dof_address = model.jnt_dofadr[joint_id]
        qpos[index] = data.qpos[qpos_address]
        qvel[index] = data.qvel[dof_address]
        qtorque[index] = data.qfrc_actuator[dof_address]

    return {
        "qpos": qpos,
        "qvel": qvel,
        "qtorque": qtorque,
        "tmos": np.zeros(8, dtype=np.int32),
        "trotor": np.zeros(8, dtype=np.int32),
        "motor_status": motor_status,
        # No CAN bus is simulated; report healthy placeholders.
        "bus": {
            "carrier": True,
            "bus_off": 0,
            "error_passive": 0,
            "error_warning": 0,
            "ack_error": 0,
            "tx_overflow": 0,
            "rx_overflow": 0,
            "net_down": 0,
        },
    }


# ── scene-object reset ─────────────────────────────────────────────────────────


# Per joint type: (qpos width, qvel width).
_JOINT_WIDTHS = {
    mujoco.mjtJoint.mjJNT_FREE: (7, 6),
    mujoco.mjtJoint.mjJNT_BALL: (4, 3),
    mujoco.mjtJoint.mjJNT_SLIDE: (1, 1),
    mujoco.mjtJoint.mjJNT_HINGE: (1, 1),
}


def _find_scene_joint_addrs(
    model: mujoco.MjModel,
) -> list[tuple[slice, slice, str, mujoco.mjtJoint]]:
    """Find joints belonging to non-arm bodies.

    Returns a list of ``(qpos_slice, qvel_slice, name, joint_type)`` covering
    freejoint objects and articulated fixtures (drawers, doors, ...).  Bodies
    whose name starts with ``openarm_`` are skipped so the arms are never
    teleported.
    """
    addrs: list[tuple[slice, slice, str, mujoco.mjtJoint]] = []
    for jnt_id in range(model.njnt):
        body_id = int(model.jnt_bodyid[jnt_id])
        body_name = mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_BODY, body_id) or ""
        if body_name.startswith("openarm_"):
            continue
        jnt_type = mujoco.mjtJoint(model.jnt_type[jnt_id])
        nq, nv = _JOINT_WIDTHS[jnt_type]
        qpos_adr = int(model.jnt_qposadr[jnt_id])
        qvel_adr = int(model.jnt_dofadr[jnt_id])
        name = mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_JOINT, jnt_id) or body_name
        addrs.append(
            (
                slice(qpos_adr, qpos_adr + nq),
                slice(qvel_adr, qvel_adr + nv),
                name,
                jnt_type,
            )
        )
    return addrs


def _randomize_free_qpos(
    center: np.ndarray, range_m: float, rng: np.random.Generator
) -> np.ndarray:
    """Perturb a freejoint qpos ``[x, y, z, qw, qx, qy, qz]`` around ``center``.

    x/y get a uniform offset within ±range_m, z is kept, and the orientation
    is composed with a uniform yaw about the world vertical axis.
    """
    out = np.array(center, dtype=np.float64)
    out[:2] += rng.uniform(-range_m, range_m, size=2)
    yaw = rng.uniform(-np.pi, np.pi)
    q_yaw = np.array([math.cos(yaw / 2), 0.0, 0.0, math.sin(yaw / 2)])
    q_new = np.empty(4)
    mujoco.mju_mulQuat(q_new, q_yaw, out[3:7])
    out[3:7] = q_new
    return out


def _reset_scene_objects(
    model: mujoco.MjModel,
    data: mujoco.MjData,
    key_id: int,
    addrs: list[tuple[slice, slice, str, mujoco.mjtJoint]],
    randomize_range: float | None = None,
    rng: np.random.Generator | None = None,
) -> None:
    """Snap each scene joint (arms excluded) back to its keyframe pose.

    When ``randomize_range`` is set, freejoint objects additionally get a
    uniform xy offset within ±randomize_range metres and a uniform yaw; z and
    articulated fixtures stay at the keyframe pose.  Scenes without the
    keyframe fall back to the model default pose (``qpos0``) as the center.
    """
    if not addrs or (key_id < 0 and randomize_range is None):
        return
    for qpos_sl, qvel_sl, _, jnt_type in addrs:
        center = (
            model.key_qpos[key_id, qpos_sl] if key_id >= 0 else model.qpos0[qpos_sl]
        )
        if randomize_range is not None and jnt_type == mujoco.mjtJoint.mjJNT_FREE:
            data.qpos[qpos_sl] = _randomize_free_qpos(center, randomize_range, rng)
        else:
            data.qpos[qpos_sl] = center
        data.qvel[qvel_sl] = 0.0
    mujoco.mj_forward(model, data)


# ── offscreen camera rendering ─────────────────────────────────────────────────


class CameraRenderer:
    """Offscreen renderer for MuJoCo cameras. Renders to JPEG bytes."""

    def __init__(
        self,
        model: mujoco.MjModel,
        jpeg_quality: int = 90,
        camera_sources: dict[str, str] | None = None,
    ):
        self.jpeg_quality = jpeg_quality
        self.cam_ids: dict[str, int] = {}
        self.renderers: dict[str, mujoco.Renderer] = {}

        cam_resolutions: dict[str, tuple[int, int]] = {}
        camera_sources = camera_sources or {}
        for cam_name in _CAMERAS:
            source_name = camera_sources.get(cam_name, cam_name)
            cam_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_CAMERA, source_name)
            if cam_id < 0:
                print(f"[camera] Warning: camera '{source_name}' not found in model")
                continue
            self.cam_ids[cam_name] = cam_id
            res = model.cam_resolution[cam_id]  # [width, height]
            # MJCF cameras without a resolution compile to 1x1 in MuJoCo.
            cam_resolutions[cam_name] = (
                (int(res[0]), int(res[1]))
                if min(res) > 1
                else (640, 480)
            )

        if cam_resolutions:
            max_w = max(w for w, _ in cam_resolutions.values())
            max_h = max(h for _, h in cam_resolutions.values())
            model.vis.global_.offwidth = max(model.vis.global_.offwidth, max_w)
            model.vis.global_.offheight = max(model.vis.global_.offheight, max_h)

        for cam_name, (w, h) in cam_resolutions.items():
            try:
                self.renderers[cam_name] = mujoco.Renderer(model, height=h, width=w)
                print(f"[camera] '{cam_name}' renderer: {w}x{h}")
            except Exception as e:
                print(
                    f"[camera] ERROR: could not initialize renderer for '{cam_name}': {e}"
                )

    def render_all(self, data: mujoco.MjData) -> dict[str, bytes]:
        images = {}
        for cam_name, renderer in self.renderers.items():
            renderer.update_scene(data, camera=self.cam_ids[cam_name])
            rgb = renderer.render()
            bgr = cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)
            ok, buf = cv2.imencode(
                ".jpg", bgr, [cv2.IMWRITE_JPEG_QUALITY, self.jpeg_quality]
            )
            if ok:
                images[cam_name] = buf.tobytes()
        return images

    def close(self) -> None:
        for renderer in self.renderers.values():
            renderer.close()
        self.renderers.clear()


class CameraScheduler:
    """Throttles camera renders to _CAM_HZ and publishes JPEG frames via dora."""

    def __init__(self, renderer: CameraRenderer, node: dora.Node, data: mujoco.MjData):
        self._renderer = renderer
        self._node = node
        self._data = data
        self._next = time.perf_counter() + _CAM_DT

    def tick(self, lock_fn) -> None:
        if time.perf_counter() < self._next:
            return
        with lock_fn():
            images = self._renderer.render_all(self._data)
        for cam_name, jpeg_bytes in images.items():
            self._node.send_output(
                cam_name,
                pa.array(np.frombuffer(jpeg_bytes, dtype=np.uint8), type=pa.uint8()),
                metadata={"encoding": "jpeg"},
            )
        self._next += _CAM_DT

    def close(self) -> None:
        self._renderer.close()


# ── arm event handler ──────────────────────────────────────────────────────────


def _handle_arm(
    side: str,
    values: np.ndarray,
    model: mujoco.MjModel,
    data: mujoco.MjData,
    mapper: JointResolver,
    viewer,
    data_lock: threading.Lock,
    use_ctrl: bool,
) -> None:
    with _lock(viewer, data_lock):
        if use_ctrl:
            mapper.set_ctrl(data.ctrl, values, side)
        else:
            mapper.set_qpos(data.qpos, values, side)
            mujoco.mj_forward(model, data)


# ── dora event loop (background thread) ───────────────────────────────────────


def _run_dora(
    node: dora.Node,
    model: mujoco.MjModel,
    data: mujoco.MjData,
    mapper: JointResolver,
    viewer,
    data_lock: threading.Lock,
    stop_event: threading.Event,
    reset_key_id: int,
    object_addrs: list[tuple[slice, slice, str, mujoco.mjtJoint]],
    randomize_range: float | None = None,
    rng: np.random.Generator | None = None,
    origin_id: int | None = None,
    origin_type: str = _DEFAULT_ORIGIN_FRAME_TYPE,
    use_ctrl: bool = False,
    debug_frames: bool = False,
) -> None:
    print("[dora] Event loop started.")
    pose_right: np.ndarray | None = None
    pose_left: np.ndarray | None = None
    button_x_prev = False

    try:
        for event in node:
            if stop_event.is_set():
                break
            if event["type"] != "INPUT":
                continue

            eid = event["id"]

            if eid in _ARM_INPUT_SIDES:
                value = event["value"]

                if isinstance(value, pa.StructArray):
                    names = value.type.names
                    if "qpos" in names:
                        value = extract_values(value, "qpos")
                    else:
                        value = np.array(value.field("new_position"), dtype=np.float32)
                values = np.array(value, dtype=np.float32)
                if values.shape == (8,):
                    _handle_arm(
                        _ARM_INPUT_SIDES[eid],
                        values,
                        model,
                        data,
                        mapper,
                        viewer,
                        data_lock,
                        use_ctrl,
                    )
            elif eid == "request_position":
                with _lock(viewer, data_lock):
                    positions = {
                        side: _get_arm_qpos(model, data, side)
                        for side in ("right", "left")
                    }
                    snapshot_timestamp = time.time_ns()
                metadata = dict(event.get("metadata", {}))
                metadata.pop("timestamp", None)
                metadata["observation_timestamp"] = snapshot_timestamp
                for side, qpos in positions.items():
                    node.send_output(
                        f"position_{side}",
                        pa.array([{"qpos": qpos}], type=_QPOS_TYPE),
                        metadata=metadata,
                    )
            elif eid == "request_state":
                with _lock(viewer, data_lock):
                    states = {
                        side: _get_arm_state(model, data, side)
                        for side in ("right", "left")
                    }
                    snapshot_timestamp = time.time_ns()
                metadata = dict(event.get("metadata", {}))
                metadata.pop("timestamp", None)
                metadata["observation_timestamp"] = snapshot_timestamp
                for side, state in states.items():
                    node.send_output(
                        f"state_{side}",
                        pa.array([state], type=_STATE_TYPE),
                        metadata=metadata,
                    )
            elif eid == "pose_right":
                pose_right = extract_values(event["value"], "pose")[:7]
            elif eid == "pose_left":
                pose_left = extract_values(event["value"], "pose")[:7]
            elif eid == "button_x":
                pressed = bool(np.asarray(event["value"]).reshape(-1)[0])
                if pressed and not button_x_prev:
                    with _lock(viewer, data_lock):
                        _reset_scene_objects(
                            model,
                            data,
                            reset_key_id,
                            object_addrs,
                            randomize_range,
                            rng,
                        )
                    names = (
                        ", ".join(name for _, _, name, _ in object_addrs) or "(none)"
                    )
                    mode = "randomized" if randomize_range is not None else "reset"
                    print(f"[reset] button_x pressed → {mode} objects: {names}")
                button_x_prev = pressed

            if viewer is not None and debug_frames:
                with viewer.lock():
                    scn = viewer.user_scn
                    scn.ngeom = 0
                    if origin_id is None:
                        draw_world_frame(scn)
                        draw_frame(scn, pose_right)
                        draw_frame(scn, pose_left)
                    else:
                        origin_pose = origin_world_pose(data, origin_id, origin_type)
                        draw_frame(scn, origin_pose, size=0.3)
                        for pose in (pose_right, pose_left):
                            if pose is not None:
                                draw_frame(scn, compose_pose(origin_pose, pose))

    finally:
        print("[dora] Event loop ended – signalling shutdown.")
        stop_event.set()


# ── physics + render loop ──────────────────────────────────────────────────────


def _run_loop(
    model: mujoco.MjModel,
    data: mujoco.MjData,
    lock_fn,  # callable: () → context manager
    stop_event: threading.Event,
    steps_per_frame: int,
    loop_dt: float,
    use_ctrl: bool,
    viewer=None,
    cam_scheduler: "CameraScheduler | None" = None,
) -> None:
    """Single physics/sync/camera loop used for both viewer and headless modes."""
    while not stop_event.is_set():
        if viewer is not None and not viewer.is_running():
            break
        t0 = time.perf_counter()

        if use_ctrl:
            with lock_fn():
                for _ in range(steps_per_frame):
                    mujoco.mj_step(model, data)

        if viewer is not None:
            viewer.sync()

        if cam_scheduler is not None:
            cam_scheduler.tick(lock_fn)

        elapsed = time.perf_counter() - t0
        if elapsed < loop_dt:
            time.sleep(loop_dt - elapsed)


# ── model setup ────────────────────────────────────────────────────────────────


def _resolve_origin_frame(model: mujoco.MjModel, args) -> int | None:
    """Resolve --origin-frame to a MuJoCo object ID, or None for world."""
    if args.origin_frame == _WORLD_FRAME:
        return None
    oid = mujoco.mj_name2id(
        model, _FRAME_OBJ[args.origin_frame_type], args.origin_frame
    )
    if oid < 0:
        print(
            f"[model] Warning: origin frame '{args.origin_frame}' "
            f"({args.origin_frame_type}) not found in scene - "
            "treating poses as world-frame."
        )
        return None
    return oid


def _setup_model(
    args,
    rng: np.random.Generator,
) -> tuple[
    mujoco.MjModel,
    mujoco.MjData,
    JointResolver,
    int,
    list[tuple[slice, slice, str, mujoco.mjtJoint]],
    int | None,
]:
    xml_path = args.xml if args.xml is not None else _SCENE_RESOLVERS[args.scene]()
    print(f"[model] Loading scene: {xml_path}")
    model = mujoco.MjModel.from_xml_path(xml_path)
    data = mujoco.MjData(model)
    mapper = JointResolver(model)

    if not args.enable_collision:
        model.opt.disableflags |= mujoco.mjtDisableBit.mjDSBL_CONTACT
        print("[model] Collision (Contact) detection is DISABLED by default.")
    else:
        print("[model] Collision (Contact) detection is ENABLED.")

    cell_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_GEOM, "cell_vis")
    if cell_id >= 0:
        model.geom_rgba[cell_id, 3] = 0.2

    key_id = -1
    if args.keyframe:
        key_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_KEY, args.keyframe)
        if key_id >= 0:
            mujoco.mj_resetDataKeyframe(model, data, key_id)
        else:
            print(
                f"[model] Warning: keyframe '{args.keyframe}' not found, using defaults."
            )

    mujoco.mj_forward(model, data)

    if args.ctrl:
        mapper.set_ctrl(data.ctrl, _get_arm_qpos(model, data, "right"), "right")
        mapper.set_ctrl(data.ctrl, _get_arm_qpos(model, data, "left"), "left")

    object_addrs = _find_scene_joint_addrs(model)
    if object_addrs:
        names = ", ".join(name for _, _, name, _ in object_addrs)
        print(f"[model] Resettable scene joints: {names}")
    else:
        print("[model] No non-arm scene joints found – button_x reset will be a no-op.")

    if args.randomize_objects is not None:
        print(
            f"[model] Object randomization enabled: "
            f"xy ±{args.randomize_objects:g} m, yaw ±180°."
        )
        _reset_scene_objects(
            model, data, key_id, object_addrs, args.randomize_objects, rng
        )

    origin_id = _resolve_origin_frame(model, args)
    if origin_id is not None:
        print(
            f"[model] Pose origin frame: '{args.origin_frame}' "
            f"({args.origin_frame_type})"
        )

    return model, data, mapper, key_id, object_addrs, origin_id


# ── argument parsing ───────────────────────────────────────────────────────────

# Every CLI argument's default can be set via an environment variable named
# _ENV_PREFIX + the upper-cased argument name (e.g. --origin-frame →
# DORA_OPENARM_MUJOCO_ORIGIN_FRAME).  Explicit CLI arguments always win.
_ENV_PREFIX = "DORA_OPENARM_MUJOCO_"

_TRUE_WORDS = ("1", "true", "yes", "on")
_FALSE_WORDS = ("", "0", "false", "no", "off")


def _positive_float(value: str) -> float:
    try:
        parsed = float(value)
    except ValueError as exc:
        raise argparse.ArgumentTypeError("must be a number") from exc
    if not math.isfinite(parsed) or parsed <= 0:
        raise argparse.ArgumentTypeError("must be a positive finite number")
    return parsed


def _env(name: str) -> str | None:
    return os.environ.get(_ENV_PREFIX + name)


def _env_error(name: str, message: str) -> SystemExit:
    return SystemExit(f"error: environment variable {_ENV_PREFIX}{name}: {message}")


def _env_str(name: str, fallback: str | None) -> str | None:
    value = _env(name)
    return fallback if value is None else value


def _env_choice(name: str, fallback: str, choices) -> str:
    value = _env(name)
    if value is None:
        return fallback
    if value not in choices:
        raise _env_error(name, f"must be one of {sorted(choices)}, got {value!r}")
    return value


def _env_bool(name: str) -> bool:
    value = _env(name)
    if value is None:
        return False
    lowered = value.strip().lower()
    if lowered in _TRUE_WORDS:
        return True
    if lowered in _FALSE_WORDS:
        return False
    raise _env_error(
        name, f"must be a boolean (1/0, true/false, yes/no, on/off), got {value!r}"
    )


def _env_viewer_fps(name: str) -> float | None:
    value = _env(name)
    if value is None:
        return None
    lowered = value.strip().lower()
    if lowered in ("", "0", "false", "no", "off"):
        return None
    if lowered in ("true", "yes", "on"):
        return _DEFAULT_VIEWER_FPS
    try:
        return _positive_float(value)
    except argparse.ArgumentTypeError as exc:
        raise _env_error(name, str(exc)) from exc


def _parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description="Viewer dora node – MuJoCo renderer with camera output for OpenArm"
    )
    p.add_argument(
        "--xml",
        default=_env_str("XML", None),
        help=(f"MJCF scene file. Overrides --scene when set. (env: {_ENV_PREFIX}XML)"),
    )
    p.add_argument(
        "--scene",
        choices=sorted(_SCENE_RESOLVERS),
        default=_env_choice("SCENE", _DEFAULT_SCENE, _SCENE_RESOLVERS),
        help=(
            "Bundled scene to load when --xml is not set "
            f"(default: {_DEFAULT_SCENE}; env: {_ENV_PREFIX}SCENE)"
        ),
    )
    p.add_argument(
        "--keyframe",
        "-k",
        default=_env_str("KEYFRAME", "home"),
        help=f"Initial keyframe name (default: home; env: {_ENV_PREFIX}KEYFRAME)",
    )
    p.add_argument(
        "--randomize-objects",
        nargs="?",
        const=0.05,
        default=None,
        type=_positive_float,
        metavar="RANGE_M",
        help=(
            "Randomize freejoint scene objects on startup and button_x reset: "
            "uniform xy offset within ±RANGE_M metres of the keyframe pose plus "
            "a uniform yaw; z and articulated fixtures are unchanged "
            "(default range when the value is omitted: 0.05)"
        ),
    )
    p.add_argument(
        "--enable-collision",
        action=argparse.BooleanOptionalAction,
        default=_env_bool("ENABLE_COLLISION"),
        help=(
            "Enable collision detection "
            f"(default: disabled; env: {_ENV_PREFIX}ENABLE_COLLISION)"
        ),
    )
    p.add_argument(
        "--ctrl",
        action=argparse.BooleanOptionalAction,
        default=_env_bool("CTRL"),
        help=(
            "Write data.ctrl targets and step physics instead of writing "
            f"data.qpos directly (env: {_ENV_PREFIX}CTRL)"
        ),
    )
    p.add_argument(
        "--viewer",
        nargs="?",
        const=_DEFAULT_VIEWER_FPS,
        default=_env_viewer_fps("VIEWER"),
        type=_positive_float,
        metavar="FPS",
        help=(
            "Open the interactive MuJoCo viewer window (default: off). "
            "Optionally set the target loop frame rate in Hz, which controls "
            "viewer sync, camera publish checks, and control stepping cadence; "
            "--ctrl mode snaps the effective cadence to the MuJoCo timestep "
            f"(default when omitted: {_DEFAULT_VIEWER_FPS:g}). "
            f"(env: {_ENV_PREFIX}VIEWER — true/false or an FPS number)"
        ),
    )
    p.add_argument(
        "--no-viewer",
        dest="viewer",
        action="store_const",
        const=None,
        help=f"Disable the viewer (overrides {_ENV_PREFIX}VIEWER)",
    )
    p.add_argument(
        "--render",
        action=argparse.BooleanOptionalAction,
        default=_env_bool("RENDER"),
        help=(
            "Enable offscreen camera rendering and publish images "
            f"(default: off; env: {_ENV_PREFIX}RENDER)"
        ),
    )
    p.add_argument(
        "--camera-head-right",
        default=_env_str("CAMERA_HEAD_RIGHT", "camera_head_right"),
        help="MuJoCo camera name published as camera_head_right.",
    )
    p.add_argument(
        "--debug-frames",
        action=argparse.BooleanOptionalAction,
        default=_env_bool("DEBUG_FRAMES"),
        help=(
            "Draw VR controller coordinate frames as overlays in the viewer "
            f"(default: off; env: {_ENV_PREFIX}DEBUG_FRAMES)"
        ),
    )
    p.add_argument(
        "--origin-frame",
        default=_env_str("ORIGIN_FRAME", _DEFAULT_ORIGIN_FRAME),
        help=(
            "Frame incoming pose_right/pose_left are relative to "
            f"(default: {_DEFAULT_ORIGIN_FRAME}; env: {_ENV_PREFIX}ORIGIN_FRAME). "
            f"Pass '{_WORLD_FRAME}' for raw world-frame poses."
        ),
    )
    p.add_argument(
        "--origin-frame-type",
        choices=sorted(_FRAME_OBJ),
        default=_env_choice(
            "ORIGIN_FRAME_TYPE", _DEFAULT_ORIGIN_FRAME_TYPE, _FRAME_OBJ
        ),
        help=(
            "Origin frame type "
            f"(default: {_DEFAULT_ORIGIN_FRAME_TYPE}; "
            f"env: {_ENV_PREFIX}ORIGIN_FRAME_TYPE)"
        ),
    )
    return p.parse_args()


# ── main ───────────────────────────────────────────────────────────────────────


def main() -> None:
    args = _parse_args()
    target_fps = args.viewer if args.viewer is not None else _DEFAULT_VIEWER_FPS

    stop_event = threading.Event()

    def _on_signal(sig, _frame):
        print(f"[main] Received signal {sig}, shutting down.")
        stop_event.set()

    signal.signal(signal.SIGINT, _on_signal)
    signal.signal(signal.SIGTERM, _on_signal)

    rng = np.random.default_rng()
    model, data, mapper, reset_key_id, object_addrs, origin_id = _setup_model(args, rng)
    frame_dt = 1.0 / target_fps
    steps_per_frame = max(1, math.ceil(frame_dt / model.opt.timestep))
    loop_dt = steps_per_frame * model.opt.timestep if args.ctrl else frame_dt
    effective_fps = 1.0 / loop_dt
    print(
        f"[loop] target_fps={target_fps:g}, effective_fps={effective_fps:g}, "
        f"model_timestep={model.opt.timestep:g}, "
        f"steps_per_frame={steps_per_frame}, loop_dt={loop_dt:g}"
    )

    node = dora.Node()
    node.send_output("status", pa.array(["ready"]))

    cam_scheduler: CameraScheduler | None = None
    if args.render:
        renderer = CameraRenderer(
            model,
            _JPEG_QUALITY,
            {"camera_head_right": args.camera_head_right},
        )
        print(f"[camera] Available cameras: {list(renderer.cam_ids.keys())}")
        cam_scheduler = CameraScheduler(renderer, node, data)

    data_lock = threading.Lock()

    if args.viewer is not None:
        with mujoco.viewer.launch_passive(model, data) as viewer:
            viewer.cam.azimuth = 0
            viewer.cam.elevation = -20
            viewer.cam.distance = 3.5
            viewer.cam.lookat[:] = [1.3, 0, 0.6]

            dora_thread = threading.Thread(
                target=_run_dora,
                args=(
                    node,
                    model,
                    data,
                    mapper,
                    viewer,
                    data_lock,
                    stop_event,
                    reset_key_id,
                    object_addrs,
                    args.randomize_objects,
                    rng,
                    origin_id,
                    args.origin_frame_type,
                    args.ctrl,
                    args.debug_frames,
                ),
                daemon=True,
            )
            dora_thread.start()
            _run_loop(
                model,
                data,
                viewer.lock,
                stop_event,
                steps_per_frame,
                loop_dt,
                args.ctrl,
                viewer=viewer,
                cam_scheduler=cam_scheduler,
            )

    else:
        print("[main] Running headless (no viewer window).")
        dora_thread = threading.Thread(
            target=_run_dora,
            args=(
                node,
                model,
                data,
                mapper,
                None,
                data_lock,
                stop_event,
                reset_key_id,
                object_addrs,
                args.randomize_objects,
                rng,
                origin_id,
                args.origin_frame_type,
                args.ctrl,
                args.debug_frames,
            ),
            daemon=True,
        )
        dora_thread.start()
        _run_loop(
            model,
            data,
            lambda: data_lock,
            stop_event,
            steps_per_frame,
            loop_dt,
            args.ctrl,
            cam_scheduler=cam_scheduler,
        )

    if cam_scheduler is not None:
        cam_scheduler.close()
    stop_event.set()
    dora_thread.join(timeout=2.0)
    print("[main] Shutdown complete.")


def cli_main() -> None:
    """Console entrypoint.

    MuJoCo/GLFW can segfault during Python interpreter teardown after the viewer
    has already closed cleanly. Exit the process after a successful shutdown so
    Dora observes the real result instead of a native finalizer crash.
    """
    exit_code = 0
    try:
        main()
    except SystemExit as exc:
        if exc.code is None:
            exit_code = 0
        elif isinstance(exc.code, int):
            exit_code = exc.code
        else:
            exit_code = 1
            try:
                print(exc.code, file=sys.stderr)
            except Exception:
                pass
    except KeyboardInterrupt:
        exit_code = 130
        try:
            traceback.print_exc()
        except Exception:
            pass
    except BaseException:
        exit_code = 1
        try:
            traceback.print_exc()
        except Exception:
            pass
    finally:
        for stream in (sys.stdout, sys.stderr):
            try:
                stream.flush()
            except Exception:
                pass
    os._exit(exit_code)


if __name__ == "__main__":
    cli_main()
