#!/usr/bin/env python3
"""Request one OpenArm V1 encoder snapshot over Classical CAN."""

import argparse
import time

import openarm_can as can

MOTOR_TYPES = (
    can.MotorType.DM8009,
    can.MotorType.DM8009,
    can.MotorType.DM4340,
    can.MotorType.DM4340,
    can.MotorType.DM4310,
    can.MotorType.DM4310,
    can.MotorType.DM4310,
    can.MotorType.DM4310,
)
INTERFACES = {"left": "can1", "right": "can0"}


def read_positions(side: str) -> bool:
    interface = INTERFACES[side]
    bus = can.OpenArm(interface, False)
    # Omitting control_modes prevents init_arm_motors from writing register 10.
    bus.init_arm_motors(MOTOR_TYPES, list(range(1, 9)), list(range(0x11, 0x19)))
    bus.set_callback_mode_all(can.CallbackMode.STATE)
    arm = bus.get_arm()

    bus.refresh_all()
    deadline = time.monotonic() + 0.1
    while time.monotonic() < deadline:
        bus.recv_all(5_000)
        if all(arm.get_link_stats(i).responses for i in range(len(MOTOR_TYPES))):
            break

    success = True
    for i, motor in enumerate(arm.get_motors()):
        label = f"{side} {interface} motor {i + 1}"
        if arm.get_link_stats(i).responses == 0:
            print(f"{label}: no reply")
            success = False
            continue
        status = can.motor_error_to_string(motor.get_error_code())
        print(f"{label}: {motor.get_position():+.6f} rad  {status}")
        success = success and status == "DISABLED"
    return success


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("side", choices=INTERFACES, help="physical arm to query")
    args = parser.parse_args()
    return 0 if read_positions(args.side) else 1


if __name__ == "__main__":
    raise SystemExit(main())
