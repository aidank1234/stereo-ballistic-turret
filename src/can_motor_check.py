#!/usr/bin/env python3
"""
Bench Bring-Up Tool for DSD TECH SH-C31G (gs_usb) + MyActuator RMD-X6 V2 Motors.

Run this BEFORE bolting motors into the printed U-Yoke (with red E-Stop in reach!):
  1. Scan CAN bus IDs 1..4 at 1 Mbps (both brand-new motors ship as ID=1 — plug ONE at a time first!)
  2. Print live motor temperature, current, and encoder angle
  3. Optional gentle ±10 deg slow jog (`--jog 1`) to verify output-shaft scaling (1:1 vs 6:1) safely!

Usage:
  .venv/bin/python src/can_motor_check.py --scan
  .venv/bin/python src/can_motor_check.py --jog 1 --deg 10 --speed 30
"""
from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from src.turret_control.rmd_x6 import PythonCanTransport, RMDX6Driver


def main() -> int:
    ap = argparse.ArgumentParser(description="DSD TECH SH-C31G + RMD-X6 V2 Bench Tester")
    ap.add_argument("--scan", action="store_true", help="Scan motor IDs 1..4 on CAN 1 Mbps")
    ap.add_argument("--jog", type=int, default=0, help="Gently jog specified motor ID (e.g. --jog 1)")
    ap.add_argument("--deg", type=float, default=10.0, help="Relative jog angle in deg (default 10.0)")
    ap.add_argument("--speed", type=float, default=30.0, help="Slow bench speed limit in dps (default 30)")
    ap.add_argument("--gear-ratio", type=float, default=1.0, help="Set 6.0 if V2 batch uses rotor-angle scaling")
    args = ap.parse_args()

    print("Connecting to DSD TECH SH-C31G (gs_usb) / CANable at 1 Mbps...")
    bus = PythonCanTransport.auto_connect(bitrate=1_000_000)
    print("CAN adapter connected!")

    try:
        if args.scan or args.jog == 0:
            found = []
            for mid in (1, 2, 3, 4):
                drv = RMDX6Driver(bus, motor_id=mid, gear_ratio=args.gear_ratio, v2_enable=True)
                st = drv.read_status()
                if st is not None:
                    mt = drv.read_multiturn_angle_deg()
                    print(f"  FOUND Motor ID={mid} (Tx=0x{drv.tx_id:X}): temp={st.temp_c}C, iq={st.torque_current_a}A, enc={st.angle_deg}deg, multi={mt}")
                    found.append(mid)
            if not found:
                print("  No motors replied on IDs 1..4. Check 24V power, E-Stop twisted UP, H-to-H / L-to-L wiring, and 120-ohm termination.")
        if args.jog > 0:
            drv = RMDX6Driver(bus, motor_id=args.jog, gear_ratio=args.gear_ratio, v2_enable=True)
            st0 = drv.read_status()
            a0 = drv.read_multiturn_angle_deg()
            if st0 is None or a0 is None:
                print(f"ERROR: Motor ID={args.jog} did not respond.")
                return 1
            print(f"Enabling Motor ID={args.jog} (start angle = {a0:.2f} deg). Jogging +{args.deg:.1f} deg at {args.speed:.0f} dps...")
            drv.enable()
            drv.set_position_deg(a0 + args.deg, max_speed_dps=args.speed)
            time.sleep(max(1.2, abs(args.deg) / max(5.0, args.speed) + 0.6))
            a1 = drv.read_multiturn_angle_deg()
            print(f"  After +{args.deg:.1f} deg cmd -> angle = {a1:.2f} deg (delta = {(a1 - a0) if a1 is not None else 0:.2f} deg)")
            print(f"Returning to start angle ({a0:.2f} deg)...")
            drv.set_position_deg(a0, max_speed_dps=args.speed)
            time.sleep(max(1.2, abs(args.deg) / max(5.0, args.speed) + 0.6))
            drv.shutdown_torque()
            print("Motor torque safely shut down (0x80).")
    finally:
        bus.shutdown()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
