#!/usr/bin/env python3
"""
One-command Raspberry Pi Pico W flasher for macOS:
1. If `/Volumes/RPI-RP2` is mounted (BOOTSEL mode), copies official MicroPython RPI_PICO_W.uf2
   and waits for the Pico W to reboot as a USB serial port (`/dev/cu.usbmodem*`).
2. Uploads `firmware/sync_trigger/main.py` via `mpremote`, soft-resets the Pico W,
   and verifies the live 100 Hz hardware PWM heartbeat on GP15!
"""
from __future__ import annotations

import glob
import os
import shutil
import subprocess
import sys
import time
from pathlib import Path

import serial

ROOT = Path(__file__).resolve().parent.parent
UF2_PATH = ROOT / "firmware" / "RPI_PICO_W.uf2"
MAIN_PY = ROOT / "firmware" / "sync_trigger" / "main.py"
MPREMOTE = ROOT / ".venv" / "bin" / "mpremote"
RPI_VOL = Path("/Volumes/RPI-RP2")


def find_pico_port() -> str | None:
    ports = sorted(glob.glob("/dev/cu.usbmodem*"))
    return ports[0] if ports else None


def main() -> int:
    if RPI_VOL.exists():
        if not UF2_PATH.exists():
            print(f"ERROR: Missing MicroPython UF2 at {UF2_PATH}")
            return 1
        print(f"Found Pico W in BOOTSEL mode at {RPI_VOL}. Flashing {UF2_PATH.name}...")
        shutil.copy2(UF2_PATH, RPI_VOL / UF2_PATH.name)
        print("UF2 copied! Waiting for Pico W to reboot into MicroPython...")
        for _ in range(30):
            time.sleep(0.5)
            port = find_pico_port()
            if port and not RPI_VOL.exists():
                time.sleep(1.0)
                break
    else:
        print("No /Volumes/RPI-RP2 mass-storage drive detected — checking for already-flashed Pico W serial port...")

    port = find_pico_port()
    if not port:
        print("\nPico W not found yet!")
        print("To flash a brand-new Pico W:")
        print("  1. Hold down the white BOOTSEL button on the Pico W.")
        print("  2. While holding it, plug the Micro-USB cable into your MacBook.")
        print("  3. Release BOOTSEL — wait 2 seconds, then re-run this script!")
        return 1

    print(f"Connected to Pico W MicroPython on {port}. Uploading {MAIN_PY.name}...")
    subprocess.run([str(MPREMOTE), "connect", port, "fs", "cp", str(MAIN_PY), ":main.py"], check=True)
    subprocess.run([str(MPREMOTE), "connect", port, "reset"], check=True)
    time.sleep(1.5)

    # Re-locate port after soft/hard reset and read live SYNC_STATUS heartbeat
    port = find_pico_port() or port
    print(f"Verifying 100 Hz hardware PWM heartbeat on {port}...")
    with serial.Serial(port, 115200, timeout=2.5) as ser:
        ser.write(b"STATUS\n")
        for _ in range(5):
            line = ser.readline().decode("utf-8", errors="ignore").strip()
            if line:
                print("  Pico W ->", line)
            if "SYNC_STATUS,en=1,hz=100" in line:
                print("\nSUCCESS! Pico W is live and pulsing 100 Hz 3.3V hardware PWM on GP15 (Pin 20)!")
                print("You should see the onboard green LED blinking steadily at 1 Hz.")
                return 0

    print("\nUploaded main.py! Check that the green LED on the Pico W is blinking at 1 Hz.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
