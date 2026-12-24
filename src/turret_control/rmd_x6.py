"""
MyActuator RMD-X6 CAN Bus Driver (macOS `slcan` + Linux `socketcan` + Offline Mock)
and Hard Safety Envelope + Watchdog Controller.

Protocol reference (MyActuator RMD-X V3/V4 standard 11-bit CAN @ 1 Mbps):
  Tx ID: 0x140 + motor_id   (Motor 1 = Pan -> 0x141, Motor 2 = Tilt -> 0x142)
  Rx ID: 0x240 + motor_id   (Motor 1 = Pan -> 0x241, Motor 2 = Tilt -> 0x242)
  Opcodes:
    0x80 : Motor Shutdown (torque off immediately)
    0x77 : Release Brake / Motor Enable
    0x9C : Read Motor Status 2 (temperature, iq current, speed dps, encoder)
    0xA2 : Closed-Loop Speed Control (0.01 dps/LSB)
    0xA4 : Closed-Loop Absolute Position Control with Max Speed Limit
           [0xA4, 0x00, maxSpeed_L, maxSpeed_H (uint16, 1 dps/LSB),
            pos_0, pos_1, pos_2, pos_3 (int32, 0.01 deg/LSB)]
"""
from __future__ import annotations

import os
import struct
import time
from dataclasses import dataclass, field
from typing import Optional, Protocol


class CanTransport(Protocol):
    def send(self, arb_id: int, data: bytes) -> None: ...
    def recv(self, timeout_s: float = 0.005) -> Optional[tuple[int, bytes]]: ...
    def shutdown(self) -> None: ...


class MockCanBus:
    """In-memory mock CAN bus for offline verification on MacBook before motors arrive."""

    def __init__(self):
        self.tx_log: list[tuple[float, int, bytes]] = []
        self._state_deg: dict[int, float] = {1: 0.0, 2: 25.0}
        self._enabled: dict[int, bool] = {1: False, 2: False}
        self._rx_queue: list[tuple[int, bytes]] = []

    def send(self, arb_id: int, data: bytes) -> None:
        assert len(data) == 8, f"CAN frame must be 8 bytes, got {len(data)}"
        self.tx_log.append((time.monotonic(), arb_id, data))
        motor_id = arb_id - 0x140
        opcode = data[0]
        if opcode == 0x80:
            self._enabled[motor_id] = False
            self._rx_queue.append((0x240 + motor_id, bytes([0x80, 0, 0, 0, 0, 0, 0, 0])))
        elif opcode == 0x77:
            self._enabled[motor_id] = True
            self._rx_queue.append((0x240 + motor_id, bytes([0x77, 0, 0, 0, 0, 0, 0, 0])))
        elif opcode == 0xA4:
            _op, _pad, _max_spd, pos_cdeg = struct.unpack("<BBHi", data)
            if self._enabled.get(motor_id, False):
                self._state_deg[motor_id] = pos_cdeg / 100.0
            # Build standard status echo [0xA4, temp_C, iq_L, iq_H, spd_L, spd_H, deg_L, deg_H]
            deg_int = int(round(self._state_deg.get(motor_id, 0.0)))
            resp = struct.pack("<Bbhhh", 0xA4, 32, 12, 0, deg_int)
            self._rx_queue.append((0x240 + motor_id, resp))
        elif opcode == 0xA2:
            _op, _pad1, _pad2, spd_cdps = struct.unpack("<BBHi", data)
            deg_int = int(round(self._state_deg.get(motor_id, 0.0)))
            resp = struct.pack("<Bbhhh", 0xA2, 30, 8, int(round(spd_cdps / 100.0)), deg_int)
            self._rx_queue.append((0x240 + motor_id, resp))
        elif opcode == 0x92:
            cdeg = int(round(self._state_deg.get(motor_id, 0.0) * 100.0))
            resp = struct.pack("<BBBBi", 0x92, 0, 0, 0, cdeg)
            self._rx_queue.append((0x240 + motor_id, resp))
        elif opcode == 0x9C:
            deg_int = int(round(self._state_deg.get(motor_id, 0.0)))
            resp = struct.pack("<Bbhhh", 0x9C, 32, 5, 0, deg_int)
            self._rx_queue.append((0x240 + motor_id, resp))

    def recv(self, timeout_s: float = 0.005) -> Optional[tuple[int, bytes]]:
        if self._rx_queue:
            return self._rx_queue.pop(0)
        return None

    def shutdown(self) -> None:
        pass


class ElmueSlcanTransport:
    """
    Native macOS/Linux serial transport for ElmueSoft Slcan 2.5 firmware (VID 0x16D0:0x117E).
    Works identically on BOTH DSD TECH SH-C31G (160 MHz, reset_per_tx=True workaround)
    and BIGTREETECH U2C V2.1 (60 MHz quartz, reset_per_tx=False) because it always uses
    standard bitrate command `S8` (1 Mbps) instead of clock-specific custom bit timings.
    """

    DEFAULT_DFU_FW = os.environ.get("SLCAN_DFU_FW", "")

    def __init__(
        self,
        port: Optional[str] = None,
        bitrate_cmd: str = "S8",
        reset_per_tx: Optional[bool] = None,
        auto_boot_dfu: bool = True,
    ):
        import subprocess
        import serial
        import serial.tools.list_ports as lp

        if port is None:
            port = self._find_elmue_port(lp)
            if port is None and auto_boot_dfu:
                # SH-C31G sometimes wakes up in STM32 ROM DFU (0483:df11) after USB replug
                import os
                if os.path.exists(self.DEFAULT_DFU_FW):
                    subprocess.run(
                        [
                            "/opt/homebrew/bin/dfu-util",
                            "-d", "0483:df11",
                            "-a", "0",
                            "-s", "0x08000000:leave",
                            "-D", self.DEFAULT_DFU_FW,
                        ],
                        capture_output=True,
                        timeout=12,
                    )
                    time.sleep(1.5)
                    port = self._find_elmue_port(lp)

        if port is None:
            raise RuntimeError("No ElmueSoft Slcan 2.5 adapter detected (VID 0x16D0)")

        self.port = port
        self.bitrate_cmd = bitrate_cmd
        self._ser = serial.Serial(port, baudrate=115200, timeout=0.001)
        time.sleep(0.05)
        self._ser.reset_input_buffer()
        self._ser.write(b"C\rV\r")
        time.sleep(0.05)
        self.version = self._ser.read(512).decode("ascii", errors="ignore").strip()

        # Fail-safe auto-select: default reset_per_tx=True UNLESS external quartz ('Quartz: Yes') is explicitly confirmed
        if reset_per_tx is None:
            self.reset_per_tx = ("Quartz: Yes" not in self.version)
        else:
            self.reset_per_tx = bool(reset_per_tx)

        self._prefix = f"C\r{self.bitrate_cmd}\rO\r".encode("ascii")
        if not self.reset_per_tx:
            self._ser.write(self._prefix)
            time.sleep(0.03)
            self._ser.reset_input_buffer()

        self._rx_buf = b""
        self._last_tx: Optional[tuple[int, bytes]] = None
        self.error_frames: int = 0

    @staticmethod
    def _find_elmue_port(lp_mod) -> Optional[str]:
        for p in sorted(lp_mod.comports(), key=lambda x: x.device):
            if p.vid == 0x16D0:
                return p.device
        return None

    def send(self, arb_id: int, data: bytes) -> None:
        self._last_tx = (arb_id, data)
        frame = f"t{arb_id:03X}{len(data)}{data.hex().upper()}\r".encode("ascii")
        self._ser.reset_input_buffer()
        self._rx_buf = b""
        if self.reset_per_tx:
            self._ser.write(self._prefix + frame)
        else:
            self._ser.write(frame)
        self._ser.flush()

    def recv(self, timeout_s: float = 0.012) -> Optional[tuple[int, bytes]]:
        deadline = time.perf_counter() + max(0.002, timeout_s)
        while time.perf_counter() < deadline:
            n = self._ser.in_waiting
            chunk = self._ser.read(n if n > 0 else 1)
            if chunk:
                self._rx_buf += chunk
                parts = self._rx_buf.replace(b"\n", b"\r").split(b"\r")
                self._rx_buf = parts[-1]
                for raw in parts[:-1]:
                    s = raw.decode("ascii", errors="ignore").strip()
                    if s.startswith("t") and len(s) >= 5:
                        try:
                            can_id = int(s[1:4], 16)
                            dlc = int(s[4], 16)
                            if len(s) >= 5 + 2 * dlc:
                                payload = bytes.fromhex(s[5:5 + 2 * dlc])
                                return (can_id, payload)
                        except ValueError:
                            continue
                    elif s.startswith("E"):
                        self.error_frames += 1
            else:
                time.sleep(0.0002)
        return None

    def xfer(
        self,
        arb_id: int,
        data: bytes,
        expect_id: int,
        expect_cmd: int,
        retries: int = 4,
        timeout_s: float = 0.012,
    ) -> Optional[tuple[int, bytes]]:
        """Send + receive matching reply with bounded retry (idempotent commands only)."""
        for _ in range(retries):
            self.send(arb_id, data)
            deadline = time.perf_counter() + timeout_s
            while time.perf_counter() < deadline:
                resp = self.recv(max(0.002, deadline - time.perf_counter()))
                if resp is None:
                    break
                if resp[0] == expect_id and len(resp[1]) >= 1 and resp[1][0] == expect_cmd:
                    return resp
        return None

    def shutdown(self) -> None:
        try:
            self._ser.write(b"C\r")
            time.sleep(0.02)
        except Exception:
            pass
        self._ser.close()


class PythonCanTransport:
    """Real USB-to-CAN transport supporting `gs_usb` (DSD TECH SH-C31G / CANable 2.0 Pro),
    `slcan` (macOS serial), or `socketcan` (Linux/Jetson)."""

    def __init__(
        self,
        interface: str = "gs_usb",
        channel: str | int = 0,
        bitrate: int = 1_000_000,
    ):
        import platform
        self._gs_dev = None
        self._bus = None
        self._can = None
        self.error_frames: int = 0

        if interface == "gs_usb" and platform.system() == "Darwin":
            # Native macOS Apple Silicon direct gs_usb (avoids python-can/gs_usb reset() +
            # detach_kernel_driver() Errno 13 failure on Vendor-Specific 0xFF interfaces!)
            import usb.util
            from gs_usb.gs_usb import GsUsb, _GS_USB_BREQ_MODE, GS_CAN_MODE_START
            from gs_usb.gs_usb_structures import DeviceMode
            from gs_usb.gs_usb_frame import GsUsbFrame
            from gs_usb.constants import GS_CAN_MODE_NORMAL, GS_CAN_MODE_HW_TIMESTAMP

            devs = GsUsb.scan()
            if not devs:
                raise RuntimeError("No gs_usb device found (VID:PID 1d50:606f)")
            idx = int(channel) if isinstance(channel, int) else 0
            dev = devs[idx]
            usb.util.claim_interface(dev.gs_usb, 0)
            dev.set_bitrate(bitrate)
            flags = (GS_CAN_MODE_NORMAL | GS_CAN_MODE_HW_TIMESTAMP) & dev.device_capability.feature
            dev.device_flags = flags
            dev.gs_usb.ctrl_transfer(0x41, _GS_USB_BREQ_MODE, 0, 0, DeviceMode(GS_CAN_MODE_START, flags).pack())
            # Drain stale buffered frames
            while dev.read(GsUsbFrame(), 5):
                pass
            self._gs_dev = dev
            self._GsUsbFrame = GsUsbFrame
            self._usb_util = usb.util
            return

        import can  # Lazy import so unit tests never require hardware drivers
        self._can = can
        if interface == "gs_usb":
            import gs_usb  # noqa: F401
            self._bus = can.Bus(interface="gs_usb", channel=channel, index=0, bitrate=bitrate)
        else:
            self._bus = can.Bus(interface=interface, channel=channel, bitrate=bitrate)

    @classmethod
    def auto_connect(cls, bitrate: int = 1_000_000) -> "CanTransport":
        """Auto-detect ElmueSoft Slcan 2.5 (SH-C31G / U2C V2.1) first, then gs_usb, then legacy slcan."""
        errors = []
        try:
            return ElmueSlcanTransport()
        except Exception as e:
            errors.append(f"elmue_slcan: {e}")
        try:
            return cls(interface="gs_usb", channel=0, bitrate=bitrate)
        except Exception as e:
            errors.append(f"gs_usb: {e}")
        raise RuntimeError("No CAN adapter detected (" + "; ".join(errors) + ")")

    def send(self, arb_id: int, data: bytes) -> None:
        if self._gs_dev is not None:
            self._gs_dev.send(self._GsUsbFrame(can_id=arb_id, data=data))
            return
        msg = self._can.Message(arbitration_id=arb_id, data=data, is_extended_id=False)
        self._bus.send(msg)

    def recv(self, timeout_s: float = 0.005) -> Optional[tuple[int, bytes]]:
        if self._gs_dev is not None:
            deadline = time.monotonic() + max(0.001, timeout_s)
            while True:
                rem_ms = max(1, int((deadline - time.monotonic()) * 1000))
                rx = self._GsUsbFrame()
                if not self._gs_dev.read(rx, rem_ms):
                    return None
                if rx.echo_id != 0xFFFFFFFF:
                    # Skip our own TX echo frame
                    if time.monotonic() >= deadline:
                        return None
                    continue
                if rx.can_id & 0x20000000:
                    # Skip CAN bus error frame (count for diagnostics)
                    self.error_frames += 1
                    if time.monotonic() >= deadline:
                        return None
                    continue
                return (rx.can_id & 0x1FFFFFFF, bytes(rx.data[:rx.can_dlc]))
        msg = self._bus.recv(timeout=timeout_s)
        if msg is None:
            return None
        return (msg.arbitration_id, bytes(msg.data))

    def shutdown(self) -> None:
        if self._gs_dev is not None:
            try:
                self._gs_dev.stop()
            finally:
                self._usb_util.release_interface(self._gs_dev.gs_usb, 0)
            return
        if self._bus is not None:
            self._bus.shutdown()


@dataclass
class MotorStatus:
    motor_id: int
    temp_c: int
    torque_current_a: float
    speed_dps: int
    angle_deg: float


class RMDX6Driver:
    """Low-level protocol encoder/decoder for one MyActuator RMD-X6 (V2 MC-X-300-O & V3/V4 compatible)."""

    def __init__(self, transport: CanTransport, motor_id: int, gear_ratio: float = 1.0, v2_enable: bool = False):
        self.bus = transport
        self.motor_id = motor_id
        self.gear_ratio = float(gear_ratio)  # 1.0 for output-scaled firmware, 6.0 if V2 batch uses rotor-angle scaling
        self.v2_enable = v2_enable
        self.tx_id = 0x140 + motor_id
        self.rx_id = 0x240 + motor_id
        self.valid_rx_ids = (self.rx_id, self.tx_id)  # Accept BOTH V3/V4 (0x240+id) & older V2 (0x140+id) echoes!

    @staticmethod
    def pack_position_cmd(angle_deg: float, max_speed_dps: float, gear_ratio: float = 1.0) -> bytes:
        max_spd_u16 = max(1, min(65535, int(round(max_speed_dps * gear_ratio))))
        pos_cdeg = int(round(angle_deg * 100.0 * gear_ratio))
        return struct.pack("<BBHi", 0xA4, 0x00, max_spd_u16, pos_cdeg)

    @staticmethod
    def pack_speed_cmd(speed_dps: float, gear_ratio: float = 1.0) -> bytes:
        """Opcode 0xA2: Closed-loop velocity control (0.01 dps/LSB, int32 LE in bytes 4..7)."""
        spd_cdps = int(round(speed_dps * 100.0 * gear_ratio))
        return struct.pack("<BBHi", 0xA2, 0x00, 0x0000, spd_cdps)

    @staticmethod
    def unpack_status(motor_id: int, data: bytes) -> MotorStatus:
        _op, temp_c, iq_raw, spd_dps, deg_raw = struct.unpack("<Bbhhh", data)
        return MotorStatus(
            motor_id=motor_id,
            temp_c=temp_c,
            torque_current_a=round(iq_raw * 0.01, 2),
            speed_dps=spd_dps,
            angle_deg=float(deg_raw),
        )

    def _xfer(self, payload: bytes, retries: int = 3, timeout_s: float = 0.012) -> Optional[tuple[int, bytes]]:
        if hasattr(self.bus, "xfer"):
            return self.bus.xfer(self.tx_id, payload, self.rx_id, payload[0], retries=retries, timeout_s=timeout_s)
        self.bus.send(self.tx_id, payload)
        resp = self.bus.recv(timeout_s)
        if resp and resp[0] in self.valid_rx_ids and len(resp[1]) == 8:
            return resp
        return None

    def read_status(self) -> Optional[MotorStatus]:
        resp = self._xfer(bytes([0x9C, 0, 0, 0, 0, 0, 0, 0]), timeout_s=0.015)
        if resp and len(resp[1]) == 8:
            return self.unpack_status(self.motor_id, resp[1])
        return None

    def read_multiturn_angle_deg(self) -> Optional[float]:
        """Opcode 0x92: Read multi-turn angle (V4.3 int32 LE in bytes[4..7], 0.01 deg/LSB)."""
        resp = self._xfer(bytes([0x92, 0, 0, 0, 0, 0, 0, 0]), timeout_s=0.015)
        if resp and len(resp[1]) == 8 and resp[1][0] == 0x92:
            raw_cdeg = struct.unpack_from("<i", resp[1], 4)[0]
            return raw_cdeg / (100.0 * self.gear_ratio)
        return None

    def enable(self) -> None:
        if self.v2_enable:
            self._xfer(bytes([0x88, 0, 0, 0, 0, 0, 0, 0]), timeout_s=0.012)
        self._xfer(bytes([0x77, 0, 0, 0, 0, 0, 0, 0]), timeout_s=0.012)

    def shutdown_torque(self) -> None:
        self._xfer(bytes([0x80, 0, 0, 0, 0, 0, 0, 0]), retries=5, timeout_s=0.015)

    def set_position_deg(self, angle_deg: float, max_speed_dps: float = 350.0) -> Optional[MotorStatus]:
        frame = self.pack_position_cmd(angle_deg, max_speed_dps, gear_ratio=self.gear_ratio)
        resp = self._xfer(frame, retries=4, timeout_s=0.012)
        if resp and len(resp[1]) == 8:
            return self.unpack_status(self.motor_id, resp[1])
        return None

    def set_speed_dps(self, speed_dps: float) -> Optional[MotorStatus]:
        frame = self.pack_speed_cmd(speed_dps, gear_ratio=self.gear_ratio)
        resp = self._xfer(frame, retries=3, timeout_s=0.010)
        if resp and len(resp[1]) == 8:
            return self.unpack_status(self.motor_id, resp[1])
        return None


@dataclass
class SafetyLimits:
    # Software limits sit 2° INSIDE the bolted ±35° pan / +5°..+65° tilt mechanical hard-stops!
    pan_min_deg: float = -33.0
    pan_max_deg: float = 33.0
    tilt_min_deg: float = 7.0
    tilt_max_deg: float = 63.0
    max_speed_dps: float = 420.0
    watchdog_timeout_s: float = 0.25


class TurretSafetyController:
    """Enforces safe forward cone, finite-value guards, and heartbeat watchdog over both motors."""

    def __init__(self, transport: CanTransport, limits: SafetyLimits = SafetyLimits()):
        self.pan = RMDX6Driver(transport, motor_id=1)
        self.tilt = RMDX6Driver(transport, motor_id=2)
        self.limits = limits
        self.armed: bool = False
        self.last_heartbeat_s: float = time.monotonic()
        self.estop_tripped: bool = False
        self.clamp_events: int = 0

    def arm(self) -> None:
        self.estop_tripped = False
        self.pan.enable()
        self.tilt.enable()
        self.armed = True
        self.last_heartbeat_s = time.monotonic()

    def emergency_stop(self) -> None:
        self.estop_tripped = True
        self.armed = False
        self.pan.shutdown_torque()
        self.tilt.shutdown_torque()

    def check_watchdog(self, now_s: Optional[float] = None) -> bool:
        """Returns True if healthy; trips torque-off E-stop if host loop stalled."""
        now = time.monotonic() if now_s is None else now_s
        if self.armed and (now - self.last_heartbeat_s) > self.limits.watchdog_timeout_s:
            self.emergency_stop()
            return False
        return self.armed

    def command_angles(
        self,
        pan_deg: float,
        tilt_deg: float,
        max_speed_dps: Optional[float] = None,
        now_s: Optional[float] = None,
    ) -> tuple[float, float]:
        if not self.armed or self.estop_tripped:
            raise RuntimeError("Turret is not armed (or E-stop tripped). Call arm() first.")
        if not (isinstance(pan_deg, (int, float)) and isinstance(tilt_deg, (int, float))):
            self.emergency_stop()
            raise ValueError("Non-numeric angle command; E-stop tripped.")
        if pan_deg != pan_deg or tilt_deg != tilt_deg:  # NaN guard!
            self.emergency_stop()
            raise ValueError("NaN angle command detected; E-stop tripped immediately!")

        clamped_pan = max(self.limits.pan_min_deg, min(self.limits.pan_max_deg, float(pan_deg)))
        clamped_tilt = max(self.limits.tilt_min_deg, min(self.limits.tilt_max_deg, float(tilt_deg)))
        if clamped_pan != pan_deg or clamped_tilt != tilt_deg:
            self.clamp_events += 1

        spd = min(self.limits.max_speed_dps, max_speed_dps or self.limits.max_speed_dps)
        self.pan.set_position_deg(clamped_pan, spd)
        self.tilt.set_position_deg(clamped_tilt, spd)
        self.last_heartbeat_s = time.monotonic() if now_s is None else now_s
        return clamped_pan, clamped_tilt
