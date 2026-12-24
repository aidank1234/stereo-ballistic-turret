"""RMD-X6 CAN driver safety clamps, watchdog, solenoid interlocks, and Pico W firmware tests."""
from __future__ import annotations

import json
import math
import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from sim.optical_budget import compute_optical_point
from sim.dynamics_budget import run_dynamics_budget
from src.stereo_tracker.stereo import (
    Detection2D,
    StereoRigConfig,
    project_world_to_stereo,
    triangulate_3d,
)
from src.turret_control.rmd_x6 import (
    MockCanBus,
    RMDX6Driver,
    SafetyLimits,
    TurretSafetyController,
)
from src.run_closed_loop_demo import run_benchmark




def test_rmd_x6_can_pack_and_safety_clamps():
    bus = MockCanBus()
    ctrl = TurretSafetyController(bus, SafetyLimits(pan_min_deg=-33.0, pan_max_deg=33.0, tilt_min_deg=7.0, tilt_max_deg=63.0))
    ctrl.arm()

    # Command wildly outside safe cone -> MUST clamp strictly inside mechanical stops!
    pan_out, tilt_out = ctrl.command_angles(pan_deg=120.0, tilt_deg=-40.0)
    assert pan_out == 33.0
    assert tilt_out == 7.0
    assert ctrl.clamp_events == 1

    # NaN command -> MUST trip E-stop immediately!
    with pytest.raises(ValueError):
        ctrl.command_angles(float("nan"), 20.0)
    assert ctrl.estop_tripped is True
    assert ctrl.armed is False


def test_turret_watchdog_trips_on_stall():
    bus = MockCanBus()
    ctrl = TurretSafetyController(bus, SafetyLimits(watchdog_timeout_s=0.10))
    ctrl.arm()
    t0 = 100.0
    ctrl.command_angles(10.0, 25.0, now_s=t0)
    assert ctrl.check_watchdog(now_s=t0 + 0.05) is True
    assert ctrl.check_watchdog(now_s=t0 + 0.20) is False
    assert ctrl.estop_tripped is True


def test_rmd_x6_v2_gear_ratio_and_reply_id():
    import struct
    frame = RMDX6Driver.pack_position_cmd(angle_deg=15.0, max_speed_dps=60.0, gear_ratio=6.0)
    op, pad, spd, pos = struct.unpack("<BBHi", frame)
    assert op == 0xA4
    assert spd == 360
    assert pos == 9000

    class V2EchoBus(MockCanBus):
        def send(self, arb_id: int, data: bytes) -> None:
            if data[0] == 0x9C:
                self._rx_queue.append((arb_id, struct.pack("<Bbhhh", 0x9C, 28, 15, 0, 42)))

    drv = RMDX6Driver(V2EchoBus(), motor_id=1, gear_ratio=1.0, v2_enable=True)
    st = drv.read_status()
    assert st is not None
    assert st.temp_c == 28
    assert st.angle_deg == 42.0


def test_bringup_artifacts_present():
    assert (ROOT / "firmware" / "sync_trigger" / "main.py").exists()
    assert (ROOT / "tools" / "flash_pico_w.py").exists()
    assert (ROOT / "docs" / "reference" / "STEREO_CHECKERBOARD_9x6_25mm.pdf").exists()
    assert (ROOT / "src" / "stereo_sync_capture.py").exists()
    assert (ROOT / "src" / "calibrate_stereo.py").exists()
    assert (ROOT / "src" / "live_3d_tracker.py").exists()
    assert (ROOT / "src" / "live_turret_tracker.py").exists()
    assert (ROOT / "src" / "measure_limits.py").exists()
    assert (ROOT / "src" / "boresight_check.py").exists()
    assert (ROOT / "src" / "can_motor_check.py").exists()


def test_solenoid_safety_interlocks_and_pico_link():
    """Verify defense-in-depth software safety gates & non-blocking PicoInterlockLink."""
    from src.live_turret_tracker import PicoInterlockLink, should_trigger_solenoid

    base_ok = dict(
        live_fire=True,
        solenoid_muted=False,
        pico_connected=True,
        deadman_held=True,
        deadman_age_s=0.05,
        active_armed=True,
        in_hold_home=False,
        in_fire_dwell=False,
        track_hits=5,
        track_stereo_hits=4,
        track_misses=0,
        rng_m=2.8,
        err_tot_deg=0.75,
        fire_gate_deg=1.6,
        dt_since_track_fire_s=1.0,
        dt_since_global_fire_s=0.5,
    )
    assert should_trigger_solenoid(**base_ok) is True

    # Every single safety interlock failure MUST block actuation!
    failing_overrides = [
        {"live_fire": False},
        {"solenoid_muted": True},
        {"pico_connected": False},
        {"deadman_held": False},
        {"deadman_age_s": 0.65},
        {"active_armed": False},
        {"in_hold_home": True},
        {"in_fire_dwell": True},
        {"track_hits": 3},
        {"track_stereo_hits": 2},
        {"track_misses": 2},  # track_stereo_hits=4 (<5) -> max_miss_fire=1 blocks miss=2
        {"track_stereo_hits": 7, "track_misses": 4},  # 5..7 stereo hits -> max_miss_fire=3 blocks miss=4
        {"track_stereo_hits": 12, "track_misses": 9},  # >=8 stereo hits -> max_miss_fire=8 blocks miss=9
        {"rng_m": 0.70},
        {"rng_m": 9.5},
        {"err_tot_deg": 1.65},
        {"dt_since_track_fire_s": 0.20},
        {"dt_since_global_fire_s": 0.08},
        {"v_pan_dps": 85.0},
        {"v_tilt_dps": -80.0},
    ]
    for ov in failing_overrides:
        kw = dict(base_ok)
        kw.update(ov)
        assert should_trigger_solenoid(**kw) is False, f"Safety gate failed to block override {ov}"

    # Verify PicoInterlockLink non-blocking status parsing, clamping, STOP, and disconnect failsafe
    class FakePicoSerial:
        def __init__(self):
            self.writes: list[bytes] = []
            self.rx = bytearray()
            self.fail_io = False

        @property
        def in_waiting(self) -> int:
            return len(self.rx)

        def write(self, data: bytes) -> int:
            if self.fail_io:
                raise OSError("USB unplugged")
            self.writes.append(data)
            return len(data)

        def read(self, n: int) -> bytes:
            if self.fail_io:
                raise OSError("USB unplugged")
            out = bytes(self.rx[:n])
            del self.rx[:n]
            return out

    ser = FakePicoSerial()
    link = PicoInterlockLink(ser, poll_interval_s=0.10)
    ser.rx.extend(b"SYNC_STATUS,en=1,hz=60,pw_us=200,deadman=1,ms=1234\n")
    held, age = link.poll(10.0)
    assert held is True and age == 0.0
    assert b"STATUS\n" in ser.writes

    assert link.send_pulse(500) is True
    assert ser.writes[-1] == b"FIRE,220\n"
    link.send_stop()
    assert ser.writes[-1] == b"STOP\n"

    ser.rx.extend(b"SYNC_STATUS,en=1,hz=60,pw_us=200,deadman=0,ms=1300\n")
    held2, _ = link.poll(10.05)
    assert held2 is False

    # USB cable yank -> failsafe immediately disarms link!
    ser.rx.extend(b"SYNC_STATUS,en=1,hz=60,pw_us=200,deadman=1,ms=1400\n")
    link.poll(10.08)
    ser.fail_io = True
    held3, _ = link.poll(10.25)
    assert held3 is False and link.connected is False


def test_pico_firmware_interlock_wraparound_and_failsafe():
    """Verify Pico W firmware SyncInterlockState under exact MicroPython 30-bit wrapping ticks_ms().

    Specifically guards against the classic `ticks_diff(0, now_ms) > 0` wraparound fault where a
    sentinel `fire_until_ms = 0` after boot or STOP turns positive once `now_ms >= TICKS_HALFPERIOD`
    (~6.21 days on RP2040).
    """
    import importlib.util

    fw_path = ROOT / "firmware" / "sync_trigger" / "main.py"
    spec = importlib.util.spec_from_file_location("pico_sync_trigger_main", fw_path)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)

    TICKS_PERIOD = 1 << 30
    TICKS_MAX = TICKS_PERIOD - 1
    TICKS_HALFPERIOD = TICKS_PERIOD >> 1

    def mp_ticks_add(ticks: int, delta: int) -> int:
        return (ticks + delta) & TICKS_MAX

    def mp_ticks_diff(ticks1: int, ticks2: int) -> int:
        diff = (ticks1 - ticks2) & TICKS_MAX
        return ((diff + TICKS_HALFPERIOD) & TICKS_MAX) - TICKS_HALFPERIOD

    st = mod.SyncInterlockState(mp_ticks_add, mp_ticks_diff)

    # 1. Idle boot with dead-man pedal held across ALL quadrants of the 30-bit clock -> NEVER fires!
    for t_now in [0, 1, 5000, TICKS_HALFPERIOD - 1, TICKS_HALFPERIOD, TICKS_HALFPERIOD + 123456, TICKS_MAX]:
        assert st.solenoid_output(t_now, deadman_ok=True) is False, f"Spurious idle fire at now_ms={t_now}"

    # 2. STOP command at >TICKS_HALFPERIOD with dead-man pedal held -> MUST stay OFF (regression check!)
    t_wrap_zone = TICKS_HALFPERIOD + 10_000
    st.handle_command("STOP\n", t_wrap_zone, deadman_ok=True)
    for dt in [0, 1, 50, 1000, 100_000]:
        assert st.solenoid_output(mp_ticks_add(t_wrap_zone, dt), deadman_ok=True) is False

    # 3. FIRE straddling exact 30-bit rollover (TICKS_PERIOD - 40 -> +60): fires for exact 100 ms, then stays OFF forever!
    t_fire = TICKS_PERIOD - 40
    st.handle_command("FIRE,100\n", t_fire, deadman_ok=True)
    assert st.solenoid_output(t_fire, deadman_ok=True) is True
    assert st.solenoid_output(mp_ticks_add(t_fire, 39), deadman_ok=True) is True   # TICKS_MAX
    assert st.solenoid_output(mp_ticks_add(t_fire, 40), deadman_ok=True) is True   # 0 (rolled over!)
    assert st.solenoid_output(mp_ticks_add(t_fire, 99), deadman_ok=True) is True   # 59
    assert st.solenoid_output(mp_ticks_add(t_fire, 100), deadman_ok=True) is False # expired -> latch cleared!
    assert st.fire_active is False
    # Still OFF 6.21+ days later when ticks_diff(old_deadline, now) would have wrapped positive!
    assert st.solenoid_output(mp_ticks_add(t_fire, TICKS_HALFPERIOD + 5000), deadman_ok=True) is False

    # 4. FIRE issued while dead-man pedal is NOT held -> ignored (no latent/queued firing on later press!)
    st.handle_command("FIRE,120\n", 10_000, deadman_ok=False)
    assert st.solenoid_output(10_010, deadman_ok=True) is False

    # 5. Releasing dead-man pedal mid-burst cancels the latch permanently (re-pressing does NOT resume!)
    st.handle_command("FIRE,200\n", 20_000, deadman_ok=True)
    assert st.solenoid_output(20_020, deadman_ok=True) is True
    assert st.solenoid_output(20_030, deadman_ok=False) is False
    assert st.solenoid_output(20_040, deadman_ok=True) is False

    # 6. Excessive FIRE duration hard-capped at 250 ms & malformed command disarms safely
    st.handle_command("FIRE,9999\n", 30_000, deadman_ok=True)
    assert st.solenoid_output(30_249, deadman_ok=True) is True
    assert st.solenoid_output(30_250, deadman_ok=True) is False
    st.handle_command("FIRE,150\n", 40_000, deadman_ok=True)
    st.handle_command("FIRE,notanumber\n", 40_010, deadman_ok=True)
    assert st.solenoid_output(40_020, deadman_ok=True) is False


def test_pico_firmware_nonblocking_serial_and_delayed_status():
    """Verify fragmented/delayed serial input (e.g., 355 ms stalled STATUS) NEVER blocks pedal
    polling or pulse expiration, and oversized serial floods are discarded safely."""
    import collections
    import importlib.util

    fw_path = ROOT / "firmware" / "sync_trigger" / "main.py"
    spec = importlib.util.spec_from_file_location("pico_sync_trigger_serial", fw_path)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)

    TICKS_PERIOD = 1 << 30
    TICKS_MAX = TICKS_PERIOD - 1
    TICKS_HALFPERIOD = TICKS_PERIOD >> 1
    mp_add = lambda t, d: (t + d) & TICKS_MAX
    mp_diff = lambda a, b: ((((a - b) & TICKS_MAX) + TICKS_HALFPERIOD) & TICKS_MAX) - TICKS_HALFPERIOD

    st = mod.SyncInterlockState(mp_add, mp_diff)
    lbuf = mod.SerialLineBuffer(max_len=64)
    rx: collections.deque[str] = collections.deque()

    poll_ready = lambda: len(rx) > 0
    read_char = lambda: rx.popleft()

    # Scenario A: Active FIRE,100 followed by a fragmented STATUS arriving over 355 ms
    rx.extend("FIRE,100\n")
    sol, _, _ = mod.poll_and_step(st, lbuf, poll_ready, read_char, now_ms=1000, deadman_ok=True)
    assert sol is True

    # Partial "STA" arrives at t=1010 with NO newline yet -> must NOT block, burst stays active
    rx.extend("STA")
    sol, _, send_st = mod.poll_and_step(st, lbuf, poll_ready, read_char, now_ms=1010, deadman_ok=True)
    assert sol is True
    assert send_st is False

    # Pedal released at t=1025 while "STA" is still stalled -> MUST shut off immediately (0 ms lag!)
    sol, _, _ = mod.poll_and_step(st, lbuf, poll_ready, read_char, now_ms=1025, deadman_ok=False)
    assert sol is False
    assert st.fire_active is False

    # Even if pedal is re-pressed at t=1030 before newline arrives, solenoid stays OFF
    sol, _, _ = mod.poll_and_step(st, lbuf, poll_ready, read_char, now_ms=1030, deadman_ok=True)
    assert sol is False

    # 355 ms later, rest of "TUS\n" arrives -> completes STATUS cleanly without energizing relay
    rx.extend("TUS\n")
    sol, _, send_st = mod.poll_and_step(st, lbuf, poll_ready, read_char, now_ms=1365, deadman_ok=True)
    assert sol is False
    assert send_st is True

    # Scenario B: Active FIRE,80 expires on time while a partial line sits stalled
    rx.extend("FIRE,80\n")
    sol, _, _ = mod.poll_and_step(st, lbuf, poll_ready, read_char, now_ms=2000, deadman_ok=True)
    assert sol is True
    rx.extend("STAT")
    sol, _, _ = mod.poll_and_step(st, lbuf, poll_ready, read_char, now_ms=2050, deadman_ok=True)
    assert sol is True
    sol, _, _ = mod.poll_and_step(st, lbuf, poll_ready, read_char, now_ms=2080, deadman_ok=True)
    assert sol is False  # expired cleanly despite stalled serial line!

    # Scenario C: Oversized 200-char garbage flood is bounded per tick & discarded cleanly
    rx.clear()
    rx.extend("X" * 200 + "\nSTATUS\n")
    for k in range(20):
        sol, _, send_st = mod.poll_and_step(st, lbuf, poll_ready, read_char, now_ms=3000 + k, deadman_ok=True)
        assert sol is False
        if send_st:
            break
    assert send_st is True
