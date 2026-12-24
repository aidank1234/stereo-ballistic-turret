# Safety Architecture, Wiring & Calibration Guide

> **Scope & Safety Notice:** This platform is designed exclusively for **inanimate thrown targets** (water balloons, foam balls, ping-pong balls) inside an enclosed space or approved airsoft range, with full-seal `ANSI Z87.1+` eye protection and a physical backstop. Never aim at people, animals, vehicles, or aircraft.

---

## 1. Layered Hardware & Software Safety Interlocks

Firing requires **every** independent layer below to be satisfied simultaneously:

1. **Physical `24V` Desktop E-Stop (`HB2-BS544`):** Cuts actuator bus power via dual `NC` contact blocks wired in series on `+24V`.
2. **Firmware-Enforced Dead-Man Foot Pedal (`TFS-1` → Pico W `GP14`):** Firmware (`firmware/sync_trigger/main.py`) gates the solenoid relay output (`GP16`) on the active-LOW foot switch using three layered mechanisms inside the RP2040 MicroPython runtime:
   - **Non-blocking serial parsing (`SerialLineBuffer` + `poll_and_step`):** Reads at most 16 already-buffered bytes per tick without ever calling blocking `readline()`, so fragmented or delayed host serial traffic does not stall pedal polling or pulse expiration.
   - **Wraparound-safe explicit latch (`SyncInterlockState`):** Uses an explicit `fire_active` boolean latch (avoiding MicroPython's 30-bit `time.ticks_ms()` wraparound bug across `STOP` commands and multi-day uptime), ignores `FIRE` unless the pedal is already held, clears any active latch on pedal release, and caps every pulse to `≤ 250 ms`.
   - **GPIO rising-edge IRQ (`GP14`) + `5 ms` periodic virtual timer (`machine.Timer`):** MicroPython's RP2 `machine.Timer` is a soft/virtual timer backed by the RP2040 alarm pool; together with the `GP14` rising-edge interrupt callback, it provides secondary shutoff paths alongside the main loop.
   - **Important hardware safety boundary:** Because `TFS-1` is currently wired as a `GP14` logic input rather than a series power interrupt, this dead-man gate is **firmware-enforced** (passing Python unit tests checks state-machine logic only and does not prove physical safety). For purely electrical, MCU-independent cutoff, wire a dry-contact dead-man switch directly in series with the relay/FCU trigger load circuit, and always perform hardware-in-the-loop timing verification with air OFF and magazine OUT before live firing.
3. **Mechanical & Software Cone Limits:** `M6` physical stop pins on the Pan base plus calibrated software Pan/Tilt hard clamps (`outputs/gimbal_limits.json`).
4. **2-Stage Soft-Park:** Disarming (`[SPACE]`) eases the rifle smoothly at `12–15 dps` to its safe rest angle before holding; a second `[SPACE]` releases motor torque (`0x80`) while unconditionally sending `STOP` to the Pico W interlock.
5. **Software Fire-Control Gates (`should_trigger_solenoid()`):** Requires armed state, non-parking state, active dead-man pedal, valid 3D stereo track within range fence, pointing error inside lock gate, and settled barrel angular rate.

---

## 2. Wiring Reference

### Raspberry Pi Pico W (`3.3V` Logic)

| Pico W Pin | GPIO | Connection |
| :--- | :--- | :--- |
| Pin `20` | `GP15` | Y-spliced to Left & Right `Arducam B0332` `F` (trigger) pads (`200 µs` hardware PWM) |
| Pin `18` | `GND` | Y-spliced to Left & Right `Arducam B0332` `G` (ground) pads |
| Pin `19` | `GP14` | `TFS-1` momentary dead-man foot pedal (active-LOW to `GND`) |
| Pin `21` | `GP16` | Active-HIGH `IN` pin on `3V` optocoupler relay (`SRD-03VDC-SL-C`) |
| Pin `36` | `3V3(OUT)` | `VCC` on `3V` optocoupler relay (`GND` → Pico `GND`) |

### PolarStar FCU Trigger Interface
- Splice into the `5-pin JST-ZH` trigger harness (**Brown** `GND` → Relay `COM`, **Blue** `Switch Signal` → Relay `NO`, leave `NC` open).
- Verify dry-cycle interlock (`Air OFF`, `Mag OUT`) before ever connecting pressurized air.

### `24V` Power & `1 Mbps` CAN Bus (`RMD-X6 V2`)
- `24V 10A` PSU → Desktop `2NC` E-Stop (series on `+24V`) → `XT60` umbilical → `XT30` split to Pan (ID `1`) and Tilt (ID `2`).
- Twisted-pair `CANH` / `CANL` from `DSD TECH SH-C31G` (`120Ω` onboard terminator ON) → Motor 1 → Motor 2 → far-end `120Ω` resistor across spare `H`/`L` pads.

---

## 3. Bring-Up & Calibration Sequence

Always complete Steps 1–5 **with Air OFF and Magazine OUT** (or with only the optical boresight camera mounted):

### Step 1: Flash the Pico W Sync & Interlock Firmware
```bash
python tools/flash_pico_w.py
```
*(Or copy [`firmware/sync_trigger/main.py`](../firmware/sync_trigger/main.py) directly onto a MicroPython-flashed Pico W as `main.py`.)*

### Step 2: Verify Cameras & Hardware Sync
```bash
python src/camera_probe.py --preview 0
python src/stereo_sync_capture.py
```

### Step 3: Stereo Checkerboard Calibration
Print [`STEREO_CHECKERBOARD_9x6_25mm.pdf`](reference/STEREO_CHECKERBOARD_9x6_25mm.pdf) at `100%` scale onto rigid cardboard, verify square size with calipers, and capture `20–25` varied poses:
```bash
python src/calibrate_stereo.py --square-mm 25.0
```
Outputs rectified camera intrinsics/extrinsics to `outputs/stereo_calibration.json`.

### Step 4: Mechanical Limits & Static Boresight
Record safe Pan/Tilt mechanical boundaries (`outputs/gimbal_limits.json`):
```bash
python src/measure_limits.py
```
Align the boresight reticle with a stationary target at known range (`outputs/boresight_trim.json`):
```bash
python src/boresight_check.py
```

### Step 5: Live Closed-Loop Tracking
Run optical-only tracking first (no motors needed):
```bash
python src/live_3d_tracker.py
```
Run full closed-loop stereo tracking + CAN gimbal control (starts disarmed; press `[SPACE]` to arm, `[f]` toggles relay mute, `[r]` records HUD video + telemetry, `[q]` soft-parks and exits):
```bash
python src/live_turret_tracker.py --hz 60 --max-range 3.75 --fire-lat-ms 74
```
