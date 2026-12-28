# Stereo Ballistic Turret

### ▶ [Demo Video](https://youtube.com/shorts/a6e-jocbRBM)

**Autonomous 2-axis stereo-vision tracking gimbal & ballistic intercept platform — parametric `PETG-CF` CAD, hardware-synced `60 Hz` global-shutter stereo vision, 3D drag-aware Kalman filtering, brushless CAN actuation, and electronic HPA firing.**

[![CI](https://github.com/aidank1234/stereo-ballistic-turret/actions/workflows/ci.yml/badge.svg)](https://github.com/aidank1234/stereo-ballistic-turret/actions/workflows/ci.yml)
[![Python 3.11+](https://img.shields.io/badge/python-3.11%2B-blue.svg)](https://www.python.org/downloads/)
[![CAD](https://img.shields.io/badge/CAD-16%20PETG--CF%20STLs-orange.svg)](cad/README.md)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)

<p align="center">
  <a href="https://youtube.com/shorts/a6e-jocbRBM">
    <img src="media/hero_demo.gif" alt="Autonomous Stereo Ballistic Turret Demo" width="480" />
  </a>
</p>

<p align="center">
  <em>Full-resolution 60 fps montage with audio: <a href="media/demo_montage.mp4"><code>media/demo_montage.mp4</code></a> &nbsp;|&nbsp; <a href="docs/BOM.md">Bill of Materials</a> &nbsp;|&nbsp; <a href="docs/ARCHITECTURE.md">Architecture &amp; Design Notes</a></em>
</p>

---

## Overview

Designed from first-principles optical/ballistic simulations and programmatic Python CAD through live closed-loop testing. The platform is **modular by design**: it runs standalone as a **non-kinetic 3D stereo optical tracker & gimbal** (`src/live_3d_tracker.py` or bare-camera gimbal mode), or with a removable 4-bolt HPA airsoft upper for indoor ballistic intercept testing.

- **Hardware-Synced Stereo Vision:** Dual `Arducam OV9281` monochrome global-shutter cameras on a `610 mm` aluminum spine (`532 mm` nominal CAD spacing; `546.06 mm` OpenCV-calibrated optical baseline), shutter-locked at `60 Hz` by a `Raspberry Pi Pico W` (RP2040 hardware PWM) to eliminate rolling-shutter skew, USB arrival drift, and indoor AC lighting flicker.
- **3D Tracking & Ballistic Prediction:** Background subtraction + epipolar stereo triangulation feeds a **7-state 3D drag-aware Extended Kalman Filter** (`DragEKF3D`: `[x, y, z, vx, vy, vz, k_d]`) estimating position, velocity, and aerodynamic drag online, paired with a fixed-point lead solver accounting for measured firing latency (`~74 ms`), BB flight time, and `74.5 mm` optical-to-barrel parallax.
- **Brushless 2-Axis Gimbal:** `2× MyActuator RMD-X6 V2` actuators over isolated `1 Mbps` CAN drive a custom `PETG-CF` U-yoke carrying a `~5 lb` payload.
- **Electronic HPA Firing & Safety Interlocks:** A `PolarStar Jack V2` HPA solenoid (`80 PSI`) eliminates mechanical gearbox wind-up for repeatable firing delay — gated by an inline `24V` E-stop, a firmware-enforced dead-man foot pedal on Pico W `GP14`, software cone clamps, and 2-stage soft-park.

---

## Measured Hardware Performance vs. Simulations

To keep experimental evidence cleanly separated from design-phase modeling:

### Measured Hardware Results (Indoor `3–4 m` Test Corridor)
| Metric | Measured Value | Measurement Method |
| :--- | :--- | :--- |
| **Stereo Shutter Sync** | `60.0 Hz` hardware PWM | RP2040 silicon PWM on `GP15` (`200 µs` pulse), locked to US AC lighting |
| **Stereo Baseline & FOV** | `532 mm` CAD nominal / `546.06 mm` calibrated (`2.74 mm` lenses) | Mechanical pod spacing on `610 mm` spine vs. 25-pair OpenCV checkerboard extrinsics (`outputs/stereo_calibration.json`, `1.88 px` RMS); runtime uses calibrated `546.06 mm` |
| **Vision Pipeline Latency** | `~5.5 ms/pair` median (`6.05 ms` p95) | Live `1280×800` dual-eye detection + stereo matching on Apple Silicon |
| **Static Boresight & Offset** | `0.01°` static error (`74.5 mm` ΔZ) | `outputs/boresight_trim.json` + calipered top-rail `ELP AR0234` offset |
| **Gimbal Envelope & Lock** | `117°` pan × `34°` tilt; `<1°` lock in `<400 ms` | Calibrated `outputs/gimbal_limits.json` + slow-mo HUD telemetry |
| **Total Firing Latency** | `~74 ms` trigger-to-muzzle | Measured from `60 fps` glowing UV tracer frames (USB → Pico → relay → FCU → nozzle) |
| **Live-Fire Demonstration** | Demonstrated mid-air water balloon intercepts | Recorded on `60 fps` boresight + wide-angle slow-mo footage (`media/demo_montage.mp4`); formal multi-trial hit-rate statistics remain future work |

### Design-Phase Simulations & Offline Synthetic Benchmarks
- **Optical Ranging Budget (`sim/optical_budget.py`):** Theoretical stereo depth error predicts `±3–9 cm` 1-sigma error across `6–10 m` on the stock `2.74 mm` lenses (`~35 ft` useful stereo envelope), extending to `15–18 m` with `4.0 mm` M12 lenses.
- **Pre-Build Drag Trade Study (`sim/ballistics_sim.py`):** A 250-throw Monte Carlo simulation comparing naive vacuum lead (`0.0%` simulated hit rate) against drag-aware 3D EKF (`92.4%` EKF / `96.9%` EKF + wind-zero). *Note: This pre-build simulation uses outdoor design assumptions (`10–16 m` range, `18 ms` idealized latency, `21 cm` target, `4 mm` lenses, `5-round` burst per eligible trial) rather than the `3–4 m` / `74 ms` indoor hardware setup; it motivated using a drag-aware EKF over naive vacuum extrapolation.*
- **Offline Synthetic Pipeline Benchmark (`src/run_closed_loop_demo.py`):** End-to-end synthetic stereo → EKF → mock CAN loop (`~3.1 ms` median frame time on Apple Silicon, `0.42 cm` synthetic 3D error, `0.05 mrad` EKF pointing error).

---

## System Architecture

```mermaid
flowchart LR
    PICO["Raspberry Pi Pico W<br/>60 Hz HW PWM Sync"] -->|3.3V Trigger| CAMS["2× OV9281 Stereo Cams<br/>546 mm Calibrated Baseline"]
    CAMS -->|USB 60 fps| DET["Background Subtraction +<br/>Epipolar Triangulation<br/>(~5.5 ms/pair)"]
    DET -->|"3D (X, Y, Z)"| EKF["3D Drag-Aware EKF +<br/>Ballistic Lead Solver<br/>(74 ms lag + TOF + Parallax)"]
    EKF -->|CAN 1 Mbps| GIMBAL["2× RMD-X6 V2<br/>2-Axis PETG-CF Gimbal"]
    EKF -->|"FIRE (Error < 1° & Settled)"| INTERLOCK["Pico W Dead-Man Gate<br/>(Foot Pedal GP14)"]
    INTERLOCK -->|3V Opto Relay| HPA["PolarStar Jack V2<br/>HPA Solenoid (80 PSI)"]
    ELP["ELP AR0234<br/>Top-Rail Boresight Cam"] -->|HUD & Recording| DET
```

> Deep dive on design decisions and tradeoffs — post-match depth fencing for shadow rejection, `DragEKF3D`, asymmetric heavy-payload motor ramps, and latency calibration — in **[`docs/ARCHITECTURE.md`](docs/ARCHITECTURE.md)**.

---

## Optical-Only 3D Tracking & Simulation

The stereo perception, 3D Kalman tracking, and motorized gimbal stack operates completely independently of any airsoft payload. Running `python src/live_3d_tracker.py` gives a live 3D optical tracker requiring only the two stereo cameras, and `src/live_turret_tracker.py` (without `--live-fire`) tracks tossed targets purely optically with the top-rail camera.

<table>
  <tr>
    <td width="50%" align="center">
      <img src="media/stereo_tracking.gif" alt="3D Stereo Lock Tracking" width="100%" /><br/>
      <sub><b>Live Stereo-L View:</b> Unbroken yellow 3D lock tracking a falling target across the stereo corridor (<a href="media/stereo_tracking_3d.mp4">full MP4</a>).</sub>
    </td>
    <td width="50%" align="center">
      <img src="media/studio_build.jpg" alt="Studio Hardware Build Render" width="100%" /><br/>
      <sub><b>Hardware Layout:</b> <code>2040</code> aluminum spine, <code>+28°</code> sky-canted stereo pods, <code>PETG-CF</code> U-yoke, brushless actuators &amp; top-rail boresight cam.</sub>
    </td>
  </tr>
</table>

<p align="center">
  <img src="media/ballistics_monte_carlo.png" alt="Pre-Build Drag EKF Trade Study" width="49%" />
  <img src="media/optical_budget.png" alt="Stereo Optical Ranging Budget" width="49%" />
</p>

- **Left (`sim/ballistics_sim.py`):** Pre-build Monte Carlo drag trade study (`10–16 m`, `18 ms` idealized latency, `5-round` burst) comparing naive vacuum lead vs. drag-aware 3D EKF.
- **Right (`sim/optical_budget.py`):** Theoretical 1-sigma stereo depth error and throw-zone overlap width vs. target distance across `2.74 mm`, `4.0 mm`, and `6.0 mm` M12 lenses.

---

## Mechanical Design & Parametric CAD

Every structural component — pan base, ribbed U-yoke, tilt cradle, `+28°` stereo pods, Picatinny rifle clamp, Pico W rail case, and desktop E-stop box — is generated programmatically in Python (`cad/`) and printed in **carbon-fiber PETG (`PETG-CF`)** with zero supports and calibrated printer shrink offsets (`+0.35 mm` flat slots, `+0.77 mm` vertical bores).

<table>
  <tr>
    <td width="50%" align="center">
      <img src="media/cad_assembly.gif" alt="3D Exploded CAD Assembly Animation" width="100%" /><br/>
      <sub><b>3D Assembly Animation:</b> Printed PETG-CF structure + machined hardware coming together (<a href="media/cad_assembly_3d.mp4">60 fps MP4</a>).</sub>
    </td>
    <td width="50%" align="center">
      <img src="media/exploded_assembly.jpg" alt="Labeled Exploded Assembly Diagram" width="100%" /><br/>
      <sub><b>Exploded Hardware Architecture:</b> Modular 4-bolt payload cradle separates optical tracking from the removable HPA upper.</sub>
    </td>
  </tr>
</table>

<p align="center">
  <img src="media/rifle_mount_guide.png" alt="Rifle Mounting & Clearances" width="88%" />
</p>

- Print settings, shrink tolerances & full 16-part STL table: **[`cad/README.md`](cad/README.md)**
- Complete hardware Bill of Materials: **[`docs/BOM.md`](docs/BOM.md)**
- Wiring, safety interlocks & calibration procedure: **[`docs/SAFETY_AND_CALIBRATION.md`](docs/SAFETY_AND_CALIBRATION.md)**

---

## Quickstart (No Hardware Required)

Run the portable correctness & safety test suite, design simulations, parametric CAD generators, and synthetic closed-loop benchmark on any laptop without cameras or motors attached:

```bash
git clone https://github.com/aidank1234/stereo-ballistic-turret.git
cd stereo-ballistic-turret

python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt    # or `requirements-lock.txt` for exact Python 3.13 reference versions

# 1. Run portable correctness & firmware safety tests (runs in GitHub Actions CI)
pytest -v -m "not benchmark"

# 2. Run local host latency benchmark test
pytest -v -m benchmark

# 3. Run optical, gimbal dynamics, and Monte Carlo drag trade-study simulations
python sim/optical_budget.py
python sim/dynamics_budget.py
python sim/ballistics_sim.py

# 4. Run offline synthetic Stereo -> Drag EKF -> Mock RMD-X6 CAN benchmark
python src/run_closed_loop_demo.py
```

For live hardware bring-up (Pico W flashing, stereo checkerboard calibration, mechanical limit mapping, static boresight, and live closed-loop tracking), see **[`docs/SAFETY_AND_CALIBRATION.md`](docs/SAFETY_AND_CALIBRATION.md)**.

---

## Repository Structure

```text
stereo-ballistic-turret/
├── .github/workflows/ci.yml            # GitHub Actions CI (Python 3.11 & 3.13 correctness + clean-tree check)
├── src/
│   ├── stereo_tracker/
│   │   ├── stereo.py                   # Sub-pixel background detector, epipolar matcher & 3D triangulation
│   │   └── tracking.py                 # MultiTargetTracker3D, Track3D, clutter map & eye contrast match
│   ├── turret_control/
│   │   ├── rmd_x6.py                   # MyActuator RMD-X6 V2 CAN driver (SLCAN / SocketCAN / Mock)
│   │   ├── fire_control.py             # Ballistic lead/parallax solver, target selector & interlock gates
│   │   ├── gimbal_thread.py            # Bounded 55 Hz CAN gimbal thread & slow-mo volley ring buffer
│   │   └── hud.py                      # Boresight reticle, live dashboard & async slow-mo replay writer
│   ├── live_turret_tracker.py          # Main 60 Hz closed-loop CLI & TurretSession orchestrator
│   ├── live_3d_tracker.py              # Standalone optical-only 3D stereo tracking viewer (no motors required)
│   ├── calibrate_stereo.py             # Checkerboard stereo calibration -> outputs/stereo_calibration.json
│   ├── measure_limits.py               # Interactive mechanical pan/tilt boundary calibration
│   ├── boresight_check.py              # Static optical-to-barrel boresight utility
│   ├── run_closed_loop_demo.py         # Offline end-to-end synthetic closed-loop benchmark
│   ├── stereo_sync_capture.py          # Hardware-triggered stereo camera capture & sync tool
│   ├── boresight_camera.py             # Top-rail color global-shutter boresight camera reader
│   └── can_motor_check.py              # CAN bus motor discovery & jog verification utility
├── sim/
│   ├── optical_budget.py               # Stereo depth error & FOV lens trade study
│   ├── dynamics_budget.py              # Gimbal rotational inertia, torque & slew dynamics sizing
│   └── ballistics_sim.py               # 7-state DragEKF3D & pre-build Monte Carlo drag trade study
├── cad/
│   ├── generate_*.py                   # Parametric Python CSG generators (manifold3d + trimesh)
│   ├── stl/                            # 16 print-ready, watertight PETG-CF STL files
│   └── README.md                       # Print profile, shrink tolerances & part table
├── firmware/
│   └── sync_trigger/main.py            # Raspberry Pi Pico W hardware PWM sync + wraparound-safe dead-man gate
├── docs/
│   ├── ARCHITECTURE.md                 # Engineering design decisions, tradeoffs & physics rationale
│   ├── BOM.md                          # Full Bill of Materials by subsystem
│   ├── SAFETY_AND_CALIBRATION.md       # Interlocks, wiring pinouts & step-by-step bring-up
│   └── reference/                      # Calibration checkerboard PDF & motor/camera datasheets
├── outputs/                            # Example calibration JSONs & benchmark summaries
├── media/                              # Demo montage, 3D assembly animation, stereo lock & renders
├── tools/flash_pico_w.py               # Automated MicroPython uploader for Pico W
├── requirements.txt                    # Core cross-platform Python dependencies
├── requirements-lock.txt               # Exact pinned Python 3.13 reference versions
└── tests/
    ├── test_sim_and_cad.py             # Simulation trade studies, STL watertightness & synthetic benchmarks
    ├── test_stereo_vision.py           # Stereo triangulation, temporal detector, shadow & contrast tests
    ├── test_tracking_and_fire_control.py # 7-state EKF tracking, ballistic lead, intercept & HUD tests
    └── test_can_and_firmware.py        # CAN protocol safety clamps, Pico W wraparound & non-blocking serial tests
```

---

## Safety & Disclaimer

This project is an experimental robotics, stereo computer vision, and control-systems demonstration built strictly for **inanimate thrown targets** (water balloons, foam balls, ping-pong balls) inside an enclosed space with a physical backstop, full-seal `ANSI Z87.1+` eye protection, an inline `24V` E-stop, and a firmware-enforced dead-man foot switch. The author assumes no responsibility for misuse or unsafe operation; follow all local laws and field safety regulations.

## License

Released under the [MIT License](LICENSE).
