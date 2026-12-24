# Architecture & Engineering Design Decisions

This document explains the core architectural choices behind **Stereo Ballistic Turret** — why each sensor, algorithm, and mechanical constraint was chosen over simpler alternatives.

---

## 1. Stationary Hardware-Synced Stereo Vision vs. Mounted Camera

### Why Two Stationary Eyes on a Wide Stereo Spine?
Mounting the stereo pair rigidly on a stationary `610 mm` (`20×40 mm`) extruded aluminum spine — rather than on the moving rifle — gives two major advantages:

1. **Background Subtraction Stays Valid During Slews:** Because the stereo cameras never rotate with the gimbal, stationary temporal background subtraction runs cleanly in **`~5.5 ms/pair`** on a laptop CPU without optical-flow ego-motion compensation.
2. **Large Stereo Baseline (`532 mm` Mechanical Nominal / `546.06 mm` Calibrated Optical):** Stereo depth error scales inversely with baseline:
   $$\sigma_Z = \frac{Z^2}{B \cdot f_{\text{px}}} \cdot \sigma_d$$
   In CAD, mounting the pods flush to the `610 mm` rail yields a nominal `532 mm` center-to-center spacing; after mounting on the T-slot rail, the 25-pair OpenCV checkerboard calibration (`outputs/stereo_calibration.json`, `1.88 px` stereo RMS) solved an exact optical baseline of **`546.06 mm`** (`T = [-0.5442, 0.0040, -0.0447] m`, incorporating T-slot mounting offset, slight toe-in/Z offset, and lens principal-point shift). Runtime stereo triangulation loads this calibrated `546.06 mm` baseline directly, yielding **`±3–9 cm`** theoretical 1-sigma depth accuracy across `6–10 m` on stock `2.74 mm` lenses (`sim/optical_budget.py`).

### Why Global-Shutter + `60 Hz` Hardware Trigger?
- **Global shutter (`Arducam B0332 / OV9281`)** exposes every pixel simultaneously, avoiding the rolling-shutter geometric skew that corrupts epipolar triangulation on fast-moving thrown objects (`3–8 m/s`).
- **Hardware trigger (`Raspberry Pi Pico W` RP2040 PWM on `GP15`)** fires a `200 µs` `3.3V` rising edge to both sensors simultaneously, eliminating USB frame-arrival skew between left and right cameras.
- **Locking trigger cadence to `60.0 Hz`** phase-locks exposure to US AC indoor lighting (`60 Hz`), eliminating ambient light flicker false positives indoors while still providing a `16.7 ms` tracking interval.

---

## 2. Epipolar Stereo Matching & Shadow Rejection

In indoor/garage environments, a tossed object casts a synchronized moving shadow across the back wall. Naively discarding far stereo matches *before* assignment allows the real object in one camera to cross-match the wall shadow in the other camera, fabricating a phantom target at fake close range.

**Solution implemented in [`src/stereo_tracker/stereo.py`](../src/stereo_tracker/stereo.py):**
1. Perform exact branch-and-bound monotonic epipolar stereo matching across the **entire scene depth** (up to `12 m`) with area-ratio consistency gating.
2. Let background shadows claim their true distant stereo mates (`> 3.75 m`) first.
3. Apply the operational `--max-range` depth fence **after** stereo matching so distant background detections are cleanly retired without poisoning foreground tracks.

---

## 3. 3D Drag-Aware Extended Kalman Filter (`DragEKF3D`)

Naive 2D blob tracking aims at where the target *was* one frame ago, guaranteeing misses once target velocity, firing latency, and projectile time-of-flight are non-trivial. Even a vacuum parabolic model drifts significantly on light, high-drag objects (water balloons, foam balls, ping-pong balls).

The **7-state** `DragEKF3D` (`[x, y, z, vx, vy, vz, k_d]` in [`sim/ballistics_sim.py`](../sim/ballistics_sim.py)) jointly estimates 3D position, velocity, and scalar aerodynamic drag coefficient `k_d` online, integrating:
- Gravity (`g = 9.81 m/s²`)
- Quadratic aerodynamic drag (`-k_d · |v| · v`)
- Sub-pixel stereo measurement covariance scaled quadratically with range (`Z²`)

In pre-build 250-throw Monte Carlo trade studies (`sim/ballistics_sim.py`, using design-phase outdoor assumptions of `10–16 m` range, `18 ms` idealized latency, `21 cm` target, `4 mm` lenses, and a `5-round` burst per eligible trial), adding drag-aware 3D state estimation increased simulated intercept rates from **`0.0%`** (naive vacuum lead) to **`92.4%–96.9%`**. Note that these simulation assumptions differ from the indoor `3–4 m` / `74 ms` garage test configuration; the simulation served as a pre-build justification for modeling quadratic drag rather than a direct hardware measurement.

For established tracks (`≥ 5` stereo hits) approaching the bottom edge of the stereo FOV, the fire-control loop allows up to `3` frames of EKF coasting so fast downward trajectories remain trackable right through intercept.

---

## 4. Ballistic Lead, Measured Latency & Parallax

Aiming angles are computed via fixed-point iteration (`compute_ballistic_aim_angles()` in [`src/live_turret_tracker.py`](../src/live_turret_tracker.py)):

1. **Predict forward by total lead time:**
   $$t_{\text{lead}} = t_{\text{actuation}} + \frac{R}{v_{\text{BB}}}$$
   - **`t_actuation ≈ 74 ms`** was measured directly from `60 fps` glowing UV-tracer video frames across the full hardware chain (host USB → Pico W → `3V` optocoupler relay → PolarStar FCU → HPA solenoid/nozzle).
   - **`R / v_BB`** accounts for projectile flight time (`~35–40 ms` at indoor ranges, ~`120 ms` at `10 m`).
2. **Vertical Optical-to-Barrel Parallax:**
   The top-rail `ELP AR0234` boresight camera sits **`74.5 mm`** directly above the barrel centerline. The solver adds `+atan2(0.0745, R)` to elevation so the barrel intersects the optical axis at exact target range `R`, calibrated statically to **`0.01°`** (`outputs/boresight_trim.json`).

---

## 5. Electronic HPA Actuation vs. Mechanical AEG

Standard electric airsoft rifles (AEGs) suffer from variable gearbox wind-up, spring pre-cocking state, and battery-voltage sag — turning firing latency into unpredictable shot-to-shot jitter.

Converting the host rifle to a **regulated HPA solenoid engine (`PolarStar Jack V2` at `80 PSI`)** triggered electronically through a galvanically isolated `3V` relay spliced directly into the FCU trigger harness eliminates mechanical wind-up completely. While `74 ms` of total system delay is non-zero, **constant delay is easily calibrated out** in the lead solver; low shot-to-shot jitter is what makes tight mid-air intercepts repeatable.

---

## 6. Heavy-Payload Gimbal Control (`5 lb` Rifle on a 2-Axis Direct Gimbal)

Transitioning from a `60 g` optical boresight camera to a `~5 lb` (`2.27 kg`) HPA rifle increases yaw rotational inertia by roughly **`40×`**. Key control adaptations in [`src/turret_control/rmd_x6.py`](../src/turret_control/rmd_x6.py) and [`src/live_turret_tracker.py`](../src/live_turret_tracker.py):

- **Asymmetric Acceleration / Deceleration Ramps (`0x43`):** Softer launch acceleration prevents tripod twist/recoil excitement when beginning a slew, paired with firmer deceleration braking to arrest momentum cleanly without overshoot.
- **Settled-Barrel Fire Gate:** Solenoid pulses are inhibited unless pointing error is within tolerance **and** instantaneous barrel slew rate is settled (`≤ 75 dps`), preventing mid-slew shots during the `74 ms` actuation window.
- **Post-Pulse Barrel Dwell:** Holds gimbal trajectory briefly after triggering so the burst clears the muzzle before transitioning to a subsequent target.
- **Mandatory 2-Stage Soft-Park:** Disarming never cuts motor torque immediately (`0x80`), which would drop a rear-heavy rifle stock. First `[SPACE]` smoothly eases the rifle at `12–15 dps` to a balanced rest angle and holds; only a second `[SPACE]` disables motor torque.

---

## 7. Known Limitations & Future Directions

- **Static Background Assumption:** Temporal background subtraction assumes a relatively static backdrop behind the engagement corridor. Moving to cluttered/dynamic outdoor backgrounds would replace blob differencing with a lightweight neural detector (e.g., TensorRT/CoreML YOLO or motion-cued classifier) feeding the exact same stereo triangulator and `DragEKF3D`.
- **Tripod Compliance:** A standard photo tripod flexes slightly during rapid slews with a `5 lb` rifle. Bolting the `2040` spine and pan base onto a rigid/weighted bench pedestal would further reduce settling time.
- **Powered Targets:** The current `DragEKF3D` assumes ballistic motion under gravity + drag; tracking actively maneuvering objects (e.g., optical-only drone tracking) would extend the state vector with bounded acceleration / Singer or IMM motion models.
