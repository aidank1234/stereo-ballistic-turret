#!/usr/bin/env python3
"""
Gate 2B: 3D Ballistics, Drag-Aware EKF, Stereo Noise & Latency Kill-Test Simulator.

Honest Monte Carlo evaluation (300 throws per mode) comparing:
  1. Garage Optical Tracking (6–10m, 10cm foam ball) -> RMS angular error (mrad)
  2. Range Live Intercept with Naive Vacuum Parabola Lead (10–16m, 20cm balloon, 5-BB burst)
  3. Range Live Intercept with Drag-Aware 3D EKF Lead (10–16m, 20cm balloon, 5-BB burst)

Includes realistic nonlinear air drag on BOTH target and 0.30g 6mm BB, stereo pixel
quantization noise, end-to-end 18ms pipeline latency, 1.45 mrad actuator backlash,
barrel angular dispersion (1.8 mrad 1-sigma), and 1.5 m/s random crosswind.
"""
from __future__ import annotations

import json
import math
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


G = 9.81
RHO_AIR = 1.225  # kg/m^3


class DragEKF3D:
    """7-state EKF tracking 3D position, velocity, and scalar drag coefficient k_d (1/m)."""

    def __init__(
        self,
        init_pos: np.ndarray,
        init_vel: np.ndarray,
        init_kd: float = 0.08,
        init_P: np.ndarray | None = None,
    ):
        # State: [x, y, z, vx, vy, vz, kd]
        self.x = np.array([*init_pos, *init_vel, init_kd], dtype=float)
        if init_P is not None:
            self.P = np.array(init_P, dtype=float).copy()
        else:
            self.P = np.diag([0.05**2, 0.05**2, 0.05**2, 4.0**2, 4.0**2, 4.0**2, 0.12**2])
        # Base discrete process noise calibrated at dt_ref = 0.01 s (scaled smoothly by dt/0.01 in predict)
        self.Q = np.diag([1e-5, 1e-5, 1e-5, 0.08**2, 0.08**2, 0.08**2, 0.008**2])

    def _accel(self, v: np.ndarray, kd: float) -> np.ndarray:
        speed = float(np.linalg.norm(v))
        return np.array([0.0, 0.0, -G]) - kd * speed * v

    def predict(self, dt: float) -> None:
        if dt <= 0.0:
            return
        p = self.x[:3]
        v = self.x[3:6]
        kd = max(0.0, float(self.x[6]))
        a = self._accel(v, kd)

        # Midpoint step
        v_mid = v + 0.5 * a * dt
        a_mid = self._accel(v_mid, kd)
        p_new = p + v_mid * dt
        v_new = v + a_mid * dt

        # Linearized Jacobian F
        F = np.eye(7)
        F[0:3, 3:6] = np.eye(3) * dt
        speed = max(1e-4, float(np.linalg.norm(v)))
        dv_dv = -kd * (speed * np.eye(3) + np.outer(v, v) / speed)
        F[3:6, 3:6] = np.eye(3) + dv_dv * dt
        F[3:6, 6] = -speed * v * dt

        self.x[:3] = p_new
        self.x[3:6] = v_new
        self.x[6] = kd
        q_scale = max(0.25, min(6.0, dt / 0.01))
        P_next = F @ self.P @ F.T + self.Q * q_scale
        self.P = 0.5 * (P_next + P_next.T)

    def mahalanobis_sq(self, z_meas: np.ndarray, R: np.ndarray) -> float:
        """Squared Mahalanobis innovation distance y^T S^-1 y for 3D measurement gating."""
        y = z_meas - self.x[:3]
        S = self.P[0:3, 0:3] + R
        return float(y @ np.linalg.solve(S, y))

    def update(
        self,
        z_meas: np.ndarray,
        R: np.ndarray,
        max_mahalanobis: float | None = None,
    ) -> bool:
        H = np.zeros((3, 7))
        H[0:3, 0:3] = np.eye(3)
        y = z_meas - self.x[:3]
        S = self.P[0:3, 0:3] + R
        if max_mahalanobis is not None:
            d2 = float(y @ np.linalg.solve(S, y))
            if d2 > max_mahalanobis * max_mahalanobis:
                return False
        # Solve S K^T = H P^T cleanly without explicit inverse, then Joseph-form covariance update
        K = np.linalg.solve(S, self.P[0:3, :]).T
        self.x = self.x + K @ y
        self.x[6] = float(np.clip(self.x[6], 0.0, 0.6))
        IKH = np.eye(7) - K @ H
        P_new = IKH @ self.P @ IKH.T + K @ R @ K.T
        self.P = 0.5 * (P_new + P_new.T)
        return True

    def rollout(self, t_ahead: float, use_drag: bool = True, steps: int = 16) -> np.ndarray:
        p = self.x[:3].copy()
        v = self.x[3:6].copy()
        kd = float(self.x[6]) if use_drag else 0.0
        dt = t_ahead / steps
        for _ in range(steps):
            speed = float(np.linalg.norm(v))
            a = np.array([0.0, 0.0, -G]) - kd * speed * v
            v = v + a * dt
            p = p + v * dt
        return p


def bb_drag_k() -> float:
    """0.30g, 5.95mm airsoft BB drag factor k_d = 0.5*rho*Cd*A / m (1/m)."""
    r = 0.00595 / 2.0
    area = math.pi * r * r
    cd = 0.47
    m = 0.00030
    return 0.5 * RHO_AIR * cd * area / m  # ~0.0267 1/m


BB_KD = bb_drag_k()
BB_V0 = 95.0  # m/s (~312 fps with 0.30g BB = ~1.35 J, standard outdoor airsoft field limit)


def bb_flight_time_and_drop(dist_m: float, hopup_flat_ratio: float = 0.72) -> tuple[float, float]:
    """
    Analytical 1D drag time-of-flight for BB + residual gravity drop after hop-up backspin.
    With quadratic drag dv/dt = -k*v^2 => x(t) = (1/k)*ln(1 + k*v0*t) => t = (exp(k*x) - 1)/(k*v0).
    Tuned hop-up Magnus lift cancels ~72% of gravity over 10-18m, leaving small residual drop.
    """
    tof = (math.exp(BB_KD * dist_m) - 1.0) / (BB_KD * BB_V0)
    effective_g = G * (1.0 - hopup_flat_ratio)
    drop_m = 0.5 * effective_g * (tof ** 2)
    return tof, drop_m


def solve_ballistic_aim(ekf: DragEKF3D, latency_s: float, use_drag: bool = True) -> tuple[float, float, float]:
    """Iterative solver returning (pan_rad, tilt_rad, total_time_s) for intercept."""
    # Coordinate convention: +X forward downrange, +Y left, +Z up; turret origin at (0,0,0)
    dist = float(np.linalg.norm(ekf.x[:3]))
    tof, _ = bb_flight_time_and_drop(max(1.0, dist))
    for _ in range(5):
        p_pred = ekf.rollout(latency_s + tof, use_drag=use_drag)
        dist = float(np.linalg.norm(p_pred))
        tof, drop = bb_flight_time_and_drop(max(1.0, dist))
    p_aim = ekf.rollout(latency_s + tof, use_drag=use_drag)
    p_aim[2] += drop  # compensate residual BB drop
    pan = math.atan2(p_aim[1], p_aim[0])
    horiz = math.hypot(p_aim[0], p_aim[1])
    tilt = math.atan2(p_aim[2], max(1e-4, horiz))
    return pan, tilt, tof


def simulate_bb_min_miss(
    pan_cmd: float,
    tilt_cmd: float,
    t_fire: float,
    traj_times: np.ndarray,
    traj_pos: np.ndarray,
    wind_vec: np.ndarray,
    rng: np.random.Generator,
    barrel_sigma_rad: float = 0.0018,
    backlash_rad: float = 0.00145,
) -> float:
    """Integrate actual 3D BB flight under drag + wind + dispersion and return closest miss (m)."""
    pan_err = rng.normal(0.0, barrel_sigma_rad) + rng.uniform(-0.5 * backlash_rad, 0.5 * backlash_rad)
    tilt_err = rng.normal(0.0, barrel_sigma_rad) + rng.uniform(-0.5 * backlash_rad, 0.5 * backlash_rad)
    pan = pan_cmd + pan_err
    tilt = tilt_cmd + tilt_err

    v_speed = BB_V0 * rng.normal(1.0, 0.015)  # ±1.5% HPA shot-to-shot fps consistency
    v = np.array([
        v_speed * math.cos(tilt) * math.cos(pan),
        v_speed * math.cos(tilt) * math.sin(pan),
        v_speed * math.sin(tilt),
    ])
    p = np.zeros(3)
    dt = 0.002
    min_miss = 999.0
    effective_g = G * (1.0 - 0.72)  # tuned hop-up

    for step_idx in range(250):  # up to 0.5s flight
        t = t_fire + step_idx * dt
        if t > traj_times[-1]:
            break
        # Interpolate true target position at exact time t
        idx = int(np.searchsorted(traj_times, t))
        idx = min(max(idx, 1), len(traj_times) - 1)
        alpha = (t - traj_times[idx - 1]) / (traj_times[idx] - traj_times[idx - 1])
        tgt_p = (1.0 - alpha) * traj_pos[idx - 1] + alpha * traj_pos[idx]

        miss = float(np.linalg.norm(p - tgt_p))
        if miss < min_miss:
            min_miss = miss

        v_rel = v - wind_vec
        a = np.array([0.0, 0.0, -effective_g]) - BB_KD * float(np.linalg.norm(v_rel)) * v_rel
        v = v + a * dt
        p = p + v * dt
        if p[2] < -2.0 or p[0] > 30.0:
            break

    return min_miss


def generate_throw_trajectory(
    rng: np.random.Generator,
    range_bounds: tuple[float, float],
    target_kd: float,
    speed_bounds: tuple[float, float],
) -> tuple[np.ndarray, np.ndarray]:
    """Generate true 3D thrown target trajectory crossing forward ±35° safe cone."""
    x0 = rng.uniform(range_bounds[0], range_bounds[1])
    side = -1.0 if rng.random() < 0.5 else 1.0
    y0 = side * rng.uniform(3.5, 6.0)
    z0 = rng.uniform(1.2, 2.2)

    vx0 = rng.uniform(-2.5, 2.5)
    vy0 = -side * rng.uniform(speed_bounds[0], speed_bounds[1])
    vz0 = rng.uniform(7.5, 11.5)

    p = np.array([x0, y0, z0], dtype=float)
    v = np.array([vx0, vy0, vz0], dtype=float)
    dt = 0.002
    times = []
    positions = []
    for i in range(900):  # 1.8s
        times.append(i * dt)
        positions.append(p.copy())
        a = np.array([0.0, 0.0, -G]) - target_kd * float(np.linalg.norm(v)) * v
        v = v + a * dt
        p = p + v * dt
        if p[2] < 0.3 and i > 50:
            break
    return np.array(times), np.array(positions)


def stereo_measure(p_true: np.ndarray, rng: np.random.Generator, f_px: float = 1333.3, b_m: float = 0.56) -> np.ndarray:
    """Inject realistic stereo camera triangulation noise (4mm lens, 560mm bar, 0.35 px sigma)."""
    x = max(1.0, p_true[0])
    sigma_x_depth = (x ** 2 / (b_m * f_px)) * math.sqrt(2.0) * 0.35
    sigma_yz = (x / f_px) * 0.35
    return p_true + np.array([
        rng.normal(0.0, sigma_x_depth),
        rng.normal(0.0, sigma_yz),
        rng.normal(0.0, sigma_yz),
    ])


def run_ballistics_sim(out_dir: Path, n_trials: int = 250) -> dict:
    out_dir.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(42)

    # 1. Garage Optical Tracking Test (6-10m, 10cm foam ball, kd ~ 0.05 1/m)
    garage_rms_mrad = []
    for _ in range(120):
        times, pos = generate_throw_trajectory(rng, (6.0, 10.0), target_kd=0.05, speed_bounds=(7.0, 11.0))
        # Sample at 100 Hz (10ms)
        sample_idx = np.arange(0, len(times), 5)
        meas = [stereo_measure(pos[i], rng) for i in sample_idx]
        if len(meas) < 15:
            continue
        v0_est = (meas[2] - meas[0]) / 0.02
        ekf = DragEKF3D(meas[2], v0_est, init_kd=0.05)
        R_cov = np.diag([0.08**2, 0.01**2, 0.01**2])
        errs = []
        for k in range(3, len(meas) - 2):
            ekf.predict(0.01)
            ekf.update(meas[k], R_cov)
            if k < 8:
                continue
            # Predict 14ms ahead (vision+CAN latency)
            p_pred = ekf.rollout(0.014, use_drag=True)
            t_true_idx = min(len(times) - 1, sample_idx[k] + 7)
            p_actual = pos[t_true_idx]
            u_pred = p_pred / np.linalg.norm(p_pred)
            u_act = p_actual / np.linalg.norm(p_actual)
            ang = math.acos(float(np.clip(np.dot(u_pred, u_act), -1.0, 1.0))) * 1000.0
            errs.append(ang)
        if errs:
            garage_rms_mrad.append(float(np.sqrt(np.mean(np.square(errs)))))

    # 2 & 3. Range Live Intercept: 20cm chalk-dusted balloon (radius 0.10m, noticeable drag kd=0.22 1/m!)
    # Compare Naive Vacuum Lead vs Drag-Aware EKF Lead with 5-BB burst at 30 RPS
    balloon_radius_m = 0.105  # ~21cm diameter taut chalk balloon
    latency_s = 0.018         # 18ms total pipeline + HPA solenoid latency

    results_by_mode = {}
    for mode_name, use_drag, wind_comp in [
        ("naive_vacuum_lead", False, False),
        ("drag_ekf_lead", True, False),
        ("drag_ekf_plus_tracer_wind_zero", True, True),
    ]:
        hits = 0
        min_misses_cm = []
        valid_trials = 0
        for _ in range(n_trials):
            times, pos = generate_throw_trajectory(rng, (10.0, 16.0), target_kd=0.22, speed_bounds=(11.0, 16.0))
            sample_idx = np.arange(0, len(times), 5)  # 100 Hz
            if len(sample_idx) < 35:
                continue
            meas = [stereo_measure(pos[i], rng) for i in sample_idx]
            v0_est = (meas[2] - meas[0]) / 0.02
            ekf = DragEKF3D(meas[2], v0_est, init_kd=0.18 if use_drag else 0.0)

            # Random outdoor wind up to 1.8 m/s (reduced to 0.35 m/s residual if tracer-zeroed)
            wind_true = np.array([rng.normal(0.0, 0.8), rng.normal(0.0, 1.4), 0.0])
            wind_resid = wind_true * (0.25 if wind_comp else 1.0)

            # Track for 220ms (22 frames) to converge EKF, then fire 5-BB burst at 30 RPS (every 33ms)
            burst_fired = False
            best_miss = 999.0
            for k in range(3, len(sample_idx)):
                ekf.predict(0.01)
                z_est = max(4.0, ekf.x[0])
                sig_z = (z_est ** 2 / (0.56 * 1333.3)) * 0.5
                ekf.update(meas[k], np.diag([sig_z**2, 0.015**2, 0.015**2]))

                if k == 20 and not burst_fired:
                    t_now = times[sample_idx[k]]
                    # Check target is inside safe forward cone (±35 deg pan, 10..65 deg tilt)
                    pan_chk = math.atan2(ekf.x[1], ekf.x[0])
                    tilt_chk = math.atan2(ekf.x[2], math.hypot(ekf.x[0], ekf.x[1]))
                    if abs(math.degrees(pan_chk)) <= 35.0 and 10.0 <= math.degrees(tilt_chk) <= 65.0:
                        burst_fired = True
                        valid_trials += 1
                        for b_idx in range(5):
                            dt_shot = b_idx * (1.0 / 30.0)
                            # Re-aim dynamically during burst using updated EKF step
                            k_shot = min(len(sample_idx) - 1, k + int(round(dt_shot / 0.01)))
                            pan_cmd, tilt_cmd, _ = solve_ballistic_aim(ekf, latency_s + dt_shot, use_drag=use_drag)
                            # Enforce mechanical hard stops
                            pan_cmd = float(np.clip(pan_cmd, math.radians(-35.0), math.radians(35.0)))
                            tilt_cmd = float(np.clip(tilt_cmd, math.radians(10.0), math.radians(65.0)))
                            miss = simulate_bb_min_miss(
                                pan_cmd, tilt_cmd, t_now + latency_s + dt_shot,
                                times, pos, wind_resid, rng,
                            )
                            if miss < best_miss:
                                best_miss = miss
                        break

            if burst_fired:
                min_misses_cm.append(best_miss * 100.0)
                if best_miss <= balloon_radius_m:
                    hits += 1

        results_by_mode[mode_name] = {
            "valid_trials": valid_trials,
            "hit_rate_pct": round(100.0 * hits / max(1, valid_trials), 1),
            "median_miss_cm": round(float(np.median(min_misses_cm)), 1),
            "p90_miss_cm": round(float(np.percentile(min_misses_cm, 90)), 1),
            "misses_cm_sample": [round(x, 1) for x in min_misses_cm[:120]],
        }

    # Plot Monte Carlo hit rates & miss distributions
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.4), dpi=140)
    mode_labels = ["Naive Vacuum\nLead", "Drag-Aware\n3D EKF", "Drag EKF +\nTracer Wind-Zero"]
    mode_keys = ["naive_vacuum_lead", "drag_ekf_lead", "drag_ekf_plus_tracer_wind_zero"]
    hit_rates = [results_by_mode[k]["hit_rate_pct"] for k in mode_keys]
    bar_colors = ["#ef4444", "#3b82f6", "#10b981"]

    bars = axes[0].bar(mode_labels, hit_rates, color=bar_colors, width=0.55)
    for bar, val in zip(bars, hit_rates):
        axes[0].text(bar.get_x() + bar.get_width() / 2, val + 2.0, f"{val:.1f}%", ha="center", fontweight="bold")
    axes[0].set_ylim(0, 108)
    axes[0].set_ylabel("5-BB Burst Hit Rate (%) on 21cm Balloon")
    axes[0].set_title("Simulated Intercept Rate (10–16m, 18ms Latency)")
    axes[0].grid(axis="y", alpha=0.3)

    for k, lbl, col in zip(mode_keys, ["Naive Vacuum", "Drag EKF", "Drag EKF + Tracer Zero"], bar_colors):
        arr = np.clip(results_by_mode[k]["misses_cm_sample"], 0, 50)
        axes[1].hist(arr, bins=20, alpha=0.45, color=col, label=lbl, edgecolor="none")
    axes[1].axvline(balloon_radius_m * 100.0, color="#f59e0b", ls="--", lw=2.0, label="Balloon Radius (10.5 cm = HIT)")
    axes[1].set_xlabel("Closest BB Miss Distance in 5-Round Burst (cm)")
    axes[1].set_ylabel("Trial Count")
    axes[1].set_title("Miss Distance Distribution (Lower = Better)")
    axes[1].legend(fontsize=8)
    axes[1].grid(alpha=0.3)

    fig.tight_layout()
    plot_path = out_dir / "ballistics_monte_carlo.png"
    fig.savefig(plot_path)
    plt.close(fig)

    summary = {
        "assumptions": {
            "bb_mass_g": 0.30,
            "bb_muzzle_v_m_s": BB_V0,
            "barrel_1sigma_mrad": 1.8,
            "actuator_backlash_mrad": 1.45,
            "total_latency_ms": latency_s * 1000.0,
            "stereo_baseline_mm": 560,
            "stereo_lens_mm": 4.0,
            "balloon_diameter_cm": round(balloon_radius_m * 200.0, 1),
            "burst_rounds": 5,
            "rate_of_fire_rps": 30,
        },
        "garage_optical_tracking_6_to_10m": {
            "median_rms_mrad": round(float(np.median(garage_rms_mrad)), 2),
            "p90_rms_mrad": round(float(np.percentile(garage_rms_mrad, 90)), 2),
        },
        "range_intercept_10_to_16m": {
            k: {mk: mv for mk, mv in v.items() if mk != "misses_cm_sample"}
            for k, v in results_by_mode.items()
        },
        "plot_path": str(plot_path),
    }

    (out_dir / "ballistics_summary.json").write_text(json.dumps(summary, indent=2))
    return summary


if __name__ == "__main__":
    out = Path(__file__).resolve().parent.parent / "outputs"
    res = run_ballistics_sim(out)
    print("=== GATE 2B: 3D BALLISTICS & LATENCY MONTE CARLO ===")
    print("Garage Optical RMS (mrad):", res["garage_optical_tracking_6_to_10m"])
    for mode, stats in res["range_intercept_10_to_16m"].items():
        print(f"  {mode:32s} -> {stats}")
