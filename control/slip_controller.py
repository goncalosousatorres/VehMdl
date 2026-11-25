"""
Per-wheel slip-ratio controller: turns the planar MPC's slip-ratio targets
(kappa_ref) and feedforward torques (T_ff = R Fx from the MPC's model) into
wheel torques for a plant that takes torque (e.g. an FMU with wheel states).

    T_i = sat( T_ff,i + Kp,i e_i + Ki,i int(e_i) ),   e_i = kappa_ref,i - kappa_i
    kappa_i = (omega_i R_i - v_i) / max(|v_i|, v_min)

v_i is the wheel-centre speed along the wheel heading (wheel_centre_speeds).

Gain scheduling. Linearised wheel slip dynamics (constant vehicle speed v):
    I omega_dot = T - R Fx,   Fx ~ C_kappa kappa
    kappa_dot   = (R / (I v)) T - (R^2 C_kappa / (I v)) kappa
The input gain R / (I v) falls with speed, so the torque gains are scaled by
I v / R:
    Kp = (I v / R) kp_n,    Ki = (I v / R) ki_n
Then the closed loop (plant pole a = R^2 C_kappa / (I v)) is
    s^2 + (a + kp_n) s + ki_n = 0
with kp_n [1/s] and ki_n [1/s^2] independent of speed. Past the tyre's force
peak C_kappa < 0 and the wheel alone is unstable (spin-up / lock); kp_n must
exceed |a| there, which needs larger kp_n at low speed. Defaults: kp_n = 400,
ki_n = 1e5 (poles about -150 and -650 rad/s at a = 400).

Discrete PI at the call rate dt, with:
  - torque limits per wheel (drive / brake) and an optional drive power
    limit P_max / |omega|; conditional integration (anti-windup): the
    integrator stops while the output is saturated in the direction of e
  - below v_off the feedback is switched off and the integrator reset
    (slip is ill-defined at standstill); T_ff is still applied

The controller is the wheel's fast loop and must run at the plant's (FMU's)
step, typically 1-2 ms; the MPC updates kappa_ref and T_ff every 50 ms.
"""
import numpy as np

WHEELS = ("fl", "fr", "rl", "rr")


def wheel_centre_speeds(vx, vy, r, delta_f, delta_r, geometry):
    """Wheel-centre speed along each wheel's heading (fl, fr, rl, rr), the
    same kinematics as models/planar/doubletrack_kappa/kinematics.py.
    geometry: veh["geometry"] (xCG, l, tf, tr)."""
    lf = geometry["xCG"]
    lr = geometry["l"] - lf
    tf, tr = geometry["tf"], geometry["tr"]
    pos = ((lf, tf / 2), (lf, -tf / 2), (-lr, tr / 2), (-lr, -tr / 2))
    steer = (delta_f, delta_f, delta_r, delta_r)
    v = np.empty(4)
    for i, ((xi, yi), d) in enumerate(zip(pos, steer)):
        vxb, vyb = vx - r * yi, vy + r * xi
        v[i] = vxb * np.cos(d) + vyb * np.sin(d)
    return v


def wheel_limits_from_vehicle(veh):
    """(T_drive_max, T_brake_max, P_drive_max) per wheel from veh["wheel_limits"]
    (missing entries -> inf)."""
    wl = veh.get("wheel_limits", {})
    out = []
    for key in ("T_drive_max", "T_brake_max", "P_drive_max"):
        out.append(np.array([wl.get("front" if w[0] == "f" else "rear", {}).get(key, np.inf)
                             for w in WHEELS], float))
    return tuple(out)


class SlipController:
    def __init__(self, R, I_w, dt, kp_n=400.0, ki_n=1.0e5, v_min=1.0, v_off=0.5,
                 T_drive_max=np.inf, T_brake_max=np.inf, P_drive_max=np.inf):
        """
        R, I_w       rolling radius [m] and wheel+motor inertia [kg m^2], scalar or (4,)
        dt           call period [s]
        kp_n, ki_n   speed-normalised gains [1/s], [1/s^2] (see module docstring)
        v_min        lower bound of |v| in the slip definition [m/s]
        v_off        feedback off below this wheel speed [m/s]
        T_drive_max, T_brake_max, P_drive_max   limits per wheel (positive numbers)
        """
        f = lambda a: np.broadcast_to(np.asarray(a, float), (4,)).copy()
        self.R, self.I = f(R), f(I_w)
        self.dt = float(dt)
        self.kp_n, self.ki_n = float(kp_n), float(ki_n)
        self.v_min, self.v_off = float(v_min), float(v_off)
        self.T_drive, self.T_brake, self.P_drive = f(T_drive_max), f(T_brake_max), f(P_drive_max)
        self.reset()

    def reset(self):
        self.integ = np.zeros(4)     # integral of e [s]

    def slip(self, omega, v):
        return (np.asarray(omega) * self.R - v) / np.maximum(np.abs(v), self.v_min)

    def limits(self, omega):
        """Torque bounds (lo, hi) per wheel at the current wheel speed."""
        w = np.maximum(np.abs(np.asarray(omega, float)), 1e-6)
        hi = np.minimum(self.T_drive, self.P_drive / w)
        return -self.T_brake, hi

    def update(self, kappa_ref, T_ff, omega, v):
        """
        kappa_ref, T_ff  targets from the MPC (4,)
        omega            measured wheel speeds [rad/s] (4,)
        v                wheel-centre speeds along the wheel heading [m/s] (4,)
        Returns T (4,) and a dict with kappa, error, T_fb, saturated.
        """
        kappa_ref, T_ff = np.asarray(kappa_ref, float), np.asarray(T_ff, float)
        kappa = self.slip(omega, v)
        e = kappa_ref - kappa
        scale = self.I * np.maximum(np.abs(v), self.v_min) / self.R      # I v / R
        active = np.abs(v) >= self.v_off
        self.integ[~active] = 0.0

        T_fb = np.where(active, scale * (self.kp_n * e + self.ki_n * self.integ), 0.0)
        T_raw = T_ff + T_fb
        lo, hi = self.limits(omega)
        T = np.clip(T_raw, lo, hi)
        sat_hi, sat_lo = T_raw > hi, T_raw < lo
        # anti-windup: integrate only if not pushing further into saturation
        grow = active & ~((sat_hi & (e > 0)) | (sat_lo & (e < 0)))
        self.integ[grow] += e[grow] * self.dt
        return T, {"kappa": kappa, "error": e, "T_fb": T - T_ff, "saturated": sat_hi | sat_lo}
