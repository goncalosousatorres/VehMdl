"""
Reference generator from the existing single-track (bicycle) model
(models/planar/singletrack) with its OWN parameter set.

Used for model following: at each MPC step the bicycle is initialised from
the double-track plant state, simulated over the MPC horizon under the
driver's inputs (delta, r_pedal), and its response is handed to the MPC as
the reference. The double-track MPC then tries to make the plant respond
like the bicycle would from the same state.

State mapping plant -> bicycle:
    plant    [s, vx, vy, r]
    bicycle  [s, v,  vy, r, w_f, w_r]
    w_f, w_r are not plant states (the slip-ratio model has no wheel speeds):
    they are initialised free-rolling, w = vx / R. They only matter when the
    bicycle runs with longitudinal_dynamics = true.

Signal names: vx, v, vy, r, s are taken from the bicycle states; anything
else (beta, ay, ax, r_dot, ...) from the bicycle model's all_vars. For a
signal that depends on the input (e.g. ay), the value at node k+1 uses the
input of interval k, the same convention as the MPC.

Integration: RK4 with fixed substeps (settings.reference.substep_dt). With
longitudinal_dynamics = true the wheel dynamics are stiff (time constants of
a few ms), so use ~1 ms substeps.
"""
import math

import casadi as ca
import numpy as np

from models.planar.singletrack.planar_singletrack import build_planar_singletrack_model

STATE_INDEX = {"s": 0, "vx": 1, "v": 1, "vy": 2, "r": 3, "w_f": 4, "w_r": 5}


class BicycleReference:
    def __init__(self, veh, settings, dt, N, signal_names):
        self.veh, self.settings = veh, settings
        self.dt, self.N = dt, N
        self.names = list(signal_names)

        model = build_planar_singletrack_model(veh, settings)
        if model["p_names"]:
            from core.parameters import extract_param_vector
            p_num = ca.DM(extract_param_vector(veh, model["p_names"]))
        else:
            p_num = ca.DM([])
        x, u, p = model["x"], model["u"], model["p"]
        av = model["all_vars"]

        missing = [n for n in self.names if n not in STATE_INDEX and n not in av]
        if missing:
            raise KeyError(f"Bicycle model has no output(s) {missing}")

        self.long_dyn = settings["vehicle_dynamics"].get("longitudinal_dynamics", True)
        ref_cfg = settings.get("reference", {})
        h_target = float(ref_cfg.get("substep_dt", 0.001 if self.long_dyn else 0.005))
        n_sub = max(1, math.ceil(dt / h_target - 1e-9))
        h = dt / n_sub

        f = ca.Function("f_bic", [x, u, p], [model["x_dot"]])
        xs, us = ca.MX.sym("x", x.shape[0]), ca.MX.sym("u", u.shape[0])
        xn = xs
        for _ in range(n_sub):
            k1 = f(xn, us, p_num)
            k2 = f(xn + h / 2 * k1, us, p_num)
            k3 = f(xn + h / 2 * k2, us, p_num)
            k4 = f(xn + h * k3, us, p_num)
            xn = xn + h / 6 * (k1 + 2 * k2 + 2 * k3 + k4)
        self.F_step = ca.Function("F_step_bic", [xs, us], [xn])
        self.F_horizon = self.F_step.mapaccum("F_hor_bic", N)

        y_exprs = [x[STATE_INDEX[n]] if n in STATE_INDEX else av[n] for n in self.names]
        f_y = ca.Function("y_bic", [x, u, p], [ca.vertcat(*y_exprs)])
        self.f_y = lambda X, U: f_y(X, U, p_num)
        self.f_y_map = ca.Function("y_map", [xs, us], [f_y(xs, us, p_num)]).map(N)

        self.Rf = veh["tyres"]["front"]["roll_rad"]
        self.Rr = veh["tyres"]["rear"]["roll_rad"]
        self.n_sub, self.h = n_sub, h

    def from_plant(self, x_plant):
        s, vx, vy, r = np.asarray(x_plant, float)[:4]
        return np.array([s, vx, vy, r, vx / self.Rf, vx / self.Rr])

    def predict(self, x0, U_driver):
        """
        x0:       bicycle state (6)
        U_driver: (2, N) driver inputs [delta; r_pedal] for intervals 0..N-1
        Returns (ref (n_signals, N) at nodes 1..N, X (6, N) bicycle states at nodes 1..N)
        """
        X = np.array(self.F_horizon(x0, U_driver))
        Y = np.array(self.f_y_map(X, U_driver))
        return Y, X

    def step(self, x, u_driver):
        return np.array(self.F_step(x, u_driver)).flatten()

    def outputs(self, x, u_driver):
        return np.array(self.f_y(x, u_driver)).flatten()


# ---------------------------------------------------------------- driver inputs
def _smooth_step(t, t0, t1):
    s = np.clip((t - t0) / (t1 - t0), 0.0, 1.0)
    return s * s * (3 - 2 * s)


def make_driver(scenario="step", amp_deg=2.0, t_on=1.0, t_off=3.5, ramp=0.25,
                freq=0.5, n_periods=2, pedal=0.0, csv=None):
    """
    Driver input function t -> (delta [rad], r_pedal) for the bicycle model.
    delta is the road-wheel steer angle.

      step : smoothed step of amp_deg at t_on, back to zero at t_off
      sine : amp_deg * sin(2 pi freq (t - t_on)) for n_periods periods
      csv  : file with header; columns t, delta [rad], optional r_pedal
    """
    amp = np.deg2rad(amp_deg)
    if csv is not None:
        d = np.genfromtxt(csv, delimiter=",", names=True)
        names = d.dtype.names
        for k in ("t", "delta"):
            if k not in names:
                raise KeyError(f"Driver CSV needs a '{k}' column (has {names})")
        tt, dd = np.asarray(d["t"], float), np.asarray(d["delta"], float)
        pp = np.asarray(d["r_pedal"], float) if "r_pedal" in names else np.zeros_like(tt)
        return lambda t: np.vstack([np.interp(t, tt, dd), np.interp(t, tt, pp)])

    if scenario == "step":
        def drv(t):
            t = np.atleast_1d(t)
            d = amp * (_smooth_step(t, t_on, t_on + ramp) - _smooth_step(t, t_off, t_off + ramp))
            return np.vstack([d, np.full_like(t, pedal, dtype=float)])
        return drv
    if scenario == "sine":
        t_end = t_on + n_periods / freq
        def drv(t):
            t = np.atleast_1d(t)
            on = (t >= t_on) & (t <= t_end)
            d = np.where(on, amp * np.sin(2 * np.pi * freq * (t - t_on)), 0.0)
            return np.vstack([d, np.full_like(t, pedal, dtype=float)])
        return drv
    raise ValueError(f"Unknown driver scenario '{scenario}'")
