"""
Closed-loop NMPC simulation: slip-ratio double-track model with front/rear
steering and in-wheel motors, tracking a reference from another model.

Reference file (--ref):
    .csv  with a header row; column "t" [s] plus one column per tracked signal
    .npz  with array "t" plus one array per tracked signal
    Signal names must match model outputs (vx, vy, r, beta, ax, ay, r_dot, ...)
    and the keys of mpc.track in the settings file. Units: SI, angles in rad.
    The reference is linearly interpolated onto the MPC grid and held at its
    last value beyond the end.

Without --ref a synthetic demo reference is used: constant vx, a smoothed
yaw-rate step and zero sideslip (vy = 0), which needs rear steering.

Plant: the same model (no model mismatch), integrated with RK4 at the MPC
step with the load-transfer accelerations solved exactly (Newton) at each
step. For a robustness study, swap in a different plant.
"""
import argparse
from pathlib import Path

import casadi as ca
import numpy as np

from control.mpc_doubletrack_kappa import DoubleTrackKappaMPC
from models.planar.doubletrack_kappa.kinematics import WHEELS
from models.planar.doubletrack_kappa.planar_doubletrack_kappa import (
    build_planar_doubletrack_kappa_model, U_NAMES,
)


# ---------------------------------------------------------------- reference
def load_reference(path, names):
    path = Path(path)
    if path.suffix == ".npz":
        d = np.load(path)
        data = {k: np.asarray(d[k], float) for k in d.files}
    elif path.suffix == ".csv":
        arr = np.genfromtxt(path, delimiter=",", names=True)
        data = {k: np.asarray(arr[k], float) for k in arr.dtype.names}
    else:
        raise ValueError("Reference must be .csv or .npz")
    missing = [n for n in ["t"] + names if n not in data]
    if missing:
        raise KeyError(f"Reference file is missing signals: {missing}")
    return data


def demo_reference(vx=20.0, r_target=0.3, T=6.0, dt=0.01):
    t = np.arange(0, T + dt, dt)

    def smooth_step(t, t0, t1):
        s = np.clip((t - t0) / (t1 - t0), 0, 1)
        return s * s * (3 - 2 * s)

    r = r_target * (smooth_step(t, 1.0, 1.5) - smooth_step(t, 3.5, 4.0))
    return {"t": t, "vx": np.full_like(t, vx), "vy": np.zeros_like(t), "r": r,
            "beta": np.zeros_like(t)}


def ref_window(ref, names, t_now, dt, N):
    tk = t_now + dt * np.arange(1, N + 1)
    return np.vstack([np.interp(tk, ref["t"], ref[n]) for n in names])


# ---------------------------------------------------------------- plant
class Plant:
    """Same model; algebraic load transfer solved by Newton at every step."""

    def __init__(self, model, mpc):
        x, u, z, p = model["x"], model["u"], model["z"], model["p"]
        g = ca.Function("g", [z, ca.vertcat(x, u, p)], [model["g_alg"]])
        self.rf = ca.rootfinder("rf", "newton", g, {"abstol": 1e-10})
        self.p = mpc.p_num
        self.mpc = mpc
        av = model["all_vars"]
        self.log_names = (["ax", "ay", "r_dot", "beta"] + [f"alpha_{w}" for w in WHEELS]
                          + [f"Fz_raw_{w}" for w in WHEELS] + [f"T_{w}" for w in WHEELS])
        self.f_log = ca.Function("log", [x, u, z, p], [ca.vertcat(*[av[n] for n in self.log_names])])
        self.z = np.zeros(2)

    def solve_z(self, x, u):
        self.z = np.array(self.rf(self.z, ca.vertcat(x, u, self.p))).flatten()
        return self.z

    def step(self, x, u):
        z = self.solve_z(x, u)
        return np.array(self.mpc.F_step(x, u, z)).flatten(), z

    def outputs(self, x, u, z):
        return dict(zip(self.log_names, np.array(self.f_log(x, u, z, self.p)).flatten()))


# ---------------------------------------------------------------- main loop
def run_closed_loop(mpc, plant, ref, x0, T, verbose=True):
    names = mpc.track_names
    dt, N = mpc.dt, mpc.N
    n_steps = int(round(T / dt))
    x = np.asarray(x0, float)
    u = np.zeros(6)
    log = {"t": [], "x": [], "u": [], "y": [], "ref": [], "ok": [], "t_solve": [], "out": []}
    f_y = mpc.f_y

    for i in range(n_steps):
        t = i * dt
        R = ref_window(ref, names, t, dt, N)
        res = mpc.solve(x, u, R)
        if not res["success"] and verbose:
            print(f"  t={t:5.2f}s  solver: {res['status']} (applying best iterate)")
        u = res["u0"]
        x_next, z = plant.step(x, u)

        log["t"].append(t)
        log["x"].append(x)
        log["u"].append(u)
        log["y"].append(np.array(f_y(x, u, z)[0]).flatten())
        log["ref"].append(np.array([np.interp(t, ref["t"], ref[n]) for n in names]))
        log["ok"].append(res["success"])
        log["t_solve"].append(res["t_wall"])
        log["out"].append(plant.outputs(x, u, z))
        x = x_next

    out = {k: np.array(v) for k, v in log.items() if k != "out"}
    out["out"] = {k: np.array([o[k] for o in log["out"]]) for k in log["out"][0]}
    out["names"] = names
    return out


def summarise(log, mpc):
    print("\nTracking RMS error:")
    for j, n in enumerate(log["names"]):
        e = log["y"][:, j] - log["ref"][:, j]
        print(f"  {n:>6}: {np.sqrt(np.mean(e ** 2)):.4f}   (max {np.abs(e).max():.4f})")
    o = log["out"]
    a_max = max(np.abs(o[f"alpha_{w}"]).max() for w in WHEELS)
    fz_min = min(o[f"Fz_raw_{w}"].min() for w in WHEELS)
    print(f"Max |alpha| = {np.rad2deg(a_max):.2f} deg (limit {mpc.cfg['alpha_max_deg']}), "
          f"min Fz_raw = {fz_min:.0f} N")
    print(f"Solver: {int(np.sum(log['ok']))}/{len(log['ok'])} steps converged, "
          f"solve time median {1e3 * np.nanmedian(log['t_solve']):.0f} ms, "
          f"max {1e3 * np.nanmax(log['t_solve']):.0f} ms (dt = {1e3 * mpc.dt:.0f} ms)")


def plot_closed_loop(log, fname=None, show=True):
    import matplotlib.pyplot as plt
    t = log["t"]
    names = log["names"]
    n = len(names)
    fig, axs = plt.subplots(n + 3, 1, figsize=(9, 2.2 * (n + 3)), sharex=True)
    for j, nm in enumerate(names):
        axs[j].plot(t, log["ref"][:, j], "k--", label="reference")
        axs[j].plot(t, log["y"][:, j], label="MPC")
        axs[j].set_ylabel(nm)
        axs[j].legend(loc="best", fontsize=8)
    u = log["u"]
    axs[n].plot(t, np.rad2deg(u[:, 0]), label=r"$\delta_f$")
    axs[n].plot(t, np.rad2deg(u[:, 1]), label=r"$\delta_r$")
    axs[n].set_ylabel("steer [deg]"); axs[n].legend(fontsize=8)
    for i, w in enumerate(WHEELS):
        axs[n + 1].plot(t, u[:, 2 + i], label=w)
    axs[n + 1].set_ylabel(r"$\kappa$ [-]"); axs[n + 1].legend(fontsize=8, ncol=4)
    for w in WHEELS:
        axs[n + 2].plot(t, log["out"][f"T_{w}"], label=w)
    axs[n + 2].set_ylabel("T [Nm]"); axs[n + 2].legend(fontsize=8, ncol=4)
    axs[-1].set_xlabel("t [s]")
    plt.tight_layout()
    if fname:
        fig.savefig(fname, dpi=130)
    if show:
        plt.show()
    return fig


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--demo", action="store_true", help="demo vehicle + settings YAMLs")
    ap.add_argument("--vehicle", default="data/vehicles/my_vehicle.yaml")
    ap.add_argument("--settings", default="data/settings/model_settings.yaml")
    ap.add_argument("--ref", default=None, help="reference .csv/.npz (default: synthetic demo)")
    ap.add_argument("--T", type=float, default=None, help="simulated time [s] (default: reference length)")
    ap.add_argument("--vx0", type=float, default=None, help="initial vx [m/s] (default: reference at t=0)")
    ap.add_argument("--no-plot", action="store_true")
    ap.add_argument("--no-rear-steer", action="store_true",
                    help="force delta_r_max_deg = 0 (overrides the settings file)")
    ap.add_argument("--save-fig", default=None)
    args = ap.parse_args()

    from core.parameters import load_vehicle_parameters
    from core.load_settings import load_model_settings

    root = Path(__file__).resolve().parent

    def resolve(p):
        p = Path(p)
        return str(p if (p.is_file() or p.is_absolute()) else root / p)

    if args.demo:
        args.vehicle = "examples/vehicles/demo_4wd.yaml"
        args.settings = "examples/settings/demo_4wd_settings.yaml"
    veh = load_vehicle_parameters(resolve(args.vehicle))
    settings = load_model_settings(resolve(args.settings))

    cfg = dict(settings.get("mpc", {}))
    if "wheel_limits" in veh:
        cfg["wheel_limits"] = veh["wheel_limits"]
    if args.no_rear_steer:
        cfg["delta_r_max_deg"] = 0.0

    model = build_planar_doubletrack_kappa_model(veh, settings)
    mpc = DoubleTrackKappaMPC(model, veh, settings, cfg)
    plant = Plant(model, mpc)

    ref = load_reference(resolve(args.ref), mpc.track_names) if args.ref else demo_reference()
    T = args.T if args.T is not None else float(ref["t"][-1])
    vx0 = args.vx0 if args.vx0 is not None else (
        float(np.interp(0, ref["t"], ref["vx"])) if "vx" in ref else 20.0)
    x0 = np.array([0.0, vx0, 0.0, 0.0])

    c = mpc.cfg
    print(f"Settings: {resolve(args.settings)}  (section 'mpc' overrides the code defaults)")
    print(f"Steer limits used: front {c['delta_f_max_deg']} deg, rear {c['delta_r_max_deg']} deg"
          + ("  [rear steering OFF]" if c["delta_r_max_deg"] == 0 else ""))
    print(f"Tracking {mpc.track_names} with N = {mpc.N}, dt = {mpc.dt} s, T = {T} s")
    log = run_closed_loop(mpc, plant, ref, x0, T)
    summarise(log, mpc)

    if not args.no_plot or args.save_fig:
        if args.no_plot:
            import matplotlib
            matplotlib.use("Agg")
        plot_closed_loop(log, fname=args.save_fig, show=not args.no_plot)
