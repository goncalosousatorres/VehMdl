"""
Model following: make the double-track car (NMPC with front/rear steer and
in-wheel motors) behave like a single-track (bicycle) reference vehicle with
its own parameter set.

Loop, every MPC step dt:
    1. initialise the bicycle from the current plant state (vx, vy, r)
    2. simulate the bicycle over the MPC horizon under the DRIVER's inputs
       (delta, r_pedal) -> reference for the tracked signals (settings.mpc.track)
    3. solve the MPC on the double-track model, apply the first input
    4. step the plant; go to 1 with the new plant state

Because the reference is re-initialised from the plant every step (default),
tracking errors never accumulate in the reference: the MPC is asked to match
the bicycle's RESPONSE from wherever the plant is, not a fixed trajectory.
With --no-reset the bicycle runs independently (open loop) and the MPC tracks
its trajectory instead.

Driver input over the horizon: held at its current value by default (the
controller cannot know what the driver will do next). --preview uses the
future driver input instead, which makes the MPC act before the driver does;
that is only possible offline. For comparison, the bicycle's own open-loop response
to the same driver input is always computed and plotted ("target").

Plant = the MPC's own double-track model (no model mismatch), as in
mpc_dt_kappa.py.
"""
import argparse
from pathlib import Path

import numpy as np

from control.mpc_doubletrack_kappa import DoubleTrackKappaMPC
from control.reference_bicycle import BicycleReference, make_driver
from models.planar.doubletrack_kappa.kinematics import WHEELS
from models.planar.doubletrack_kappa.planar_doubletrack_kappa import build_planar_doubletrack_kappa_model
from mpc_dt_kappa import Plant


def run_model_following(mpc, plant, bic, driver, x0, T, reset=True, preview=False, verbose=True):
    """
    preview = False (default, realistic): the driver input is held at its
    current value over the horizon - the controller does not know what the
    driver will do next. preview = True: the future driver input is used
    (only possible offline; the MPC then anticipates driver actions).
    """
    dt, N = mpc.dt, mpc.N
    n_steps = int(round(T / dt))
    x = np.asarray(x0, float)
    u = np.zeros(6)
    xb_free = bic.from_plant(x)          # used when reset = False

    log = {k: [] for k in ("t", "x", "u", "y", "ref1", "delta_drv", "ok", "t_solve", "T")}
    for i in range(n_steps):
        t = i * dt
        if preview:
            U_drv = driver(t + dt * np.arange(N))                 # (2, N) future inputs
        else:
            U_drv = np.tile(driver(t), (1, N))                    # hold current input
        xb0 = bic.from_plant(x) if reset else xb_free
        R, Xb = bic.predict(xb0, U_drv)
        if not reset:
            xb_free = Xb[:, 0]

        res = mpc.solve(x, u, R)
        if not res["success"] and verbose:
            print(f"  t={t:5.2f}s  solver: {res['status']} (applying best iterate)")
        u = res["u0"]
        x_next, z = plant.step(x, u)

        out = plant.outputs(x, u, z)
        log["t"].append(t)
        log["x"].append(x)
        log["u"].append(u)
        log["y"].append(np.array(mpc.f_y(x, u, z)[0]).flatten())
        log["ref1"].append(R[:, 0])                  # reference for t + dt
        log["delta_drv"].append(U_drv[0, 0])
        log["ok"].append(res["success"])
        log["t_solve"].append(res["t_wall"])
        log["T"].append([out[f"T_{w}"] for w in WHEELS])
        x = x_next

    log = {k: np.array(v) for k, v in log.items()}
    log["names"] = mpc.track_names
    return log


def bicycle_open_loop(bic, driver, x0_plant, T, dt):
    """The bicycle's own response to the driver input (the target behaviour)."""
    n = int(round(T / dt))
    xb = bic.from_plant(x0_plant)
    Y = []
    for i in range(n):
        ud = driver(i * dt)[:, 0]
        Y.append(bic.outputs(xb, ud))
        xb = bic.step(xb, ud)
    return np.array(Y)


def plant_passive(plant, mpc, driver, x0, T):
    """Double track WITHOUT the MPC: driver steer on the front wheels only,
    no rear steer, free-rolling wheels (kappa = 0). Baseline behaviour."""
    n = int(round(T / mpc.dt))
    x = np.asarray(x0, float)
    Y = []
    for i in range(n):
        u = np.zeros(6)
        u[0] = driver(i * mpc.dt)[0, 0]
        x_next, z = plant.step(x, u)
        Y.append(np.array(mpc.f_y(x, u, z)[0]).flatten())
        x = x_next
    return np.array(Y)


def summarise(log, target, mpc):
    names = log["names"]
    print("\nMatch to the bicycle (RMS / max abs error):")
    print(f"  {'signal':>6} | {'vs open-loop bicycle':>22} | {'vs 1-step reference':>22}")
    for j, n in enumerate(names):
        e_ol = log["y"][:, j] - target[:, j]
        e_1 = log["y"][1:, j] - log["ref1"][:-1, j]     # plant at t+dt vs ref made at t
        print(f"  {n:>6} | {np.sqrt(np.mean(e_ol**2)):10.4f} / {np.abs(e_ol).max():9.4f} |"
              f" {np.sqrt(np.mean(e_1**2)):10.4f} / {np.abs(e_1).max():9.4f}")
    ts = log["t_solve"]
    print(f"Solver: {int(log['ok'].sum())}/{len(log['ok'])} steps converged, "
          f"median {1e3 * np.median(ts):.0f} ms, max {1e3 * ts.max():.0f} ms (dt = {1e3 * mpc.dt:.0f} ms)")


def plot(log, target, passive=None, title="", fname=None, show=True):
    import matplotlib.pyplot as plt
    t, names = log["t"], log["names"]
    n = len(names)
    fig, axs = plt.subplots(n + 2, 1, figsize=(9, 2.3 * (n + 2)), sharex=True)
    for j, nm in enumerate(names):
        axs[j].plot(t, target[:, j], "k--", lw=1.5, label="bicycle (open loop)")
        if passive is not None:
            axs[j].plot(t, passive[:, j], color="tab:red", alpha=0.6, label="double track, no MPC")
        axs[j].plot(t[1:], log["ref1"][:-1, j], ":", color="0.5", label="1-step reference")
        axs[j].plot(t, log["y"][:, j], label="double track + MPC")
        axs[j].set_ylabel(nm)
        axs[j].legend(loc="best", fontsize=8)
    u = log["u"]
    a = axs[n]
    a.plot(t, np.rad2deg(log["delta_drv"]), "k--", label=r"driver $\delta$ (bicycle)")
    a.plot(t, np.rad2deg(u[:, 0]), label=r"$\delta_f$")
    a.plot(t, np.rad2deg(u[:, 1]), label=r"$\delta_r$")
    a.set_ylabel("steer [deg]"); a.legend(fontsize=8)
    for i, w in enumerate(WHEELS):
        axs[n + 1].plot(t, log["T"][:, i], label=w)
    axs[n + 1].set_ylabel("T [Nm]"); axs[n + 1].legend(fontsize=8, ncol=4)
    axs[-1].set_xlabel("t [s]")
    axs[0].set_title(title)
    plt.tight_layout()
    if fname:
        fig.savefig(fname, dpi=130)
    if show:
        plt.show()
    return fig


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--demo", action="store_true", help="use the demo plant and reference YAMLs")
    ap.add_argument("--vehicle", default="data/vehicles/my_vehicle.yaml", help="double-track (plant/MPC) vehicle")
    ap.add_argument("--settings", default="data/settings/model_settings.yaml", help="double-track settings (incl. mpc)")
    ap.add_argument("--ref-vehicle", default=None, help="bicycle reference vehicle YAML")
    ap.add_argument("--ref-settings", default=None, help="bicycle reference settings YAML")
    ap.add_argument("--scenario", choices=["step", "sine"], default="step", help="driver steering input")
    ap.add_argument("--driver", default=None, help="driver input CSV (t, delta [rad], optional r_pedal)")
    ap.add_argument("--amp-deg", type=float, default=2.0, help="road-wheel steer amplitude [deg]")
    ap.add_argument("--freq", type=float, default=0.5, help="sine frequency [Hz]")
    ap.add_argument("--vx0", type=float, default=20.0, help="initial speed [m/s]")
    ap.add_argument("--T", type=float, default=6.0, help="simulated time [s]")
    ap.add_argument("--no-reset", action="store_true",
                    help="run the bicycle open loop instead of re-initialising it from the plant")
    ap.add_argument("--preview", action="store_true",
                    help="use the FUTURE driver input over the horizon (offline only; default holds the current input)")
    ap.add_argument("--no-rear-steer", action="store_true", help="force delta_r_max_deg = 0")
    ap.add_argument("--no-plot", action="store_true")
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
        args.ref_vehicle = args.ref_vehicle or "examples/vehicles/demo_reference_bicycle.yaml"
        args.ref_settings = args.ref_settings or "examples/settings/demo_reference_bicycle_settings.yaml"
    if args.ref_vehicle is None or args.ref_settings is None:
        ap.error("--ref-vehicle and --ref-settings are required (or use --demo)")

    veh = load_vehicle_parameters(resolve(args.vehicle))
    settings = load_model_settings(resolve(args.settings))
    veh_ref = load_vehicle_parameters(resolve(args.ref_vehicle))
    settings_ref = load_model_settings(resolve(args.ref_settings))

    cfg = dict(settings.get("mpc", {}))
    if "wheel_limits" in veh:
        cfg["wheel_limits"] = veh["wheel_limits"]
    if args.no_rear_steer:
        cfg["delta_r_max_deg"] = 0.0

    model = build_planar_doubletrack_kappa_model(veh, settings)
    mpc = DoubleTrackKappaMPC(model, veh, settings, cfg)
    plant = Plant(model, mpc)
    bic = BicycleReference(veh_ref, settings_ref, mpc.dt, mpc.N, mpc.track_names)

    driver = (make_driver(csv=resolve(args.driver)) if args.driver else
              make_driver(args.scenario, amp_deg=args.amp_deg, freq=args.freq))

    c = mpc.cfg
    print(f"Plant/MPC : {resolve(args.vehicle)}")
    print(f"Reference : {resolve(args.ref_vehicle)}  (bicycle, {bic.n_sub} RK4 substeps per MPC step)")
    print(f"Tracking {mpc.track_names}, N = {mpc.N}, dt = {mpc.dt} s, "
          f"reference {'re-initialised from plant every step' if not args.no_reset else 'open loop'}, "
          f"driver input {'previewed' if args.preview else 'held over the horizon (no preview)'}")
    print(f"Steer limits used: front {c['delta_f_max_deg']} deg, rear {c['delta_r_max_deg']} deg"
          + ("  [rear steering OFF]" if c["delta_r_max_deg"] == 0 else ""))

    x0 = np.array([0.0, args.vx0, 0.0, 0.0])
    log = run_model_following(mpc, plant, bic, driver, x0, args.T,
                              reset=not args.no_reset, preview=args.preview)
    target = bicycle_open_loop(bic, driver, x0, args.T, mpc.dt)
    passive = plant_passive(plant, mpc, driver, x0, args.T)
    summarise(log, target, mpc)
    print("Without MPC (driver steer only), vs open-loop bicycle (RMS):  "
          + ", ".join(f"{n} {np.sqrt(np.mean((passive[:, j] - target[:, j])**2)):.4f}"
                      for j, n in enumerate(log["names"])))

    if not args.no_plot or args.save_fig:
        if args.no_plot:
            import matplotlib
            matplotlib.use("Agg")
        mode = ("reset each step" if not args.no_reset else "open-loop reference") + \
               (", driver preview" if args.preview else ", no preview")
        plot(log, target, passive, title=f"Model following ({mode}), vx0 = {args.vx0} m/s",
             fname=args.save_fig, show=not args.no_plot)
