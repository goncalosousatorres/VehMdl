"""
Ride model following: make the controlled car (7-DOF ride model with four
active suspension actuators, linear MPC) ride like a reference car (passive
7-DOF model with its own parameter set, no actuators).

Loop, every MPC step dt:
    1. predict the reference car over the MPC horizon from its current state
       under its road and manoeuvre input -> reference for the tracked
       signals (ride_mpc.track)
    2. solve the MPC (a QP) on the controlled car's model, apply the first input
    3. step the plant and the reference car with the true road / manoeuvre
       input; go to 1

Reference mode
    default    the reference car runs on its own (open loop) and the MPC tracks
               its trajectory: the controlled car should move exactly like the
               reference car would on the same road.
    --reset    the reference car is re-initialised from the plant state every
               step, as in mpc_follow_bicycle.py: the MPC matches the reference
               car's RESPONSE from wherever the plant is. For ride this works
               less well: the reference car then inherits the plant's
               unsprung states (different unsprung masses, springs, tyres),
               so its predicted body motion is not what the reference car
               would do, and the body error drifts (about 10x larger RMS
               error on the demo bump).

Disturbance over the horizon (--preview):
    none       (default, realistic without sensors) road heights and ax, ay
               held at their current values
    wheelbase  the rear wheels' road is known from what the front wheels have
               already driven over (up to l / vx ahead); front road and
               ax, ay held
    full       the future road and ax, ay are known (offline only, or with a
               perfect road-preview sensor and a known manoeuvre)
The plant and the open-loop reference always get the true input.

Both cars drive the same road (models/ride/road.py) at the same speed vx and
see the same ax, ay; each car's rear wheels see the road after its own
wheelbase. The ride models do not include the planar dynamics: ax, ay are
prescribed, not computed.

For comparison, the reference car's own open-loop response ("target") and
the controlled car without actuation (passive) are always computed.

    python mpc_follow_ride.py --demo --road bump
    python mpc_follow_ride.py --demo --road none --manoeuvre step-ay --amp 6
    python mpc_follow_ride.py --demo --road random --road-class C --preview wheelbase
"""
import argparse
from pathlib import Path

import numpy as np

from control.mpc_ride_7dof import RideMPC
from control.reference_ride import RideReference
from models.ride.discrete import RidePlant
from models.ride.road import RideScenario
from models.ride.sevendof import CORNERS, build_7dof

REAR_ROAD = [2, 3, 6, 7]          # indices of the rear-wheel road inputs in d


def horizon_disturbance(dist, t, dt, N, mode, l, vx):
    """Disturbance the MPC assumes over its horizon, (10, N)."""
    tk = t + dt * (np.arange(N) + 0.5)
    if mode == "full":
        return np.column_stack([dist(tt) for tt in tk])
    D = np.tile(dist(t)[:, None], (1, N))
    if mode == "wheelbase":
        for k, tt in enumerate(tk):
            if tt - t <= l / vx:               # rear wheel position already passed by the front
                D[REAR_ROAD, k] = dist(tt)[REAR_ROAD]
    elif mode != "none":
        raise ValueError(f"Unknown preview mode '{mode}'")
    return D


def run_model_following(mpc, plant, ref, scen, l_plant, T, reset=False, preview="none", verbose=True):
    dt, N = mpc.dt, mpc.N
    dist_p = scen.for_vehicle(l_plant)
    dist_r = scen.for_vehicle(ref.l)
    n_steps = int(round(T / dt))
    x = np.zeros(14)                     # static equilibrium (flat road, ax = ay = 0)
    u = np.zeros(4)
    xr_free = np.zeros(14)               # used when reset = False
    mdl = mpc.mdl

    log = {k: [] for k in ("t", "x", "u", "y", "ref1", "defl", "Fz", "P", "ok", "t_solve", "slack")}
    for i in range(n_steps):
        t = i * dt
        Dp = horizon_disturbance(dist_p, t, dt, N, preview, l_plant, scen.vx)
        Dr = horizon_disturbance(dist_r, t, dt, N, preview, ref.l, scen.vx)
        xr0 = ref.from_plant(x) if reset else xr_free
        R, _ = ref.predict(xr0, Dr)

        res = mpc.solve(x, u, R, Dp)
        if not res["success"] and verbose:
            print(f"  t={t:5.2f}s  QP: {res['status']} (applying the returned iterate)")
        u = res["u0"]

        d = dist_p(t)
        log["t"].append(t)
        log["x"].append(x)
        log["u"].append(u)
        log["y"].append(mpc.outputs(x, u, d))
        log["ref1"].append(R[:, 0])                      # reference for t + dt
        log["defl"].append(mdl["C_defl"] @ x)
        log["Fz"].append(mpc.tyre_loads(x, d))
        log["P"].append(u * (mdl["C_vrel"] @ x))
        log["ok"].append(res["success"])
        log["t_solve"].append(res["t_wall"])
        log["slack"].append(max(res["slack_stroke"].max(), res["slack_Fz"].max()))

        x = plant.step(x, u, t, dist_p)
        if not reset:
            xr_free = ref.step(xr_free, t, dist_r)

    log = {k: np.array(v) for k, v in log.items()}
    log["names"] = mpc.track_names
    return log


def reference_open_loop(ref, scen, T, dt):
    """The reference car's own response to the road / manoeuvre (the target)."""
    dist = scen.for_vehicle(ref.l)
    x = np.zeros(14)
    Y = []
    for i in range(int(round(T / dt))):
        Y.append(ref.outputs(x, dist(i * dt)))
        x = ref.step(x, i * dt, dist)
    return np.array(Y)


def plant_passive(plant, mpc, scen, l_plant, T):
    """The controlled car with the actuators off (u = 0): baseline behaviour."""
    dist = scen.for_vehicle(l_plant)
    x, u0 = np.zeros(14), np.zeros(4)
    Y, Fz = [], []
    for i in range(int(round(T / mpc.dt))):
        t = i * mpc.dt
        d = dist(t)
        Y.append(mpc.outputs(x, u0, d))
        Fz.append(mpc.tyre_loads(x, d))
        x = plant.step(x, u0, t, dist)
    return np.array(Y), np.array(Fz)


def summarise(log, target, passive, Fz_passive, mpc):
    names = log["names"]
    print("\nMatch to the reference car (RMS / max abs error):")
    print(f"  {'signal':>8} | {'MPC vs open-loop ref':>22} | {'MPC vs 1-step ref':>22} | {'passive vs open-loop ref':>24}")
    for j, n in enumerate(names):
        e_ol = log["y"][:, j] - target[:, j]
        e_1 = log["y"][1:, j] - log["ref1"][:-1, j]
        e_p = passive[:, j] - target[:, j]
        print(f"  {n:>8} | {np.sqrt(np.mean(e_ol**2)):10.3e} / {np.abs(e_ol).max():9.3e} |"
              f" {np.sqrt(np.mean(e_1**2)):10.3e} / {np.abs(e_1).max():9.3e} |"
              f" {np.sqrt(np.mean(e_p**2)):11.3e} / {np.abs(e_p).max():10.3e}")
    u, P = log["u"], log["P"]
    print("Actuators: peak |u| " + ", ".join(f"{c} {np.abs(u[:, i]).max():5.0f}" for i, c in enumerate(CORNERS))
          + " N | peak |P| " + ", ".join(f"{np.abs(P[:, i]).max():5.0f}" for i in range(4)) + " W")
    print(f"Min tyre load {log['Fz'].min():.0f} N (passive {Fz_passive.min():.0f} N), stroke used: "
          f"bump {log['defl'].max() * 1e3:.1f} mm, rebound {-log['defl'].min() * 1e3:.1f} mm, "
          f"max soft-limit slack {log['slack'].max():.2e}")
    if min(log["Fz"].min(), Fz_passive.min()) < 0:
        print("  WARNING: negative tyre load = wheel lift; the linear tyre model is not valid there.")
    ts = log["t_solve"]
    print(f"QP ({mpc.solver_name}): {int(log['ok'].sum())}/{len(log['ok'])} steps converged, "
          f"median {1e3 * np.median(ts):.1f} ms, max {1e3 * ts.max():.1f} ms (dt = {1e3 * mpc.dt:.0f} ms)")


def plot(log, target, passive, Fz_passive, mpc, title="", fname=None, show=True):
    import matplotlib.pyplot as plt
    t, names = log["t"], log["names"]
    n = len(names)
    fig, axs = plt.subplots(n + 3, 1, figsize=(9, 2.2 * (n + 3)), sharex=True)
    for j, nm in enumerate(names):
        ang = nm.startswith(("phi", "theta"))
        k = np.rad2deg(1.0) if ang else 1.0
        axs[j].plot(t, k * target[:, j], "k--", lw=1.5, label="reference car (open loop)")
        axs[j].plot(t, k * passive[:, j], color="tab:red", alpha=0.6, label="controlled car, actuators off")
        axs[j].plot(t[1:], k * log["ref1"][:-1, j], ":", color="0.5", label="1-step reference")
        axs[j].plot(t, k * log["y"][:, j], label="controlled car + MPC")
        axs[j].set_ylabel(nm + (" [deg]" if ang and not nm.endswith(("_dot", "_dd")) else ""))
        axs[j].legend(loc="best", fontsize=7)
    for i, c in enumerate(CORNERS):
        axs[n].plot(t, log["u"][:, i], label=c)
        axs[n + 1].plot(t, 1e3 * log["defl"][:, i], label=c)
        axs[n + 2].plot(t, log["Fz"][:, i], label=c)
        axs[n + 2].plot(t, Fz_passive[:, i], ":", color=axs[n + 2].lines[-1].get_color(), alpha=0.6)
    axs[n].axhline(mpc.F_max.max(), color="0.6", lw=0.8); axs[n].axhline(-mpc.F_max.max(), color="0.6", lw=0.8)
    axs[n].set_ylabel("u [N]"); axs[n].legend(fontsize=7, ncol=4)
    if mpc.has_stroke:
        axs[n + 1].axhline(1e3 * mpc.bump, color="0.6", lw=0.8)
        axs[n + 1].axhline(-1e3 * mpc.rebound, color="0.6", lw=0.8)
    axs[n + 1].set_ylabel("defl [mm]\n(+ bump)"); axs[n + 1].legend(fontsize=7, ncol=4)
    axs[n + 2].axhline(mpc.Fz_min, color="0.6", lw=0.8)
    axs[n + 2].set_ylabel("Fz [N]\n(dotted: passive)"); axs[n + 2].legend(fontsize=7, ncol=4)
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
    ap.add_argument("--demo", action="store_true", help="use the demo controlled-car and reference-car YAMLs")
    ap.add_argument("--vehicle", default="data/vehicles/my_vehicle.yaml", help="controlled car (needs a ride section)")
    ap.add_argument("--ref-vehicle", default=None, help="reference car YAML (needs a ride section)")
    ap.add_argument("--settings", default=None, help="settings YAML with a ride_mpc section")
    ap.add_argument("--road", choices=["none", "flat", "bump", "bump-left", "random"], default="bump")
    ap.add_argument("--road-h", type=float, default=0.03, help="bump height [m]")
    ap.add_argument("--road-L", type=float, default=5.0, help="bump length [m]")
    ap.add_argument("--road-t", type=float, default=0.5, help="time the front axle reaches the bump / random road [s]")
    ap.add_argument("--road-class", default="B", help="ISO 8608 class A..E (random road)")
    ap.add_argument("--seed", type=int, default=0, help="random road seed")
    ap.add_argument("--manoeuvre", choices=["none", "step-ay", "sine-ay", "brake", "accel"], default="none")
    ap.add_argument("--amp", type=float, default=5.0, help="manoeuvre amplitude [m/s^2]")
    ap.add_argument("--t-on", type=float, default=0.5, help="manoeuvre start [s]")
    ap.add_argument("--t-off", type=float, default=2.0, help="manoeuvre end, steps only [s]")
    ap.add_argument("--freq", type=float, default=1.0, help="sine-ay frequency [Hz]")
    ap.add_argument("--vx", type=float, default=20.0, help="speed [m/s]")
    ap.add_argument("--T", type=float, default=3.0, help="simulated time [s]")
    ap.add_argument("--reset", action="store_true",
                    help="re-initialise the reference car from the plant every step (default: open loop)")
    ap.add_argument("--preview", choices=["none", "wheelbase", "full"], default="none",
                    help="disturbance the MPC knows over its horizon (see module docstring)")
    ap.add_argument("--qp-solver", default=None, help="CasADi conic plugin (qpoases, osqp, daqp, highs, ...)")
    ap.add_argument("--no-plot", action="store_true")
    ap.add_argument("--save-fig", default=None)
    args = ap.parse_args()

    import yaml
    from core.parameters import load_vehicle_parameters

    root = Path(__file__).resolve().parent

    def resolve(p):
        p = Path(p)
        return str(p if (p.is_file() or p.is_absolute()) else root / p)

    if args.demo:
        args.vehicle = "examples/vehicles/demo_4wd.yaml"
        args.ref_vehicle = args.ref_vehicle or "examples/vehicles/demo_reference_ride.yaml"
        args.settings = args.settings or "examples/settings/demo_ride_follow_settings.yaml"
    if args.ref_vehicle is None:
        ap.error("--ref-vehicle is required (or use --demo)")

    veh = load_vehicle_parameters(resolve(args.vehicle))
    veh_ref = load_vehicle_parameters(resolve(args.ref_vehicle))
    cfg = {}
    if args.settings:
        with open(resolve(args.settings)) as f:
            cfg = dict((yaml.safe_load(f) or {}).get("ride_mpc", {}))
    if args.qp_solver:
        cfg["qp_solver"] = args.qp_solver

    mdl = build_7dof(veh)
    rd = veh["ride"]
    mpc = RideMPC(mdl, rd["actuator_limits"], rd.get("Fz_min", 0.0), cfg)
    plant = RidePlant(mdl, mpc.dt)
    ref = RideReference(veh_ref, mpc.dt, mpc.N, mpc.track_names)
    l_plant = float(veh["geometry"]["l"])

    road = "flat" if args.road == "none" else args.road
    scen = RideScenario(args.vx, road=road, road_h=args.road_h, road_L=args.road_L, road_t_on=args.road_t,
                        road_class=args.road_class, seed=args.seed,
                        manoeuvre=args.manoeuvre, amp=args.amp, t_on=args.t_on, t_off=args.t_off,
                        freq=args.freq)

    print(f"Controlled car : {resolve(args.vehicle)}  (4 active corners, F_max "
          + "/".join(f"{f:.0f}" for f in mpc.F_max[[0, 2]]) + " N f/r)")
    print(f"Reference car  : {resolve(args.ref_vehicle)}  (passive)")
    print(f"Tracking {mpc.track_names}, N = {mpc.N}, dt = {mpc.dt} s "
          f"(horizon {mpc.N * mpc.dt:.2f} s), QP solver {mpc.solver_name}")
    print(f"Road {road}" + (f" (h {args.road_h} m, L {args.road_L} m)" if "bump" in road else "")
          + (f" (ISO 8608 class {args.road_class})" if road == "random" else "")
          + f", manoeuvre {args.manoeuvre}, vx {args.vx} m/s; reference "
          + ("re-initialised from plant every step" if args.reset else "open loop")
          + f", preview {args.preview}")

    log = run_model_following(mpc, plant, ref, scen, l_plant, args.T,
                              reset=args.reset, preview=args.preview)
    target = reference_open_loop(ref, scen, args.T, mpc.dt)
    passive, Fz_passive = plant_passive(plant, mpc, scen, l_plant, args.T)
    summarise(log, target, passive, Fz_passive, mpc)

    if not args.no_plot or args.save_fig:
        if args.no_plot:
            import matplotlib
            matplotlib.use("Agg")
        mode = ("reset each step" if args.reset else "open-loop reference") + f", preview {args.preview}"
        plot(log, target, passive, Fz_passive, mpc,
             title=f"Ride model following ({mode}): road {road}, manoeuvre {args.manoeuvre}, vx = {args.vx} m/s",
             fname=args.save_fig, show=not args.no_plot)
