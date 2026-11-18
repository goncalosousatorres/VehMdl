"""
Full model following, handling + ride (stage 1, one-way coupling): make the
controlled car handle like a bicycle reference AND ride like a passive 7-DOF
reference of the same target car.

Two MPCs in cascade, at two rates:

    driver --> bicycle reference --> handling target (vx, vy, r, ...)
                                          |
             planar NMPC (double track, steer + 4 slip ratios), every dt_p
                                          |
             planar plant (double track), integrated every dt_r
                  |  actual s, vx, ax, ay        |  predicted ax, ay, s over the horizon
                  v                              v
      passive reference 7-DOF  ------------>  ride MPC (4 actuators), every dt_r
      (same ax, ay, same road)   ride target      |
                                             ride plant (controlled car's 7-DOF)

Every planar step dt_p (settings mpc.dt, default 0.05 s), as in mpc_follow_bicycle.py:
    1. bicycle reference over the planar horizon from the plant state
       (re-initialised every step by default)
    2. planar NMPC -> steer and slip-ratio inputs, held for dt_p; its
       predicted trajectory gives ax, ay and s over the next N_p dt_p
Every ride step dt_r (ride_mpc.dt, default 0.01 s, must divide dt_p):
    3. measured ax, ay = the planar plant's load-transfer accelerations
    4. ride disturbance over the ride horizon: ax, ay from the planar
       prediction (--acc-preview planar, default) or held (hold); road from
       --road-preview (none / wheelbase / full, as in mpc_follow_ride.py),
       evaluated at the distance travelled, using the predicted s
    5. passive reference 7-DOF (open loop) predicted over the ride horizon
       -> ride target; ride MPC (QP) -> four actuator forces
    6. step the planar plant, the ride plant, the reference 7-DOF and the
       passive copy of the controlled car with the true ax, ay and road

One-way coupling: the planar plant's tyre loads come from its own
quasi-static load transfer (suspension.k_roll_f/r), not from the ride
plant, so the actuators do not change the handling. Stage 2 would feed the
ride plant's tyre loads back into the planar plant.

Other simplifications:
  - Within one ride step dt_r the ride models get ax, ay held at the value
    measured at the start of the step and the road at s + vx (t - t0).
  - Both cars drive the same road along the plant's path, at the plant's speed.
  - Neither plant has model mismatch to its MPC (same models).

Outputs: two figures (planar and ride) and a summary of both tracking errors.
Comparisons: the bicycle's own open-loop response (handling target), the
double track without MPC (driver steer only), and the controlled car's ride
with the actuators off under the SAME ax, ay and road.

    python mpc_follow_full.py --demo
    python mpc_follow_full.py --demo --scenario sine --amp-deg 2 --freq 0.7
    python mpc_follow_full.py --demo --road random --road-class C --road-preview full
"""
import argparse
from pathlib import Path

import casadi as ca
import numpy as np

from control.mpc_doubletrack_kappa import DoubleTrackKappaMPC
from control.mpc_ride_7dof import RideMPC
from control.reference_bicycle import BicycleReference, make_driver
from control.reference_ride import RideReference
from models.planar.doubletrack_kappa.kinematics import WHEELS
from models.planar.doubletrack_kappa.planar_doubletrack_kappa import build_planar_doubletrack_kappa_model
from models.ride.discrete import RidePlant
from models.ride.road import RideScenario
from models.ride.sevendof import build_7dof
from mpc_dt_kappa import Plant
import mpc_follow_bicycle as fb
import mpc_follow_ride as fr


class FinePlanarPlant:
    """
    Double-track plant integrated every h (the ride step) with the planar
    input held; the load-transfer accelerations z = [ax, ay] are re-solved
    (Newton) at the start of every h, so the ride models see them at the
    ride rate.
    """

    def __init__(self, model, mpc, h, n_rk4=1):
        x, u, z, p = model["x"], model["u"], model["z"], model["p"]
        g = ca.Function("g", [z, ca.vertcat(x, u, p)], [model["g_alg"]])
        self.rf = ca.rootfinder("rf", "newton", g, {"abstol": 1e-10})
        self.p, self.mpc = mpc.p_num, mpc
        hs = h / n_rk4
        Xs, Us, Zs = ca.MX.sym("X", 4), ca.MX.sym("U", 6), ca.MX.sym("Z", 2)
        Xn = Xs
        f = mpc.f_xdot
        for _ in range(n_rk4):
            k1 = f(Xn, Us, Zs)[0]
            k2 = f(Xn + hs / 2 * k1, Us, Zs)[0]
            k3 = f(Xn + hs / 2 * k2, Us, Zs)[0]
            k4 = f(Xn + hs * k3, Us, Zs)[0]
            Xn = Xn + hs / 6 * (k1 + 2 * k2 + 2 * k3 + k4)
        self.F = ca.Function("F_fine", [Xs, Us, Zs], [Xn])
        self.z = np.zeros(2)
        self.log_names = ["ax", "ay"] + [f"T_{w}" for w in WHEELS]
        av = model["all_vars"]
        fl = ca.Function("log", [x, u, z, p], [ca.vertcat(*[av[n] for n in self.log_names])])
        self.f_log = lambda X, U, Z: np.array(fl(X, U, Z, self.p)).flatten()

    def solve_z(self, x, u):
        self.z = np.array(self.rf(self.z, ca.vertcat(x, u, self.p))).flatten()
        return self.z

    def step(self, x, u, z):
        return np.array(self.F(x, u, z)).flatten()


class PlanarPrediction:
    """Interpolates the planar NMPC's predicted s, vx, ax, ay in time and
    anchors them to the current measurement (removes the offset between the
    prediction made at the last planar step and the plant now)."""

    def __init__(self, t0, dt, X, Z):
        self.tx = t0 + dt * np.arange(X.shape[1])          # nodes 0..N
        self.tz = t0 + dt * np.arange(Z.shape[1])          # intervals 0..N-1 (value at their start)
        self.s, self.vx = X[0], X[1]
        self.ax, self.ay = Z[0], Z[1]

    def __call__(self, tq, t_now, meas):
        """meas = (s, vx, ax, ay) at t_now; returns arrays at times tq."""
        out = []
        for tt, y, m in ((self.tx, self.s, meas[0]), (self.tx, self.vx, meas[1]),
                         (self.tz, self.ax, meas[2]), (self.tz, self.ay, meas[3])):
            out.append(m + np.interp(tq, tt, y) - np.interp(t_now, tt, y))
        return out


def ride_horizon(scen, l, t, dt, N, meas, pred, road_mode, acc_mode):
    """Disturbance (10, N) a ride model assumes over its horizon, for a car
    with wheelbase l. meas = (s, vx, ax, ay) now, pred = PlanarPrediction or None."""
    s0, v0, ax0, ay0 = meas
    tk = t + dt * (np.arange(N) + 0.5)
    if pred is not None:
        sk, vk, axk, ayk = pred(tk, t, meas)
    else:
        sk, vk = s0 + v0 * (tk - t), np.full(N, v0)
        axk, ayk = np.full(N, ax0), np.full(N, ay0)
    D = np.empty((10, N))
    if acc_mode == "planar":
        D[8], D[9] = axk, ayk
    elif acc_mode == "hold":
        D[8], D[9] = ax0, ay0
    else:
        raise ValueError(f"Unknown acc preview '{acc_mode}'")
    if road_mode == "full":
        for k in range(N):
            D[:8, k] = scen.road(sk[k], vk[k], l)
    else:
        D[:8] = scen.road(s0, v0, l)[:, None]
        if road_mode == "wheelbase":
            for k in range(N):
                if sk[k] - l <= s0:              # rear tyre on road the front already crossed
                    D[fr.REAR_ROAD, k] = scen.road(sk[k], vk[k], l)[fr.REAR_ROAD]
        elif road_mode != "none":
            raise ValueError(f"Unknown road preview '{road_mode}'")
    return D


def run_full(mpc_p, plant_p, bic, driver, mpc_r, plant_r, ref_r, scen, l_plant, x0, T,
             reset=True, driver_preview=False, road_preview="none", acc_preview="planar", verbose=True):
    dt_p, N_p = mpc_p.dt, mpc_p.N
    dt_r, N_r = mpc_r.dt, mpc_r.N
    ratio = int(round(dt_p / dt_r))
    if abs(ratio * dt_r - dt_p) > 1e-9:
        raise ValueError(f"ride_mpc.dt ({dt_r}) must divide mpc.dt ({dt_p})")
    n_steps = int(round(T / dt_r))

    xp = np.asarray(x0, float)
    up = np.zeros(6)
    xb_free = bic.from_plant(xp)
    xr, ur = np.zeros(14), np.zeros(4)               # controlled car, ride
    xref = np.zeros(14)                              # reference car, ride (open loop)
    xpas = np.zeros(14)                              # controlled car, actuators off
    pred = None
    u0 = np.zeros(4)

    lp = {k: [] for k in ("t", "x", "u", "y", "ref1", "delta_drv", "ok", "t_solve", "T")}
    lr = {k: [] for k in ("t", "y", "ref1", "target", "passive", "Fz_passive", "u", "defl", "Fz", "P",
                          "ok", "t_solve", "slack", "acc", "s", "vx")}

    for i in range(n_steps):
        t = i * dt_r
        # ---------------- planar layer ----------------
        if i % ratio == 0:
            if driver_preview:
                U_drv = driver(t + dt_p * np.arange(N_p))
            else:
                U_drv = np.tile(driver(t), (1, N_p))
            xb0 = bic.from_plant(xp) if reset else xb_free
            Rb, Xb = bic.predict(xb0, U_drv)
            if not reset:
                xb_free = Xb[:, 0]
            res = mpc_p.solve(xp, up, Rb)
            if not res["success"] and verbose:
                print(f"  t={t:5.2f}s  planar NMPC: {res['status']} (applying best iterate)")
            up = res["u0"]
            pred = PlanarPrediction(t, dt_p, res["X"], res["Z"]) if acc_preview == "planar" else None
            z = plant_p.solve_z(xp, up)
            lp["t"].append(t)
            lp["x"].append(xp)
            lp["u"].append(up)
            lp["y"].append(np.array(mpc_p.f_y(xp, up, z)[0]).flatten())
            lp["ref1"].append(Rb[:, 0])
            lp["delta_drv"].append(U_drv[0, 0])
            lp["ok"].append(res["success"])
            lp["t_solve"].append(res["t_wall"])
            lp["T"].append(plant_p.f_log(xp, up, z)[2:])
        else:
            z = plant_p.solve_z(xp, up)

        # ---------------- ride layer ----------------
        meas = (xp[0], xp[1], z[0], z[1])
        Dp = ride_horizon(scen, l_plant, t, dt_r, N_r, meas, pred, road_preview, acc_preview)
        Dr = ride_horizon(scen, ref_r.l, t, dt_r, N_r, meas, pred, road_preview, acc_preview)
        Rr, _ = ref_r.predict(xref, Dr)
        rres = mpc_r.solve(xr, ur, Rr, Dp)
        if not rres["success"] and verbose:
            print(f"  t={t:5.2f}s  ride QP: {rres['status']} (applying the returned iterate)")
        ur = rres["u0"]

        # true disturbance over [t, t + dt_r]: ax, ay held, road along s + vx (tau - t)
        def true_dist(l):
            return lambda tau: np.concatenate([scen.road(xp[0] + xp[1] * (tau - t), xp[1], l), z])
        dist_p, dist_r = true_dist(l_plant), true_dist(ref_r.l)
        d_now = dist_p(t)
        mdl = mpc_r.mdl
        lr["t"].append(t)
        lr["y"].append(mpc_r.outputs(xr, ur, d_now))
        lr["ref1"].append(Rr[:, 0])
        lr["target"].append(ref_r.outputs(xref, dist_r(t)))
        lr["passive"].append(mpc_r.outputs(xpas, u0, d_now))
        lr["Fz_passive"].append(mpc_r.tyre_loads(xpas, d_now))
        lr["u"].append(ur)
        lr["defl"].append(mdl["C_defl"] @ xr)
        lr["Fz"].append(mpc_r.tyre_loads(xr, d_now))
        lr["P"].append(ur * (mdl["C_vrel"] @ xr))
        lr["ok"].append(rres["success"])
        lr["t_solve"].append(rres["t_wall"])
        lr["slack"].append(max(rres["slack_stroke"].max(), rres["slack_Fz"].max()))
        lr["acc"].append(z.copy())
        lr["s"].append(xp[0])
        lr["vx"].append(xp[1])

        # ---------------- step everything ----------------
        xr = plant_r.step(xr, ur, t, dist_p)
        xpas = plant_r.step(xpas, u0, t, dist_p)
        xref = ref_r.step(xref, t, dist_r)
        xp = plant_p.step(xp, up, z)

    lp = {k: np.array(v) for k, v in lp.items()}
    lp["names"] = mpc_p.track_names
    lr = {k: np.array(v) for k, v in lr.items()}
    lr["names"] = mpc_r.track_names
    return lp, lr


def plot_acc(lr, fname=None, show=True):
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(2, 1, figsize=(9, 4), sharex=True)
    ax[0].plot(lr["t"], lr["acc"][:, 0], label="ax")
    ax[0].plot(lr["t"], lr["acc"][:, 1], label="ay")
    ax[0].set_ylabel("[m/s^2]"); ax[0].legend(fontsize=8)
    ax[0].set_title("Planar plant accelerations fed to both ride models")
    ax[1].plot(lr["t"], lr["vx"]); ax[1].set_ylabel("vx [m/s]"); ax[1].set_xlabel("t [s]")
    plt.tight_layout()
    if fname:
        fig.savefig(fname, dpi=130)
    if show:
        plt.show()
    return fig


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--demo", action="store_true", help="use the demo YAMLs")
    ap.add_argument("--vehicle", default="data/vehicles/my_vehicle.yaml",
                    help="controlled car: double-track sections + ride section")
    ap.add_argument("--settings", default="data/settings/model_settings.yaml",
                    help="controlled car's double-track settings (incl. mpc)")
    ap.add_argument("--ride-settings", default=None, help="settings YAML with a ride_mpc section")
    ap.add_argument("--ref-vehicle", default=None, help="target car: bicycle sections + ride section")
    ap.add_argument("--ref-settings", default=None, help="bicycle reference settings YAML")
    # driver / planar
    ap.add_argument("--scenario", choices=["step", "sine"], default="step", help="driver steering input")
    ap.add_argument("--driver", default=None, help="driver input CSV (t, delta [rad], optional r_pedal)")
    ap.add_argument("--amp-deg", type=float, default=2.0, help="road-wheel steer amplitude [deg]")
    ap.add_argument("--freq", type=float, default=0.5, help="sine frequency [Hz]")
    ap.add_argument("--vx0", type=float, default=20.0, help="initial speed [m/s]")
    ap.add_argument("--T", type=float, default=6.0, help="simulated time [s]")
    ap.add_argument("--no-reset", action="store_true", help="run the bicycle open loop")
    ap.add_argument("--driver-preview", action="store_true", help="planar MPC knows the future driver input")
    ap.add_argument("--no-rear-steer", action="store_true", help="force delta_r_max_deg = 0")
    # road / ride
    ap.add_argument("--road", choices=["none", "flat", "bump", "bump-left", "random"], default="none")
    ap.add_argument("--road-h", type=float, default=0.03, help="bump height [m]")
    ap.add_argument("--road-L", type=float, default=5.0, help="bump length [m]")
    ap.add_argument("--road-t", type=float, default=1.5,
                    help="bump / random road starts at s = vx0 * road_t [m]")
    ap.add_argument("--road-class", default="B", help="ISO 8608 class A..E (random road)")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--road-preview", choices=["none", "wheelbase", "full"], default="none",
                    help="road the ride MPC knows over its horizon")
    ap.add_argument("--acc-preview", choices=["planar", "hold"], default="planar",
                    help="ax, ay over the ride horizon: planar NMPC prediction or held")
    ap.add_argument("--qp-solver", default=None)
    ap.add_argument("--no-plot", action="store_true")
    ap.add_argument("--save-fig", default=None, help="file stem: writes <stem>_planar/_ride/_acc.png")
    args = ap.parse_args()

    import yaml
    from core.parameters import load_vehicle_parameters
    from core.load_settings import load_model_settings

    root = Path(__file__).resolve().parent

    def resolve(p):
        p = Path(p)
        return str(p if (p.is_file() or p.is_absolute()) else root / p)

    if args.demo:
        args.vehicle = "examples/vehicles/demo_4wd.yaml"
        args.settings = "examples/settings/demo_4wd_settings.yaml"
        args.ride_settings = args.ride_settings or "examples/settings/demo_ride_follow_settings.yaml"
        args.ref_vehicle = args.ref_vehicle or "examples/vehicles/demo_reference_full.yaml"
        args.ref_settings = args.ref_settings or "examples/settings/demo_reference_bicycle_settings.yaml"
    if args.ref_vehicle is None or args.ref_settings is None:
        ap.error("--ref-vehicle and --ref-settings are required (or use --demo)")

    veh = load_vehicle_parameters(resolve(args.vehicle))
    settings = load_model_settings(resolve(args.settings))
    veh_ref = load_vehicle_parameters(resolve(args.ref_vehicle))
    settings_ref = load_model_settings(resolve(args.ref_settings))
    for v, path in ((veh, args.vehicle), (veh_ref, args.ref_vehicle)):
        if "ride" not in v:
            ap.error(f"{path} has no ride section")

    # planar layer
    cfg = dict(settings.get("mpc", {}))
    if "wheel_limits" in veh:
        cfg["wheel_limits"] = veh["wheel_limits"]
    if args.no_rear_steer:
        cfg["delta_r_max_deg"] = 0.0
    model = build_planar_doubletrack_kappa_model(veh, settings)
    mpc_p = DoubleTrackKappaMPC(model, veh, settings, cfg)
    bic = BicycleReference(veh_ref, settings_ref, mpc_p.dt, mpc_p.N, mpc_p.track_names)

    # ride layer
    rcfg = {}
    if args.ride_settings:
        with open(resolve(args.ride_settings)) as f:
            rcfg = dict((yaml.safe_load(f) or {}).get("ride_mpc", {}))
    if args.qp_solver:
        rcfg["qp_solver"] = args.qp_solver
    mdl = build_7dof(veh)
    rd = veh["ride"]
    mpc_r = RideMPC(mdl, rd["actuator_limits"], rd.get("Fz_min", 0.0), rcfg)
    plant_r = RidePlant(mdl, mpc_r.dt)
    ref_r = RideReference(veh_ref, mpc_r.dt, mpc_r.N, mpc_r.track_names)
    plant_p = FinePlanarPlant(model, mpc_p, mpc_r.dt)
    l_plant = float(veh["geometry"]["l"])

    road = "flat" if args.road == "none" else args.road
    scen = RideScenario(args.vx0, road=road, road_h=args.road_h, road_L=args.road_L, road_t_on=args.road_t,
                        road_class=args.road_class, seed=args.seed)
    driver = (make_driver(csv=resolve(args.driver)) if args.driver else
              make_driver(args.scenario, amp_deg=args.amp_deg, freq=args.freq))

    print(f"Controlled car : {resolve(args.vehicle)}")
    print(f"Target car     : {resolve(args.ref_vehicle)}  (bicycle + passive 7-DOF)")
    print(f"Planar NMPC    : tracks {mpc_p.track_names}, N = {mpc_p.N}, dt = {mpc_p.dt} s, bicycle "
          + ("re-initialised every step" if not args.no_reset else "open loop"))
    print(f"Ride MPC       : tracks {mpc_r.track_names}, N = {mpc_r.N}, dt = {mpc_r.dt} s, "
          f"QP {mpc_r.solver_name}; ax/ay preview {args.acc_preview}, road preview {args.road_preview}")
    print(f"Driver {args.scenario if not args.driver else args.driver}, road {road}, vx0 {args.vx0} m/s, "
          f"T {args.T} s (one-way coupling: planar -> ride)")

    x0 = np.array([0.0, args.vx0, 0.0, 0.0])
    lp, lr = run_full(mpc_p, plant_p, bic, driver, mpc_r, plant_r, ref_r, scen, l_plant, x0, args.T,
                      reset=not args.no_reset, driver_preview=args.driver_preview,
                      road_preview=args.road_preview, acc_preview=args.acc_preview)

    # handling comparisons (at the planar rate)
    target_p = fb.bicycle_open_loop(bic, driver, x0, args.T, mpc_p.dt)
    passive_p = fb.plant_passive(Plant(model, mpc_p), mpc_p, driver, x0, args.T)
    print("\n=== Handling ===")
    fb.summarise(lp, target_p, mpc_p)
    print("Without MPC (driver steer only), vs open-loop bicycle (RMS):  "
          + ", ".join(f"{n} {np.sqrt(np.mean((passive_p[:, j] - target_p[:, j])**2)):.4f}"
                      for j, n in enumerate(lp["names"])))
    acc = lr["acc"]
    print(f"Planar plant: peak |ax| {np.abs(acc[:, 0]).max():.2f}, peak |ay| {np.abs(acc[:, 1]).max():.2f} m/s^2")

    # ride comparisons (at the ride rate, same ax, ay and road for all three)
    print("\n=== Ride ===  (target = passive reference 7-DOF under the plant's ax, ay)")
    fr.summarise(lr, lr["target"], lr["passive"], lr["Fz_passive"], mpc_r)

    if not args.no_plot or args.save_fig:
        if args.no_plot:
            import matplotlib
            matplotlib.use("Agg")
        show = not args.no_plot
        stem = args.save_fig
        mode = ("reset each step" if not args.no_reset else "open-loop bicycle")
        fb.plot(lp, target_p, passive_p, title=f"Handling following ({mode}), vx0 = {args.vx0} m/s",
                fname=f"{stem}_planar.png" if stem else None, show=False)
        fr.plot(lr, lr["target"], lr["passive"], lr["Fz_passive"], mpc_r,
                title=f"Ride following under the planar plant's ax, ay; road {road}, "
                      f"ax/ay preview {args.acc_preview}, road preview {args.road_preview}",
                fname=f"{stem}_ride.png" if stem else None, show=False)
        plot_acc(lr, fname=f"{stem}_acc.png" if stem else None, show=show)
