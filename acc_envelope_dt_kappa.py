"""
Acceleration envelope in (ax, ay, r_dot) for a given planar state (vx, vy, r).

Question answered: from this vehicle state, how much can I accelerate along a
chosen direction in (ax, ay, r_dot)-space?

Model: models/planar/doubletrack_kappa (4 independent slip ratios, front and
rear steering, no powertrain, quasi-steady wheels).

For a unit direction d (in scaled space), solve

    max_w   lam  -  reg * (sum kappa_i^2 + delta_f^2 + delta_r^2)
    s.t.    [ax, ay, L * r_dot] = lam * d          (ray / direction)
            [ax_lt, ay_lt] = [ax, ay]              (load-transfer consistency)
            |alpha_i| <= alpha_max,  |kappa_i| <= kappa_max
            |delta_f| <= delta_f_max, |delta_r| <= delta_r_max
            Fz_raw_i >= Fz_min                      (no wheel lift)
            optional per-wheel actuator limits on T_i = R Fx_i, P_i = T_i w_i

    w = [delta_f, delta_r, kappa_fl..rr, ax_lt, ay_lt, lam]

ax, ay are CG accelerations in the body frame (= F/m), r_dot = Mz/Iz.
r_dot is scaled by a length L (default: radius of gyration sqrt(Iz/m)) so the
three components have the same units [m/s^2] and the direction is meaningful.

The NLP is built ONCE with (vx, vy, r, d) as NLP parameters, so sweeps over
directions or states only re-solve, they do not rebuild.

Caveats
- The small regulariser makes the over-actuated problem (6 inputs, 3 targets)
  well-posed; it biases lam by a negligible amount for small reg.
- lam is free: if the origin (zero acceleration) is not attainable from the
  given state, the result can be negative or the problem infeasible.
- Wheel inertia is neglected (T = R Fx).
"""
import argparse

import casadi as ca
import numpy as np

from models.planar.doubletrack_kappa.planar_doubletrack_kappa import (
    build_planar_doubletrack_kappa_model,
)
from models.planar.doubletrack_kappa.kinematics import WHEELS
from core.parameters import extract_param_vector

DEFAULT_CFG = {
    "alpha_max_deg": 15.0,
    "kappa_max": 0.25,
    "delta_f_max_deg": 25.0,
    "delta_r_max_deg": 5.0,      # set 0.0 to disable rear steering
    "r_dot_scale": None,         # None -> radius of gyration sqrt(Iz/m)
    "reg": 1e-4,
    "Fz_min": 0.0,
    "wheel_limits": None,        # {"front": {...}, "rear": {...}}, see examples/vehicles/demo_4wd.yaml
    # Smooth replacement for simple_pac's combined-slip clipping (if_else, which
    # IPOPT handles badly): use pure-slip forces (combined_slip: False) and add
    # (Fx/(mu_x Fz))^2 + (Fy/(mu_y Fz))^2 <= 1 per tyre. For a max-acceleration
    # problem the attainable force set is the same as with the clipping.
    # Leave False for MF52 combined slip (already smooth).
    "friction_ellipse_constraint": False,
    "ipopt": {
        "ipopt.print_level": 0,
        "ipopt.sb": "yes",
        "ipopt.tol": 1e-6,
        "ipopt.constr_viol_tol": 1e-6,
        "ipopt.max_iter": 500,
        "print_time": False,
    },
}

W_NAMES = ["delta_f", "delta_r", "kappa_fl", "kappa_fr", "kappa_rl", "kappa_rr",
           "ax_lt", "ay_lt", "lam"]


def direction_from_angles(theta, phi):
    """
    Unit direction in scaled (ax, ay, L*r_dot) space.
    theta: angle in the ax-ay plane, from +ax towards +ay [rad]
    phi:   elevation towards +r_dot [rad]
    """
    return np.array([np.cos(phi) * np.cos(theta),
                     np.cos(phi) * np.sin(theta),
                     np.sin(phi)])


def build_envelope_solver(model, veh, settings, cfg=None):
    cfg = {**DEFAULT_CFG, **(cfg or {})}

    p_vals = extract_param_vector(veh, model["p_names"]) if model["p_names"] else []
    L = cfg["r_dot_scale"] or float(np.sqrt(veh["mass"]["Iz"] / veh["mass"]["m"]))

    av = model["all_vars"]
    names_alpha = [f"alpha_{n}" for n in WHEELS]
    names_Fz = [f"Fz_raw_{n}" for n in WHEELS]
    names_T = [f"T_{n}" for n in WHEELS]
    names_P = [f"P_{n}" for n in WHEELS]
    names_w = [f"w_{n}" for n in WHEELS]

    report_names = (["ax", "ay", "r_dot", "beta", "vx_dot", "vy_dot", "Mz"]
                    + [f"kappa_{n}" for n in WHEELS] + names_alpha
                    + [f"Fx_{n}" for n in WHEELS] + [f"Fy_{n}" for n in WHEELS]
                    + [f"Fz_{n}" for n in WHEELS] + names_Fz + names_T + names_P + names_w)

    f_all = ca.Function(
        "f_all",
        [model["x"], model["u"], model["z"], model["p"]],
        [ca.vertcat(*[av[k] for k in report_names]), model["g_alg"]],
    )

    # Decision variables and NLP parameters
    w = ca.MX.sym("w", len(W_NAMES))
    u, zalg, lam = w[0:6], w[6:8], w[8]
    par = ca.MX.sym("par", 6)  # [vx, vy, r, d_ax, d_ay, d_rdot]
    x = ca.vertcat(0.0, par[0], par[1], par[2])
    d = par[3:6]

    rep, g_alg = f_all(x, u, zalg, ca.DM(p_vals) if len(p_vals) else ca.DM())
    idx = {k: i for i, k in enumerate(report_names)}

    def R(name):
        return rep[idx[name]]

    a_scaled = ca.vertcat(R("ax"), R("ay"), L * R("r_dot"))

    g, lbg, ubg = [], [], []

    g.append(a_scaled - lam * d);          lbg += [0.0] * 3; ubg += [0.0] * 3
    g.append(g_alg);                       lbg += [0.0] * 2; ubg += [0.0] * 2

    a_max = np.deg2rad(cfg["alpha_max_deg"])
    g.append(ca.vertcat(*[R(k) for k in names_alpha])); lbg += [-a_max] * 4; ubg += [a_max] * 4

    g.append(ca.vertcat(*[R(k) for k in names_Fz]));    lbg += [cfg["Fz_min"]] * 4; ubg += [ca.inf] * 4

    if cfg["friction_ellipse_constraint"]:
        if settings["tyre_model"].get("combined_slip", False):
            raise ValueError("friction_ellipse_constraint expects tyre_model.combined_slip = False")
        for n in WHEELS:
            tp = veh["tyres"]["front" if n[0] == "f" else "rear"]
            Fz = R(f"Fz_{n}")
            g.append((R(f"Fx_{n}") / (tp["mu_x"] * Fz)) ** 2 + (R(f"Fy_{n}") / (tp["mu_y"] * Fz)) ** 2)
            lbg.append(-ca.inf); ubg.append(1.0)

    limits = cfg["wheel_limits"] or {}
    for n in WHEELS:
        lim = limits.get("front" if n[0] == "f" else "rear", {})
        T, P = R(f"T_{n}"), R(f"P_{n}")
        if lim.get("T_drive_max") is not None or lim.get("T_brake_max") is not None:
            g.append(T)
            lbg.append(-lim["T_brake_max"] if lim.get("T_brake_max") is not None else -ca.inf)
            ubg.append(lim["T_drive_max"] if lim.get("T_drive_max") is not None else ca.inf)
        if lim.get("P_drive_max") is not None:
            g.append(P); lbg.append(-ca.inf); ubg.append(lim["P_drive_max"])

    kappas = w[2:6]
    J = -lam + cfg["reg"] * (ca.sumsqr(kappas) + w[0] ** 2 + w[1] ** 2)

    solver = ca.nlpsol("acc_envelope", "ipopt",
                       {"x": w, "p": par, "f": J, "g": ca.vertcat(*g)}, cfg["ipopt"])

    df, dr = np.deg2rad(cfg["delta_f_max_deg"]), np.deg2rad(cfg["delta_r_max_deg"])
    km = cfg["kappa_max"]
    lbw = np.array([-df, -dr, -km, -km, -km, -km, -100.0, -100.0, -np.inf])
    ubw = np.array([ df,  dr,  km,  km,  km,  km,  100.0,  100.0,  np.inf])

    return {
        "solver": solver, "lbw": lbw, "ubw": ubw,
        "lbg": np.array(lbg, dtype=float), "ubg": np.array(ubg, dtype=float),
        "f_all": f_all, "report_names": report_names, "p_vals": p_vals,
        "L": L, "cfg": cfg,
    }


def solve_direction(bundle, state, direction, w0=None):
    """
    state:     (vx, vy, r)
    direction: 3-vector in scaled (ax, ay, L*r_dot) space (normalised here)
    w0:        warm start (len 9), e.g. previous solution's "w"
    """
    d = np.asarray(direction, dtype=float)
    d = d / np.linalg.norm(d)
    vx, vy, r = state

    if w0 is None:
        w0 = np.zeros(len(W_NAMES))
        w0[8] = 1.0

    sol = bundle["solver"](x0=w0, p=np.r_[vx, vy, r, d],
                           lbx=bundle["lbw"], ubx=bundle["ubw"],
                           lbg=bundle["lbg"], ubg=bundle["ubg"])
    stats = bundle["solver"].stats()
    w_opt = np.array(sol["x"]).flatten()

    x = ca.DM([0.0, vx, vy, r])
    rep, g_alg = bundle["f_all"](x, w_opt[0:6], w_opt[6:8],
                                 ca.DM(bundle["p_vals"]) if len(bundle["p_vals"]) else ca.DM())
    rep = np.array(rep).flatten()
    vals = dict(zip(bundle["report_names"], rep))

    return {
        "success": bool(stats["success"]),
        "status": stats["return_status"],
        "lam": float(w_opt[8]),
        "ax": vals["ax"], "ay": vals["ay"], "r_dot": vals["r_dot"],
        "w": w_opt,
        "inputs": dict(zip(W_NAMES, w_opt)),
        "vals": vals,
        "g_alg_res": np.array(g_alg).flatten(),
    }


def sweep_envelope(bundle, state, n_theta=36, n_phi=13):
    """
    Sweep directions on a (phi, theta) grid covering the whole sphere:
    phi in [-90, 90] deg (n_phi levels, poles included), theta in [0, 360).

    Returns (grid, W):
      grid: (n_phi, n_theta, 7) with columns [theta, phi, ax, ay, r_dot, lam, success]
      W:    (n_phi, n_theta, 9) optimal decision vectors (NaN where not converged),
            used as warm starts by refine_envelope.
    At the poles (phi = +-90 deg) theta has no meaning: the pure +-r_dot
    direction is solved once and copied across theta.

    Multi-start: IPOPT is a local solver and the problem is non-convex. A
    single warm start along theta can lock onto a poor local maximum and
    carry it around the ring (seen as a fold in the surface). Each direction
    is therefore solved from (1) the previous theta, (2) the same theta on the
    previous ring and (3) a cold start, and the best converged lam is kept.
    This reduces, but cannot guarantee against, local optima.
    """
    phis = np.linspace(-np.pi / 2, np.pi / 2, n_phi)
    thetas = np.linspace(0, 2 * np.pi, n_theta, endpoint=False)
    grid = np.full((n_phi, n_theta, 7), np.nan)
    W = np.full((n_phi, n_theta, len(W_NAMES)), np.nan)
    w_prev_ring = [None] * n_theta

    for i, phi in enumerate(phis):
        is_pole = np.isclose(abs(phi), np.pi / 2)
        w_ring = [None] * n_theta
        w_prev_theta = None
        for j, theta in enumerate(thetas):
            if is_pole and j > 0:
                grid[i, j] = grid[i, 0]
                grid[i, j, 0] = theta
                W[i, j] = W[i, 0]
                w_ring[j] = w_ring[0]
                continue

            d = direction_from_angles(theta, phi)
            starts = [w for w in (w_prev_theta, w_prev_ring[j]) if w is not None] + [None]
            best = None
            for w0 in starts:
                res = solve_direction(bundle, state, d, w0)
                if res["success"] and (best is None or not best["success"] or res["lam"] > best["lam"] + 1e-6):
                    best = res
                elif best is None:
                    best = res

            grid[i, j] = (theta, phi, best["ax"], best["ay"], best["r_dot"], best["lam"], best["success"])
            if best["success"]:
                W[i, j] = best["w"]
                w_prev_theta = best["w"]
                w_ring[j] = best["w"]
        w_prev_ring = w_ring
    return grid, W


def _neighbours(i, j, n_phi, n_theta):
    """Grid neighbours: periodic in theta, clamped in phi."""
    nb = [(i, (j - 1) % n_theta), (i, (j + 1) % n_theta)]
    if i > 0:
        nb.append((i - 1, j))
    if i < n_phi - 1:
        nb.append((i + 1, j))
    return nb


def refine_envelope(bundle, state, grid, W, rel_tol=0.02, max_passes=3, verbose=True):
    """
    Physical smoothing: find "dents" (points whose lam is more than rel_tol
    below the mean of their grid neighbours; a smooth envelope radius is close
    to its neighbour mean, a slope is not a dent) and re-solve them warm-started
    from each neighbour's solution, keeping the result only if lam improves.

    Dents in an envelope computed by a local solver are usually local optima,
    not physics. This step only ever raises lam to a value the solver actually
    reached, so it never overstates the envelope. A dent that survives all
    starts may be real (a constraint switching), or a local optimum no
    neighbour leads out of. Modifies grid and W in place.
    """
    n_phi, n_theta = grid.shape[:2]
    for p in range(max_passes):
        n_dent = n_fixed = 0
        for i in range(1, n_phi - 1):          # poles are a single solve, skip
            for j in range(n_theta):
                nbs = [(a, b) for a, b in _neighbours(i, j, n_phi, n_theta) if grid[a, b, 6] > 0.5]
                if not nbs:
                    continue
                lam_nb = float(np.mean([grid[a, b, 5] for a, b in nbs]))
                ok = grid[i, j, 6] > 0.5
                if ok and grid[i, j, 5] >= lam_nb - rel_tol * abs(lam_nb):
                    continue
                n_dent += 1
                d = direction_from_angles(grid[i, j, 0], grid[i, j, 1])
                best = None
                for a, b in nbs:
                    res = solve_direction(bundle, state, d, W[a, b])
                    if res["success"] and (best is None or res["lam"] > best["lam"]):
                        best = res
                if best is not None and (not ok or best["lam"] > grid[i, j, 5] + 1e-6):
                    grid[i, j, 2:7] = (best["ax"], best["ay"], best["r_dot"], best["lam"], 1.0)
                    W[i, j] = best["w"]
                    n_fixed += 1
        if verbose:
            print(f"  refine pass {p + 1}: {n_dent} dents, {n_fixed} improved")
        if n_fixed == 0:
            break
    return grid, W


def smooth_envelope_for_plot(grid, L, iterations=2, weight=0.5):
    """
    COSMETIC smoothing for plotting only: Laplacian smoothing of the radius
    lam(theta, phi) over the direction grid (periodic in theta), then mapped
    back to (ax, ay, r_dot) along the same directions.

    This changes the data: bumps are lowered and dents are raised, so the
    smoothed surface can over- or understate what the car can do. Use it for
    presentation; use the unsmoothed grid for any numbers.
    """
    g = grid.copy()
    lam = np.where(g[..., 6] > 0.5, g[..., 5], np.nan)
    n_phi, n_theta = lam.shape
    for _ in range(iterations):
        new = lam.copy()
        for i in range(1, n_phi - 1):
            for j in range(n_theta):
                vals = [lam[a, b] for a, b in _neighbours(i, j, n_phi, n_theta)]
                vals = [v for v in vals if np.isfinite(v)]
                if np.isfinite(lam[i, j]) and vals:
                    new[i, j] = (1 - weight) * lam[i, j] + weight * np.mean(vals)
        lam = new
    d = np.stack([direction_from_angles(t, p) for t, p in zip(g[..., 0].ravel(), g[..., 1].ravel())])
    d = d.reshape(n_phi, n_theta, 3)
    g[..., 2] = lam * d[..., 0]
    g[..., 3] = lam * d[..., 1]
    g[..., 4] = lam * d[..., 2] / L
    g[..., 5] = lam
    return g


def plot_envelope_surface(grid, title="", fname=None, show=True):
    """
    Surface of the acceleration envelope from sweep_envelope's (phi, theta)
    grid. Directions that failed to converge are left as holes (NaN), not
    interpolated over, so missing data stays visible.
    """
    import matplotlib.pyplot as plt

    ok = grid[..., 6] > 0.5
    AX, AY, RD = [np.where(ok, grid[..., k], np.nan) for k in (2, 3, 4)]
    # close the surface in theta: repeat the first column at 360 deg
    AX, AY, RD = [np.hstack([A, A[:, :1]]) for A in (AX, AY, RD)]

    fig = plt.figure(figsize=(9, 7))
    ax3d = fig.add_subplot(111, projection="3d")
    norm = plt.Normalize(np.nanmin(RD), np.nanmax(RD))
    colors = plt.cm.viridis(norm(np.nan_to_num(RD)))
    ax3d.plot_surface(AY, AX, RD, facecolors=colors, rstride=1, cstride=1,
                      edgecolor="k", linewidth=0.2, alpha=0.85, shade=False)
    mappable = plt.cm.ScalarMappable(norm=norm, cmap="viridis")
    fig.colorbar(mappable, ax=ax3d, shrink=0.7, label=r"$\dot r$ [rad/s$^2$]")

    n_bad = int((~ok).sum())
    ax3d.set_xlabel(r"$a_y$ [m/s$^2$]")
    ax3d.set_ylabel(r"$a_x$ [m/s$^2$]")
    ax3d.set_zlabel(r"$\dot r$ [rad/s$^2$]")
    ax3d.set_title(title + (f"\n({n_bad} directions not converged, shown as holes)" if n_bad else ""))
    ax3d.view_init(elev=20, azim=-135)
    plt.tight_layout()
    if fname:
        fig.savefig(fname, dpi=150)
    if show:
        plt.show()
    return fig


def print_result(res, L):
    v = res["vals"]
    i = res["inputs"]
    print(f"  status   : {res['status']}  (lam = {res['lam']:.3f} m/s^2 scaled)")
    print(f"  ax, ay   : {res['ax']:+.3f}, {res['ay']:+.3f} m/s^2   r_dot: {res['r_dot']:+.3f} rad/s^2"
          f"  (L*r_dot = {L * res['r_dot']:+.3f})")
    print(f"  delta    : f {np.rad2deg(i['delta_f']):+.2f} deg, r {np.rad2deg(i['delta_r']):+.2f} deg")
    print("  kappa    : " + ", ".join(f"{n} {v['kappa_' + n]:+.4f}" for n in WHEELS))
    print("  alpha    : " + ", ".join(f"{n} {np.rad2deg(v['alpha_' + n]):+.2f}" for n in WHEELS) + " deg")
    print("  Fz_raw   : " + ", ".join(f"{n} {v['Fz_raw_' + n]:7.0f}" for n in WHEELS) + " N")
    print("  T        : " + ", ".join(f"{n} {v['T_' + n]:+7.0f}" for n in WHEELS) + " Nm")
    print("  P        : " + ", ".join(f"{n} {v['P_' + n] / 1e3:+6.1f}" for n in WHEELS) + " kW")


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--demo", action="store_true",
                    help="use examples/vehicles/demo_4wd.yaml + examples/settings/demo_4wd_settings.yaml")
    ap.add_argument("--vehicle", default="data/vehicles/my_vehicle.yaml")
    ap.add_argument("--settings", default="data/settings/model_settings.yaml")
    ap.add_argument("--vx", type=float, default=20.0)
    ap.add_argument("--vy", type=float, default=0.0)
    ap.add_argument("--r", type=float, default=0.0)
    ap.add_argument("--no-plot", action="store_true")
    ap.add_argument("--no-rear-steer", action="store_true",
                    help="force delta_r_max_deg = 0 (overrides the settings file)")
    ap.add_argument("--save", default=None, help="save sweep grid to .npz")
    ap.add_argument("--save-fig", default=None, help="save the surface plot (e.g. envelope.png)")
    ap.add_argument("--n-theta", type=int, default=36, help="directions around the ax-ay plane")
    ap.add_argument("--n-phi", type=int, default=13, help="elevation levels from -90 to 90 deg")
    ap.add_argument("--refine-passes", type=int, default=3,
                    help="re-solve dents from neighbour solutions (0 = off); never overstates")
    ap.add_argument("--smooth", type=int, default=0,
                    help="cosmetic Laplacian smoothing iterations for the PLOT only (0 = off)")
    args = ap.parse_args()

    from core.parameters import load_vehicle_parameters
    from core.load_settings import load_model_settings

    from pathlib import Path

    repo_root = Path(__file__).resolve().parent

    def resolve(path):
        """Use the path as given if it exists, else relative to the repo root."""
        p = Path(path)
        if p.is_file() or p.is_absolute():
            return str(p)
        return str(repo_root / p)

    if args.demo:
        args.vehicle = "examples/vehicles/demo_4wd.yaml"
        args.settings = "examples/settings/demo_4wd_settings.yaml"
    args.vehicle, args.settings = resolve(args.vehicle), resolve(args.settings)
    print(f"Vehicle : {args.vehicle}\nSettings: {args.settings}")
    veh = load_vehicle_parameters(args.vehicle)
    settings = load_model_settings(args.settings)

    # Script options from the settings file, actuator limits from the vehicle file
    cfg = dict(settings.get("acc_envelope", {}))
    if "wheel_limits" in veh:
        cfg["wheel_limits"] = veh["wheel_limits"]
    if args.no_rear_steer:
        cfg["delta_r_max_deg"] = 0.0

    model = build_planar_doubletrack_kappa_model(veh, settings)
    bundle = build_envelope_solver(model, veh, settings, cfg)
    state = (args.vx, args.vy, args.r)
    L = bundle["L"]
    c = bundle["cfg"]
    print(f"Settings: {args.settings}  (section 'acc_envelope' overrides the code defaults)")
    print(f"Steer limits used: front {c['delta_f_max_deg']} deg, rear {c['delta_r_max_deg']} deg"
          + ("  [rear steering OFF]" if c["delta_r_max_deg"] == 0 else ""))

    print(f"State: vx = {args.vx} m/s, vy = {args.vy} m/s, r = {args.r} rad/s   (L = {L:.3f} m)")
    for label, d in [("+ax", (1, 0, 0)), ("-ax", (-1, 0, 0)), ("+ay", (0, 1, 0)),
                     ("+r_dot", (0, 0, 1)), ("-r_dot", (0, 0, -1))]:
        print(f"\nDirection {label}:")
        print_result(solve_direction(bundle, state, d), L)

    grid, W = sweep_envelope(bundle, state, n_theta=args.n_theta, n_phi=args.n_phi)
    ok = grid[..., 6] > 0.5
    print(f"\nSweep: {ok.sum()}/{ok.size} grid points converged")
    if args.refine_passes > 0:
        grid, W = refine_envelope(bundle, state, grid, W, max_passes=args.refine_passes)
        ok = grid[..., 6] > 0.5
        print(f"After refinement: {ok.sum()}/{ok.size} grid points converged")

    if args.save:
        np.savez(args.save, theta=grid[..., 0], phi=grid[..., 1], ax=grid[..., 2],
                 ay=grid[..., 3], r_dot=grid[..., 4], lam=grid[..., 5], success=ok,
                 state=np.array(state))

    if not args.no_plot or args.save_fig:
        if args.no_plot:
            import matplotlib
            matplotlib.use("Agg")
        grid_plot = grid
        title_extra = ""
        if args.smooth > 0:
            grid_plot = smooth_envelope_for_plot(grid, L, iterations=args.smooth)
            title_extra = f" (cosmetic smoothing x{args.smooth})"
        plot_envelope_surface(
            grid_plot,
            title=f"Acceleration envelope @ vx={args.vx}, vy={args.vy}, r={args.r}{title_extra}",
            fname=args.save_fig, show=not args.no_plot)
