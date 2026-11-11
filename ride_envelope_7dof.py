"""
Active-suspension ride envelope in (z_ddot, phi_ddot, theta_ddot) for a
given 7-DOF state, using the linear model in models/ride/sevendof.py.

Question answered: from this body/wheel state (and given ax, ay and road
input), how much heave / roll / pitch acceleration can the four corner
actuators produce along a chosen direction?

Horizon formulation (dt > 0)
    With unsprung masses the actuator force cannot change the tyre load at the
    same instant (tyre load depends on tyre deflection, a state), so "no wheel
    lift" and "stay within stroke" only make sense over a horizon. The model is
    linear, so with u and the road held constant over [0, dt] (zero-order hold)
    the state is exact:
        x(t) = Phi(t) x0 + Gu(t) u + Gw(t) w
    The objective is the AVERAGE body acceleration over the horizon,
        a_avg = (v_body(dt) - v_body(0)) / dt,
    and Fz_i(t_k) >= Fz_min and stroke limits are enforced at n_samples points
    in (0, dt]. Everything is linear in u -> each direction is a small LP.
    dt = 0 gives the instantaneous envelope (no Fz / stroke constraints, they
    cannot depend on u at t = 0).

    For a unit direction d in scaled space s = [z_dd, Lx phi_dd, Ly theta_dd]
    (Lx, Ly = sprung radii of gyration):
        max lam   s.t.  S a(u) = lam d,  u_min <= u <= u_max, Fz/stroke limits

The envelope is a convex polytope (linear map of a convex set), so the LP
optimum is global, and the convex hull of the sampled boundary points is an
exact (inner) approximation that converges with more directions.

Actuator limits per corner: |u_i| <= F_max, and the power limit
|u_i v_i| <= P_max evaluated at the initial deflection rate v_i (exact for
dt = 0, an approximation over the horizon).
"""
import argparse
from pathlib import Path

import numpy as np
from scipy.linalg import expm
from scipy.optimize import linprog
from scipy.spatial import ConvexHull

from models.ride.sevendof import build_7dof, CORNERS


def direction_from_angles(theta, phi):
    """theta: angle in the z_dd - (Lx phi_dd) plane from +z_dd; phi: elevation to +Ly theta_dd."""
    return np.array([np.cos(phi) * np.cos(theta), np.cos(phi) * np.sin(theta), np.sin(phi)])


def steady_state(mdl, ax=0.0, ay=0.0, w_road=None):
    """Passive equilibrium (u = 0) for constant ax, ay and road: A x + E w = 0."""
    w_road = np.zeros(8) if w_road is None else w_road
    rhs = mdl["E_road"] @ w_road + mdl["w_const"](ax, ay)
    return np.linalg.solve(mdl["A"], -rhs)


class RideEnvelope:
    def __init__(self, mdl, limits, dt=0.0, n_samples=10, Fz_min=0.0):
        self.mdl = mdl
        self.lim = limits
        self.dt = dt
        self.n_samples = n_samples
        self.Fz_min = Fz_min
        self.Lx = np.sqrt(mdl["Ixx"] / mdl["m_s"])
        self.Ly = np.sqrt(mdl["Iyy"] / mdl["m_s"])
        self.S = np.diag([1.0, self.Lx, self.Ly])

        if dt > 0:
            # Exact ZOH propagation: x(t) = Phi x0 + Gamma (B u + f),
            # Phi = e^{At}, Gamma = int_0^t e^{As} ds (both from one block expm)
            A, B = mdl["A"], mdl["B"]
            n = A.shape[0]
            self.Phi, self.Gu, self.Gw = [], [], []
            self.ts = np.linspace(dt / n_samples, dt, n_samples)
            Aint = np.zeros((2 * n, 2 * n))
            Aint[:n, :n] = A
            Aint[:n, n:] = np.eye(n)
            for t in self.ts:
                Ed = expm(Aint * t)
                Gamma = Ed[:n, n:]
                self.Phi.append(Ed[:n, :n])
                self.Gu.append(Gamma @ B)
                self.Gw.append(Gamma)

    def _actuator_bounds(self, x0):
        vrel = self.mdl["C_vrel"] @ x0
        lb, ub = [], []
        for i, cn in enumerate(CORNERS):
            L = self.lim["front" if cn[0] == "f" else "rear"]
            F = L["F_max"]
            P = L.get("P_max")
            if P is not None and abs(vrel[i]) > 1e-9:
                F = min(F, P / abs(vrel[i]))
            lb.append(-F); ub.append(F)
        return list(zip(lb, ub))

    def solve(self, x0, direction, ax=0.0, ay=0.0, w_road=None):
        mdl = self.mdl
        w_road = np.zeros(8) if w_road is None else np.asarray(w_road, float)
        f = mdl["E_road"] @ w_road + mdl["w_const"](ax, ay)   # constant forcing on x_dot
        d = np.asarray(direction, float)
        d = d / np.linalg.norm(d)
        body = slice(7, 10)                                   # z_dot, phi_dot, theta_dot

        A_ub, b_ub = [], []
        if self.dt == 0:
            Ba = mdl["B"][body]
            a0 = (mdl["A"] @ x0 + f)[body]
        else:
            Phi, Gu, Gw = self.Phi[-1], self.Gu[-1], self.Gw[-1]
            Ba = Gu[body] / self.dt
            a0 = ((Phi @ x0 + Gw @ f)[body] - x0[body]) / self.dt

            Fz_static = mdl["Fz0"] + mdl["fz_transfer"](ax, ay) + mdl["D_fz"] @ w_road
            s_lim = self.lim.get("stroke")
            for Phi_k, Gu_k, Gw_k in zip(self.Phi, self.Gu, self.Gw):
                x_free = Phi_k @ x0 + Gw_k @ f
                # Fz >= Fz_min  ->  -C_fz Gu u <= C_fz x_free + Fz_static - Fz_min
                A_ub.append(-mdl["C_fz"] @ Gu_k)
                b_ub.append(mdl["C_fz"] @ x_free + Fz_static - self.Fz_min)
                if s_lim is not None:
                    Cd = mdl["C_defl"]
                    A_ub.append(Cd @ Gu_k);  b_ub.append(s_lim["bump"] - Cd @ x_free)
                    A_ub.append(-Cd @ Gu_k); b_ub.append(s_lim["rebound"] + Cd @ x_free)

        # variables y = [u (4), lam];  min -lam
        c = np.r_[np.zeros(4), -1.0]
        A_eq = np.hstack([self.S @ Ba, -d[:, None]])
        b_eq = -self.S @ a0
        A_ub_y = np.hstack([np.vstack(A_ub), np.zeros((4 * len(A_ub), 1))]) if A_ub else None
        b_ub_y = np.concatenate(b_ub) if b_ub else None
        bounds = self._actuator_bounds(x0) + [(None, None)]

        res = linprog(c, A_ub=A_ub_y, b_ub=b_ub_y, A_eq=A_eq, b_eq=b_eq,
                      bounds=bounds, method="highs")
        out = {"success": res.status == 0, "status": res.message}
        if res.status == 0:
            u = res.x[:4]
            a = Ba @ u + a0
            out.update(u=u, lam=res.x[4], z_dd=a[0], phi_dd=a[1], theta_dd=a[2])
        else:
            out.update(u=np.full(4, np.nan), lam=np.nan, z_dd=np.nan, phi_dd=np.nan, theta_dd=np.nan)
        return out

    def sweep(self, x0, ax=0.0, ay=0.0, w_road=None, n_theta=36, n_phi=13):
        phis = np.linspace(-np.pi / 2, np.pi / 2, n_phi)
        thetas = np.linspace(0, 2 * np.pi, n_theta, endpoint=False)
        grid = np.full((n_phi, n_theta, 7), np.nan)
        for i, ph in enumerate(phis):
            pole = np.isclose(abs(ph), np.pi / 2)
            for j, th in enumerate(thetas):
                if pole and j > 0:
                    grid[i, j] = grid[i, 0]; grid[i, j, 0] = th
                    continue
                r = self.solve(x0, direction_from_angles(th, ph), ax, ay, w_road)
                grid[i, j] = (th, ph, r["z_dd"], r["phi_dd"], r["theta_dd"], r["lam"], r["success"])
        return grid


def plot_ride_envelope(grid, Lx, Ly, title="", fname=None, show=True):
    """Convex hull of the converged boundary points (exact for a convex envelope)."""
    import matplotlib.pyplot as plt

    ok = grid[..., 6] > 0.5
    P = np.c_[grid[ok][:, 2], grid[ok][:, 3], grid[ok][:, 4]]
    P = np.unique(np.round(P, 9), axis=0)
    hull = ConvexHull(P * np.array([1.0, Lx, Ly]))   # hull in scaled space

    fig = plt.figure(figsize=(9, 7))
    ax3d = fig.add_subplot(111, projection="3d")
    surf = ax3d.plot_trisurf(P[:, 1], P[:, 2], P[:, 0], triangles=hull.simplices,
                             cmap="viridis", edgecolor="k", linewidth=0.15, alpha=0.85)
    fig.colorbar(surf, ax=ax3d, shrink=0.7, label=r"$\ddot z$ [m/s$^2$]")
    ax3d.set_xlabel(r"$\ddot\varphi$ [rad/s$^2$]")
    ax3d.set_ylabel(r"$\ddot\theta$ [rad/s$^2$]")
    ax3d.set_zlabel(r"$\ddot z$ [m/s$^2$]")
    n_bad = int((~ok).sum())
    ax3d.set_title(title + (f"\n({n_bad} directions infeasible)" if n_bad else ""))
    ax3d.view_init(elev=20, azim=-135)
    plt.tight_layout()
    if fname:
        fig.savefig(fname, dpi=150)
    if show:
        plt.show()
    return fig


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--demo", action="store_true", help="use examples/vehicles/demo_4wd.yaml")
    ap.add_argument("--vehicle", default="data/vehicles/my_vehicle.yaml")
    ap.add_argument("--ax", type=float, default=0.0, help="longitudinal acceleration [m/s^2]")
    ap.add_argument("--ay", type=float, default=0.0, help="lateral acceleration [m/s^2]")
    ap.add_argument("--dt", type=float, default=0.05, help="horizon [s]; 0 = instantaneous")
    ap.add_argument("--state", choices=["steady", "static"], default="steady",
                    help="initial state: passive steady state for (ax, ay), or static equilibrium")
    ap.add_argument("--n-theta", type=int, default=36)
    ap.add_argument("--n-phi", type=int, default=13)
    ap.add_argument("--no-plot", action="store_true")
    ap.add_argument("--save-fig", default=None)
    args = ap.parse_args()

    from core.parameters import load_vehicle_parameters

    repo_root = Path(__file__).resolve().parent
    if args.demo:
        args.vehicle = "examples/vehicles/demo_4wd.yaml"
    p = Path(args.vehicle)
    vpath = str(p if (p.is_file() or p.is_absolute()) else repo_root / p)
    print(f"Vehicle : {vpath}")
    veh = load_vehicle_parameters(vpath)

    mdl = build_7dof(veh)
    x0 = steady_state(mdl, args.ax, args.ay) if args.state == "steady" else np.zeros(14)
    env = RideEnvelope(mdl, veh["ride"]["actuator_limits"], dt=args.dt,
                       Fz_min=veh["ride"].get("Fz_min", 0.0))

    Fz_now = mdl["C_fz"] @ x0 + mdl["Fz0"] + mdl["fz_transfer"](args.ax, args.ay)
    print(f"ax = {args.ax}, ay = {args.ay}, dt = {args.dt} s, state = {args.state}")
    print("Initial Fz: " + ", ".join(f"{c} {f:6.0f}" for c, f in zip(CORNERS, Fz_now)) + " N")
    print(f"phi = {np.rad2deg(x0[1]):+.2f} deg, theta = {np.rad2deg(x0[2]):+.2f} deg")

    for label, dvec in [("+z_dd", (1, 0, 0)), ("-z_dd", (-1, 0, 0)), ("+phi_dd", (0, 1, 0)),
                        ("-phi_dd", (0, -1, 0)), ("+theta_dd", (0, 0, 1)), ("-theta_dd", (0, 0, -1))]:
        r = env.solve(x0, dvec, args.ax, args.ay)
        if r["success"]:
            print(f"{label:>10}: z_dd {r['z_dd']:+7.2f} m/s^2, phi_dd {r['phi_dd']:+7.2f}, "
                  f"theta_dd {r['theta_dd']:+7.2f} rad/s^2 | u = "
                  + ", ".join(f"{v:+6.0f}" for v in r["u"]) + " N")
        else:
            print(f"{label:>10}: {r['status']}")

    grid = env.sweep(x0, args.ax, args.ay, n_theta=args.n_theta, n_phi=args.n_phi)
    ok = grid[..., 6] > 0.5
    print(f"\nSweep: {ok.sum()}/{ok.size} directions feasible")

    if not args.no_plot or args.save_fig:
        if args.no_plot:
            import matplotlib
            matplotlib.use("Agg")
        plot_ride_envelope(grid, env.Lx, env.Ly,
                           title=f"Ride envelope @ ax={args.ax}, ay={args.ay}, dt={args.dt} s",
                           fname=args.save_fig, show=not args.no_plot)
