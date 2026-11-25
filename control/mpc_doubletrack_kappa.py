"""
Nonlinear MPC on the slip-ratio double-track model
(models/planar/doubletrack_kappa): front and rear steering, four independent
wheel slip ratios (in-wheel motors), no powertrain, quasi-steady wheels.

Tracks an arbitrary set of model signals (anything in the model's all_vars:
vx, vy, r, beta, ax, ay, r_dot, ...) against a reference supplied from
outside (e.g. another vehicle model).

Formulation (multiple shooting, CasADi Opti + IPOPT):

    decision variables   X_0..X_N   states [s, vx, vy, r]
                         U_0..U_N-1 inputs [delta_f, delta_r, kappa_fl..rr]
                         Z_0..Z_N-1 load-transfer accelerations [ax_lt, ay_lt]

    min  sum_k  sum_j w_j (y_j(X_k+1, ...) - y_ref_j,k+1)^2           tracking
              + sum_k  (dU_k)' R_du (dU_k) + U_k' R_u U_k             effort
    s.t. X_0 = x_measured
         X_k+1 = RK4(f + [0, d]; X_k, U_k, Z_k)   (Z held over the interval)
         g_alg(X_k, U_k, Z_k) = [d_vx, d_vy]   (load transfer consistent with ax, ay)
         |U_k - U_k-1| <= rate * dt        (actuator rate limits; U_-1 = applied input)
         input bounds, |alpha_i| <= alpha_max, Fz_raw_i >= Fz_min
         optional per-wheel torque/power limits, optional friction ellipse

Simplifications (state them when using the results)
  - Wheel slip ratios are inputs: wheel inertia and motor torque dynamics are
    neglected; only rate limits on kappa/delta represent actuator speed.
  - Load-transfer accelerations are held constant within one MPC interval.
  - Tracked outputs are evaluated at the start of each interval (k+1 node),
    with that interval's input and Z.

Offset-free tracking: d = [d_vx, d_vy, d_r] is an additive acceleration on
(vx_dot, vy_dot, r_dot), a parameter held over the horizon. d_vx, d_vy are
force/m accelerations, so they also enter the load-transfer accelerations
(Z = [ax, ay] + [d_vx, d_vy]); otherwise the prediction is not stationary at
the plant's operating point and an offset remains. It is zero by
default (nominal MPC); pass an estimate of the plant/model mismatch
(control/disturbance_observer.py) to solve(..., d=d_hat) to remove the
steady-state offset a model mismatch otherwise leaves.
"""
import casadi as ca
import numpy as np

from models.planar.doubletrack_kappa.kinematics import WHEELS

DEFAULT_MPC_CFG = {
    "N": 20,                    # horizon steps
    "dt": 0.05,                 # [s] step
    "track": {"vx": 1.0, "vy": 10.0, "r": 50.0},   # signal -> weight
    "R_du": {"delta_f": 50.0, "delta_r": 50.0, "kappa": 20.0},   # input-rate weights
    "R_u": {"delta_f": 0.1, "delta_r": 0.5, "kappa": 1.0},       # input-magnitude weights
    "delta_f_max_deg": 25.0,
    "delta_r_max_deg": 5.0,     # 0 disables rear steering
    "delta_f_rate_deg_s": 60.0,
    "delta_r_rate_deg_s": 30.0,
    "kappa_max": 0.15,
    "kappa_rate": 1.0,          # [1/s]
    "alpha_max_deg": 12.0,
    "Fz_min": 0.0,
    "wheel_limits": None,       # same structure as the envelope script
    "friction_ellipse_constraint": False,
    "rk4_substeps": 2,
    "ipopt": {
        "expand": True,
        "ipopt.print_level": 0, "ipopt.sb": "yes", "print_time": False,
        "ipopt.max_iter": 200, "ipopt.tol": 1e-6, "ipopt.warm_start_init_point": "yes",
    },
}


class DoubleTrackKappaMPC:
    def __init__(self, model, veh, settings, cfg=None):
        self.cfg = cfg = _merge(DEFAULT_MPC_CFG, cfg or {})
        self.model = model
        self.N, self.dt = cfg["N"], cfg["dt"]
        self.track_names = list(cfg["track"].keys())
        nx, nu, nz = 4, 6, 2

        av = model["all_vars"]
        missing = [n for n in self.track_names if n not in av]
        if missing:
            raise KeyError(f"Tracked signals not in model outputs: {missing}")

        p_num = ca.DM([]) if not model["p_names"] else ca.DM(_param_vals(veh, model["p_names"]))
        self.p_num = p_num
        x, u, z = model["x"], model["u"], model["z"]

        def F(name, exprs):
            # Always return a LIST of outputs (f(...) on a single-output
            # Function returns the matrix itself, so [0] would pick an element).
            f = ca.Function(name, [x, u, z, model["p"]], exprs)
            return lambda X, U, Z: f.call([X, U, Z, p_num])

        self.f_xdot = F("xdot", [model["x_dot"]])
        self.f_galg = F("galg", [model["g_alg"]])
        self.f_y = F("y", [ca.vertcat(*[av[n] for n in self.track_names])])
        self.f_alpha = F("alpha", [ca.vertcat(*[av[f"alpha_{w}"] for w in WHEELS])])
        self.f_fzraw = F("fzraw", [ca.vertcat(*[av[f"Fz_raw_{w}"] for w in WHEELS])])
        self.f_TP = F("TP", [ca.vertcat(*[av[f"T_{w}"] for w in WHEELS]),
                             ca.vertcat(*[av[f"P_{w}"] for w in WHEELS])])
        self.f_ell = F("ell", [ca.vertcat(*[av[f"Fx_{w}"] for w in WHEELS]),
                               ca.vertcat(*[av[f"Fy_{w}"] for w in WHEELS]),
                               ca.vertcat(*[av[f"Fz_{w}"] for w in WHEELS])])

        # One RK4 step (Z held), exposed as a function for the plant too.
        # F_step_d adds the disturbance d INSIDE the ODE: added after the step
        # instead, the state relaxes towards the model's own equilibrium within
        # the step and the prediction is not stationary at the plant's.
        h = self.dt / cfg["rk4_substeps"]
        Xs, Us, Zs, Ds = ca.MX.sym("X", nx), ca.MX.sym("U", nu), ca.MX.sym("Z", nz), ca.MX.sym("d", 3)
        fd = lambda X_: self.f_xdot(X_, Us, Zs)[0] + ca.vertcat(0, Ds)
        Xn = Xs
        for _ in range(cfg["rk4_substeps"]):
            k1 = fd(Xn)
            k2 = fd(Xn + h / 2 * k1)
            k3 = fd(Xn + h / 2 * k2)
            k4 = fd(Xn + h * k3)
            Xn = Xn + h / 6 * (k1 + 2 * k2 + 2 * k3 + k4)
        self.F_step_d = ca.Function("F_step_d", [Xs, Us, Zs, Ds], [Xn])
        self.F_step = lambda X_, U_, Z_: self.F_step_d(X_, U_, Z_, ca.DM.zeros(3))

        # ---------------- OCP ----------------
        opti = ca.Opti()
        N = self.N
        X = opti.variable(nx, N + 1)
        U = opti.variable(nu, N)
        Z = opti.variable(nz, N)
        P_x0 = opti.parameter(nx)
        P_uprev = opti.parameter(nu)
        P_ref = opti.parameter(len(self.track_names), N)
        P_d = opti.parameter(3)              # disturbance accelerations on vx, vy, r
        self.vars = (X, U, Z)
        self.pars = (P_x0, P_uprev, P_ref)
        self.P_d = P_d

        d2r = np.pi / 180
        df, dr = cfg["delta_f_max_deg"] * d2r, cfg["delta_r_max_deg"] * d2r
        km = cfg["kappa_max"]
        u_lb = np.array([-df, -dr] + [-km] * 4)
        u_ub = np.array([df, dr] + [km] * 4)
        rate = np.array([cfg["delta_f_rate_deg_s"] * d2r, cfg["delta_r_rate_deg_s"] * d2r]
                        + [cfg["kappa_rate"]] * 4) * self.dt
        Rdu = np.array([cfg["R_du"]["delta_f"], cfg["R_du"]["delta_r"]] + [cfg["R_du"]["kappa"]] * 4)
        Ru = np.array([cfg["R_u"]["delta_f"], cfg["R_u"]["delta_r"]] + [cfg["R_u"]["kappa"]] * 4)
        # input-rate weights are applied to dU / (rate limit), i.e. normalised
        Wtrack = np.array([cfg["track"][n] for n in self.track_names])

        a_max = cfg["alpha_max_deg"] * d2r
        limits = cfg["wheel_limits"] or {}

        J = 0
        opti.subject_to(X[:, 0] == P_x0)
        for k in range(N):
            Xk, Uk, Zk = X[:, k], U[:, k], Z[:, k]
            opti.subject_to(X[:, k + 1] == self.F_step_d(Xk, Uk, Zk, P_d))
            opti.subject_to(self.f_galg(Xk, Uk, Zk)[0] == P_d[:2])

            u_before = P_uprev if k == 0 else U[:, k - 1]
            dU = Uk - u_before
            opti.subject_to(opti.bounded(-rate, dU, rate))
            opti.subject_to(opti.bounded(u_lb, Uk, u_ub))

            opti.subject_to(opti.bounded(-a_max, self.f_alpha(Xk, Uk, Zk)[0], a_max))
            opti.subject_to(self.f_fzraw(Xk, Uk, Zk)[0] >= cfg["Fz_min"])

            T, P = self.f_TP(Xk, Uk, Zk)
            for i, w in enumerate(WHEELS):
                lim = limits.get("front" if w[0] == "f" else "rear", {})
                if lim.get("T_drive_max") is not None:
                    opti.subject_to(T[i] <= float(lim["T_drive_max"]))
                if lim.get("T_brake_max") is not None:
                    opti.subject_to(T[i] >= -float(lim["T_brake_max"]))
                if lim.get("P_drive_max") is not None:
                    opti.subject_to(P[i] <= float(lim["P_drive_max"]))

            if cfg["friction_ellipse_constraint"]:
                Fx, Fy, Fz = self.f_ell(Xk, Uk, Zk)
                for i, w in enumerate(WHEELS):
                    tp = veh["tyres"]["front" if w[0] == "f" else "rear"]
                    opti.subject_to((Fx[i] / (tp["mu_x"] * Fz[i])) ** 2
                                    + (Fy[i] / (tp["mu_y"] * Fz[i])) ** 2 <= 1)

            # tracking at the next node (states of X_k+1 with the same U, Z)
            y = self.f_y(X[:, k + 1], Uk, Zk)[0]
            e = y - P_ref[:, k]
            J += ca.sumsqr(np.sqrt(Wtrack) * e)
            J += ca.sumsqr(np.sqrt(Rdu) * (dU / rate))
            J += ca.sumsqr(np.sqrt(Ru) * Uk)

        opti.minimize(J)
        opti.solver("ipopt", cfg["ipopt"])
        self.opti = opti
        self._last = None

    def solve(self, x0, u_prev, ref, d=None):
        """
        x0:     measured state [s, vx, vy, r]
        u_prev: input applied in the previous step (6)
        ref:    (n_tracked, N) reference for nodes 1..N
        d:      disturbance accelerations [d_vx, d_vy, d_r] (default 0)
        Returns u0 and the predicted trajectories.
        """
        X, U, Z = self.vars
        P_x0, P_uprev, P_ref = self.pars
        opti = self.opti
        opti.set_value(P_x0, x0)
        opti.set_value(P_uprev, u_prev)
        opti.set_value(P_ref, ref)
        opti.set_value(self.P_d, np.zeros(3) if d is None else np.asarray(d, float))

        if self._last is None:            # roll out the previous input
            Xg = [np.asarray(x0, float)]
            for _ in range(self.N):
                Xg.append(np.array(self.F_step(Xg[-1], u_prev, np.zeros(2))).flatten())
            opti.set_initial(X, np.array(Xg).T)
            opti.set_initial(U, np.tile(np.asarray(u_prev)[:, None], (1, self.N)))
            opti.set_initial(Z, 0)
        else:                              # shift previous solution
            Xl, Ul, Zl = self._last
            opti.set_initial(X, np.hstack([Xl[:, 1:], Xl[:, -1:]]))
            opti.set_initial(U, np.hstack([Ul[:, 1:], Ul[:, -1:]]))
            opti.set_initial(Z, np.hstack([Zl[:, 1:], Zl[:, -1:]]))

        import time
        t_start = time.perf_counter()
        try:
            sol = opti.solve()
            ok = True
            get = sol.value
        except RuntimeError:
            ok = False
            get = opti.debug.value
        t_solve = time.perf_counter() - t_start
        Xv, Uv, Zv = (np.atleast_2d(get(v)) for v in (X, U, Z))
        stats = opti.stats()
        if ok:
            self._last = (Xv, Uv, Zv)
        return {
            "u0": Uv[:, 0], "X": Xv, "U": Uv, "Z": Zv,
            "success": ok, "status": stats.get("return_status", ""),
            "iter": stats.get("iter_count", -1),
            "t_wall": t_solve,
        }

    def reset(self):
        self._last = None


def _merge(base, over):
    """Recursive dict merge; "track" and "wheel_limits" are replaced, not merged."""
    out = dict(base)
    for k, v in over.items():
        if k in ("track", "wheel_limits") or not (isinstance(v, dict) and isinstance(base.get(k), dict)):
            out[k] = v
        else:
            out[k] = _merge(base[k], v)
    return out


def _param_vals(veh, names):
    from core.parameters import extract_param_vector
    return extract_param_vector(veh, names)
