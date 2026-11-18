"""
Linear MPC for active suspension on the 7-DOF ride model
(models/ride/sevendof.py): four corner force actuators track a ride
reference (e.g. the response of another, passive vehicle).

Built with CasADi Opti, in the same style as control/mpc_doubletrack_kappa.py
(reference, measured state and disturbance as Opti parameters). The model
is linear and the cost quadratic, so the problem is a QP: it is set up with
Opti("conic") and solved by a CasADi QP plugin (qpOASES by default; daqp and
osqp also give the same solution; highs returned a wrong one in tests). The
Opti problem is built once and compiled with opti.to_function, so each MPC
step is a single CasADi function call (about 6 ms with qpOASES on the demo,
N = 30).

Single shooting: the states are expressions of the inputs (rolled out with
the discrete model), so only the forces and slacks are decision variables
and the QP is small and dense. The multiple-shooting form (states as
variables) is the same QP but badly conditioned here (states in mm, forces in
kN, tyre rates 1e5 N/m): qpOASES needed seconds per solve and osqp/daqp/highs
returned wrong solutions. Forces are normalised by F_max and the stroke and
tyre-load rows are scaled to order 1.

Formulation, over N steps of dt (ZOH on u and on the disturbance d):

    decision variables  U_0..U_N-1  actuator forces (4), as U / F_max
                        S_0..S_N-1  slacks >= 0 for the soft limits [stroke, Fz]
    parameters          x0, u_prev, reference R (ny x N), disturbance D (10 x N),
                        force limit F_lim (4)
    states              X_0 = x0, X_k+1 = Ad X_k + Bd U_k + Gd D_k  (expressions)

    min  sum_k sum_j w_j ((y_j(X_k+1, U_k, D_k) - R_j,k) / scale_j)^2      tracking
       + R_u  sum_k |U_k / F_max|^2 + R_du sum_k |(U_k - U_k-1) / F_max|^2  effort
       + w_lin sum(S) + w_quad sum(S^2)                                   soft limits
    s.t. -F_lim <= U_k <= F_lim          F_lim = min(F_max, P_max / |v_rel|) at the
                                          CURRENT deflection rate (held over the horizon)
         |U_k - U_k-1| <= F_rate dt       actuator rate limit (U_-1 = u_prev)
         -rebound - 0.01 S_st,k <= defl(X_k+1) <= bump + 0.01 S_st,k      stroke (soft)
         Fz(X_k+1, D_k) >= Fz_min - 500 S_fz,k                            no wheel lift (soft)

Tracked outputs y_k+1 use the state at node k+1 with the input and
disturbance of interval k (same convention as control/mpc_doubletrack_kappa.py);
this only matters for signals that depend on u or d (accelerations, Fz).

Simplifications (state them when using the results)
  - Ideal force actuators: no actuator dynamics beyond the rate limit.
  - The power limit is a box on |u| evaluated at the current deflection rate.
  - The disturbance over the horizon is whatever the caller supplies (held,
    wheelbase preview, or full preview); the plant sees the true one.
"""
import time

import casadi as ca
import numpy as np

from models.ride.discrete import N_D, discretize, disturbance_maps, output_map
from models.ride.sevendof import CORNERS

DEFAULT_RIDE_MPC_CFG = {
    "N": 30,                      # horizon steps
    "dt": 0.01,                   # [s] step
    "track": {"z": 1.0, "phi": 1.0, "theta": 1.0},   # signal -> weight
    "scale": {},                  # signal -> error scale (default by signal type, see _default_scale)
    "R_u": 0.01,                  # weight on (u / F_max)^2
    "R_du": 0.1,                  # weight on (du / F_max)^2
    "F_rate": 2.0e5,              # [N/s] actuator force rate limit
    "w_lin": 1.0e3,               # soft-constraint penalties (slacks are normalised)
    "w_quad": 1.0e5,
    "qp_solver": "qpoases",
    "qp_opts": {},                # extra options for the QP plugin / Opti (e.g. {"expand": False})
}


def _default_scale(name):
    """Error scale used to normalise a tracked signal (1 unit of cost = 1 scale of error)."""
    if name.startswith(("Fz_", "dFz_")):
        return 500.0                       # [N]
    if name.startswith("defl_"):
        return 0.01                        # [m]
    if name.startswith("vrel_"):
        return 0.1                         # [m/s]
    if name.endswith("_dd"):
        return 1.0                         # [m/s^2], [rad/s^2]
    if name.endswith("_dot"):
        return 0.1                         # [m/s], [rad/s]
    return 0.01                            # positions [m], angles [rad] (0.57 deg)


def _qp_opts(solver, extra):
    """Quiet, non-throwing defaults per QP plugin (failures are reported, not raised).
    expand: evaluate the QP matrices with SX instead of the MX graph (~3x faster)."""
    opts = {"error_on_fail": False, "expand": True}
    if solver == "qpoases":
        opts.update(printLevel="none")
    elif solver == "osqp":
        opts["osqp"] = {"verbose": False, "eps_abs": 1e-8, "eps_rel": 1e-8,
                        "max_iter": 20000, "polish": True}
        opts["warm_start_primal"] = True
    elif solver == "highs":
        opts["highs"] = {"output_flag": False}
    opts.update(extra or {})
    return opts


class RideMPC:
    def __init__(self, mdl, limits, Fz_min=0.0, cfg=None):
        c = dict(DEFAULT_RIDE_MPC_CFG)
        c.update(cfg or {})
        self.cfg = c
        self.mdl = mdl
        self.N, self.dt = N, dt = int(c["N"]), float(c["dt"])

        self.track_names = list(c["track"].keys())
        w = np.array([float(c["track"][n]) for n in self.track_names])
        sc = np.array([float(c["scale"].get(n, _default_scale(n))) for n in self.track_names])
        self.ny = ny = len(self.track_names)

        # actuator limits per corner
        side = ["front" if cn[0] == "f" else "rear" for cn in CORNERS]
        self.F_max = np.array([limits[s]["F_max"] for s in side], float)
        self.P_max = np.array([limits[s].get("P_max", np.inf) for s in side], float)
        stroke = limits.get("stroke")
        self.has_stroke = stroke is not None
        if self.has_stroke:
            self.bump, self.rebound = float(stroke["bump"]), float(stroke["rebound"])
        self.Fz_min = float(Fz_min)

        # ---------------- model as CasADi functions ----------------
        nx, nu = mdl["A"].shape[0], 4
        Ad, Bd, Gd = discretize(mdl, dt)
        Cy, Dy, Ey, cy = output_map(mdl, self.track_names)
        _, Td = disturbance_maps(mdl)
        x, u, d = ca.SX.sym("x", nx), ca.SX.sym("u", nu), ca.SX.sym("d", N_D)
        DM = ca.DM
        self.F_step = ca.Function("F_step", [x, u, d], [DM(Ad) @ x + DM(Bd) @ u + DM(Gd) @ d],
                                  ["x", "u", "d"], ["x_next"])
        self.f_y = ca.Function("y", [x, u, d], [DM(Cy) @ x + DM(Dy) @ u + DM(Ey) @ d + DM(cy)],
                               ["x", "u", "d"], ["y"])
        self.f_defl = ca.Function("defl", [x], [DM(mdl["C_defl"]) @ x], ["x"], ["defl"])
        self.f_fz = ca.Function("Fz", [x, d], [DM(mdl["C_fz"]) @ x + DM(Td) @ d + DM(mdl["Fz0"])],
                                ["x", "d"], ["Fz"])

        # ---------------- OCP ----------------
        # Single shooting: only the (normalised) forces and the slacks are
        # decision variables; the states are expressions of them, so Opti
        # builds a small dense QP (4N + 2N variables). The sparse
        # multiple-shooting version (states as variables) is the same QP, but
        # with states in mm, forces in kN and tyre rates of 1e5 N/m it is badly
        # conditioned: qpOASES needed seconds per solve and osqp/daqp/highs
        # returned wrong solutions.
        opti = ca.Opti("conic")
        Un = opti.variable(nu, N)                   # u / F_max  (dimensionless)
        S = opti.variable(2, N)                     # [stroke slack; Fz slack], normalised
        P_x0 = opti.parameter(nx)
        P_uprev = opti.parameter(nu)
        P_ref = opti.parameter(ny, N)
        P_D = opti.parameter(N_D, N)
        P_Flim = opti.parameter(nu)

        Fm = DM(self.F_max)
        U = Un * ca.repmat(Fm, 1, N)                # forces [N]
        Wy = w / sc ** 2
        rate_n = c["F_rate"] * dt / self.F_max      # rate limit in normalised units

        J = 0
        Xk = P_x0
        Xs = [Xk]
        opti.subject_to(ca.vec(S) >= 0)
        for k in range(N):
            Uk, Dk = U[:, k], P_D[:, k]
            Xn = self.F_step(Xk, Uk, Dk)

            dUn = Un[:, k] - (P_uprev / Fm if k == 0 else Un[:, k - 1])
            opti.subject_to(opti.bounded(-P_Flim / Fm, Un[:, k], P_Flim / Fm))
            opti.subject_to(opti.bounded(-rate_n, dUn, rate_n))

            if self.has_stroke:     # rows scaled to ~1 (0.01 m)
                defl = self.f_defl(Xn) / 0.01
                opti.subject_to(defl <= self.bump / 0.01 + S[0, k])
                opti.subject_to(defl >= -self.rebound / 0.01 - S[0, k])
            opti.subject_to(self.f_fz(Xn, Dk) / 500.0 >= self.Fz_min / 500.0 - S[1, k])

            e = self.f_y(Xn, Uk, Dk) - P_ref[:, k]
            J += ca.sumsqr(np.sqrt(Wy) * e)
            J += c["R_u"] * ca.sumsqr(Un[:, k]) + c["R_du"] * ca.sumsqr(dUn)
            Xk = Xn
            Xs.append(Xk)
        J += c["w_lin"] * ca.sum1(ca.vec(S)) + c["w_quad"] * ca.sumsqr(S)
        opti.minimize(J)

        self.solver_name = c["qp_solver"]
        opti.solver(self.solver_name, _qp_opts(self.solver_name, c["qp_opts"]))
        self.opti = opti

        # Compiled solver: parameters + initial guess in, solution out
        self.fun = opti.to_function(
            "ride_mpc",
            [P_x0, P_uprev, P_ref, P_D, P_Flim, Un, S],
            [ca.horzcat(*Xs), U, S, J],
            ["x0", "u_prev", "ref", "D", "F_lim", "Un_guess", "S_guess"],
            ["X", "U", "S", "J"],
        )
        self._guess = None

    # ------------------------------------------------------------------ helpers
    def outputs(self, x, u, d):
        """Tracked signals at state x with input u and disturbance d."""
        return np.array(self.f_y(x, u, d)).flatten()

    def tyre_loads(self, x, d):
        """Absolute tyre loads Fz (4,) at state x with disturbance d."""
        return np.array(self.f_fz(x, d)).flatten()

    def force_limit(self, x0):
        vrel = np.abs(self.mdl["C_vrel"] @ np.asarray(x0, float))
        with np.errstate(divide="ignore"):
            return np.minimum(self.F_max, np.where(vrel > 1e-9, self.P_max / vrel, np.inf))

    def _check(self, x0, u_prev, D, F_lim, X, U, S, tol=1e-4):
        """Feasibility of the returned solution (the QP plugins do not all report status the same way)."""
        err = [np.abs(X[:, 0] - x0).max()]
        for k in range(self.N):
            err.append(np.abs(X[:, k + 1] - np.array(self.F_step(X[:, k], U[:, k], D[:, k])).flatten()).max())
        dU = np.diff(np.column_stack([u_prev, U]), axis=1)
        viol = max(0.0, (np.abs(U) - F_lim[:, None]).max() / self.F_max.max(),
                   (np.abs(dU) - self.cfg["F_rate"] * self.dt).max() / self.F_max.max(), -S.min())
        return max(err) < tol * max(1.0, np.abs(X).max()) and viol < tol and np.isfinite(U).all()

    # ------------------------------------------------------------------ solve
    def solve(self, x0, u_prev, R, D):
        """
        x0     (14,)    measured state
        u_prev (4,)     input applied in the previous step
        R      (ny, N)  reference for the tracked signals at nodes 1..N
        D      (10, N)  disturbance over the horizon intervals 0..N-1
        """
        x0 = np.asarray(x0, float)
        u_prev = np.asarray(u_prev, float)
        F_lim = self.force_limit(x0)
        if self._guess is None:
            un = np.clip(u_prev, -F_lim, F_lim) / self.F_max
            guess = (np.tile(un[:, None], (1, self.N)), np.zeros((2, self.N)))
        else:
            guess = self._guess

        t0 = time.perf_counter()
        Xv, Uv, Sv, J = self.fun(x0, u_prev, R, D, F_lim, *guess)
        t_wall = time.perf_counter() - t0
        Xv, Uv, Sv = (np.array(v) for v in (Xv, Uv, Sv))
        ok = self._check(x0, u_prev, D, F_lim, Xv, Uv, Sv)
        if ok:     # warm start: shift by one step
            Un = Uv / self.F_max[:, None]
            self._guess = (np.hstack([Un[:, 1:], Un[:, -1:]]), np.hstack([Sv[:, 1:], Sv[:, -1:]]))
        else:
            self._guess = None
        Y = np.column_stack([self.outputs(Xv[:, k + 1], Uv[:, k], D[:, k]) for k in range(self.N)])
        return {
            "u0": np.clip(Uv[:, 0], -F_lim, F_lim) if ok else u_prev.copy(),
            "U": Uv.T, "X": Xv, "Y_pred": Y, "J": float(J),
            "slack_stroke": Sv[0], "slack_Fz": Sv[1],
            "success": ok,
            "status": "ok" if ok else "infeasible or inaccurate solution (holding the previous input)",
            "t_wall": t_wall,
        }

    def reset(self):
        self._guess = None
