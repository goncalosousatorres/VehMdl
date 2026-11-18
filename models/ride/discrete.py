"""
Discrete-time and input/output helpers for the linear 7-DOF ride model
(models/ride/sevendof.py), shared by the ride MPC and the ride reference.

Disturbance vector (10), one sample per time step:
    d = [z_r_fl, z_r_fr, z_r_rl, z_r_rr,            road height under each tyre [m]
         z_r_dot_fl, ..., z_r_dot_rr,               road vertical velocity [m/s]
         ax, ay]                                    CG accelerations [m/s^2]

Continuous model with this disturbance:
    x_dot = A x + B u + Ed d
    Fz    = C_fz x + Td d + Fz0

Discrete model (zero-order hold on u and d over dt, exact for the linear model):
    x+ = Ad x + Bd u + Gd d

Output signals (any list of names), affine in (x, u, d):
    y = Cy x + Dy u + Ey d + cy
    z, phi, theta, zu_<c>              positions (deviation from static)   [m, rad]
    <q>_dot                            velocities, e.g. z_dot, phi_dot
    z_dd, phi_dd, theta_dd, zu_<c>_dd  accelerations (depend on u and d)
    defl_<c>                           suspension deflection, + compression [m]
    vrel_<c>                           deflection rate                      [m/s]
    Fz_<c>                             absolute tyre load                   [N]
    dFz_<c>                            tyre load minus static load          [N]
with <c> in fl, fr, rl, rr.

The ZOH discretisation is computed with a CasADi integrator (CVODES) on the
matrix ODE  T' = T M,  T(0) = [I 0],  whose solution at dt is the top block
row of expm(M dt) = [Ad, Bd, Gd]. (CasADi's expm needs the slicot plugin,
which is not in every CasADi build; scipy is not needed either.)
"""
import casadi as ca
import numpy as np

from models.ride.sevendof import CORNERS

N_D = 10
Q_NAMES = ["z", "phi", "theta", "zu_fl", "zu_fr", "zu_rl", "zu_rr"]


def zoh_blocks(M, n, dt, tol=1e-12):
    """Top n rows of expm(M dt), by integrating T' = T M with CVODES."""
    M = np.asarray(M, float)
    m = M.shape[0]
    T = ca.SX.sym("T", n, m)
    dae = {"x": ca.vec(T), "ode": ca.vec(T @ ca.DM(M))}
    F = ca.integrator("zoh", "cvodes", dae, 0.0, float(dt), {"abstol": tol, "reltol": tol})
    T0 = np.hstack([np.eye(n), np.zeros((n, m - n))])
    return np.array(F(x0=ca.vec(ca.DM(T0)))["xf"]).reshape((n, m), order="F")


def disturbance_maps(mdl):
    """Ed (14 x 10): d -> x_dot forcing;  Td (4 x 10): d -> tyre load transfer."""
    Wc = np.column_stack([mdl["w_const"](1.0, 0.0), mdl["w_const"](0.0, 1.0)])
    Tc = np.column_stack([mdl["fz_transfer"](1.0, 0.0), mdl["fz_transfer"](0.0, 1.0)])
    Ed = np.hstack([mdl["E_road"], Wc])
    Td = np.hstack([mdl["D_fz"], Tc])
    return Ed, Td


def discretize(mdl, dt):
    """Exact ZOH discretisation of x_dot = A x + B u + Ed d -> (Ad, Bd, Gd)."""
    A, B = mdl["A"], mdl["B"]
    Ed, _ = disturbance_maps(mdl)
    n, nu, nd = A.shape[0], B.shape[1], Ed.shape[1]
    M = np.zeros((n + nu + nd, n + nu + nd))
    M[:n, :n] = A
    M[:n, n:n + nu] = B
    M[:n, n + nu:] = Ed
    T = zoh_blocks(M, n, dt)
    return T[:, :n], T[:, n:n + nu], T[:, n + nu:]


def output_map(mdl, names):
    """Rows (Cy, Dy, Ey, cy) of y = Cy x + Dy u + Ey d + cy for the named signals."""
    A, B = mdl["A"], mdl["B"]
    Ed, Td = disturbance_maps(mdl)
    n, nu = A.shape[0], B.shape[1]
    rows = []
    for nm in names:
        Cr, Dr, Er, cr = np.zeros(n), np.zeros(nu), np.zeros(N_D), 0.0
        if nm in Q_NAMES:
            Cr[Q_NAMES.index(nm)] = 1.0
        elif nm.endswith("_dot") and nm[:-4] in Q_NAMES:
            Cr[7 + Q_NAMES.index(nm[:-4])] = 1.0
        elif nm.endswith("_dd") and nm[:-3] in Q_NAMES:
            i = 7 + Q_NAMES.index(nm[:-3])
            Cr, Dr, Er = A[i].copy(), B[i].copy(), Ed[i].copy()
        elif nm.startswith(("defl_", "vrel_", "Fz_", "dFz_")):
            kind, cn = nm.split("_", 1)
            if cn not in CORNERS:
                raise KeyError(f"Unknown corner in signal '{nm}'")
            i = CORNERS.index(cn)
            if kind == "defl":
                Cr = mdl["C_defl"][i].copy()
            elif kind == "vrel":
                Cr = mdl["C_vrel"][i].copy()
            else:
                Cr, Er = mdl["C_fz"][i].copy(), Td[i].copy()
                cr = mdl["Fz0"][i] if kind == "Fz" else 0.0
        else:
            raise KeyError(f"Unknown ride signal '{nm}'")
        rows.append((Cr, Dr, Er, cr))
    Cy = np.array([r[0] for r in rows]).reshape(len(names), n)
    Dy = np.array([r[1] for r in rows]).reshape(len(names), nu)
    Ey = np.array([r[2] for r in rows]).reshape(len(names), N_D)
    cy = np.array([r[3] for r in rows], float)
    return Cy, Dy, Ey, cy


class RidePlant:
    """
    The controlled vehicle: 7-DOF model with four corner actuators, integrated
    exactly (ZOH) over n_sub substeps per control step, with the TRUE
    disturbance sampled at each substep midpoint. The MPC only sees the
    disturbance once per step, so this is the one source of model mismatch.
    """

    def __init__(self, mdl, dt, n_sub=10):
        self.mdl, self.dt, self.n_sub = mdl, dt, n_sub
        self.Ad, self.Bd, self.Gd = discretize(mdl, dt / n_sub)

    def step(self, x, u, t, dist):
        """dist: callable t -> d (10,). Returns x(t + dt)."""
        h = self.dt / self.n_sub
        for j in range(self.n_sub):
            x = self.Ad @ x + self.Bd @ u + self.Gd @ dist(t + (j + 0.5) * h)
        return x
