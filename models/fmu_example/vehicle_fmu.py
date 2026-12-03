"""
Example vehicle "FMU": a co-simulation-style vehicle model with the
interface of a torque-driven FMU, standing in for a real FMU in tests.

    inputs   delta_f, delta_r [rad]              front / rear steer COMMANDS
             T_fl, T_fr, T_rl, T_rr [Nm]         wheel torques (+ drive, - brake)
    outputs  s [m], vx, vy [m/s], r [rad/s]      vehicle states (body frame)
             ax, ay [m/s^2]                      CG accelerations (body frame)
             omega_fl .. omega_rr [rad/s]        wheel speeds
    extra    delta_f_eff, delta_r_eff [rad]      road-wheel steer actually reached

    fmu = ExampleVehicleFMU(veh, settings)
    fmu.setup(vx0=20.0)
    fmu.set_real(["delta_f", "T_fl"], [0.01, 200.0])
    fmu.do_step(t, h)
    vx, r = fmu.get_real(["vx", "r"])

Same calls as FMPy's FMU2Slave (setReal / getReal / doStep, by name here
instead of value reference), so a real FMU can replace it through a thin
adapter (see FmpyFMU in mpc_fmu_cosim.py).

Model: the slip-ratio double track (models/planar/doubletrack_kappa) with
four wheel-speed states added, so torque is the input:
    I_w omega_dot_i = T_i - R_i Fx_i(kappa_i, alpha_i, Fz_i)
    kappa_i = (omega_i R_i - v_i) / max(|v_i|, v_min)
plus two steering states (road-wheel steer, see "structure" below).
Load transfer (ax, ay) is solved by Newton at the start of each do_step and
held over it; the step is integrated with RK4 in n_sub substeps. A braking
torque cannot drive a wheel backwards (it stops at omega = 0, i.e. locks).

Making it differ from the controller's model, as a real FMU would:
  tyre scales    mu_scale (mu_x), Kx_scale (K_x0), Ky_scale_f / Ky_scale_r
                 (front / rear cornering stiffness K_y0: changes understeer)
  structure      dict, a DIFFERENT CAR (see DIFFERENT_CAR):
    mass_scale, Iz_scale     mass and yaw inertia
    xCG_shift [m]            CG moved rearwards (+) from the front axle
    roll_share_f             front share of the roll stiffness (load transfer)
    C_y, E_y, mu_y_scale     lateral tyre curve shape and friction
    steer_lag_f / _r [s]     first-order steering actuator lag
    steer_compl_f / _r       steering compliance [deg per kN of axle lateral
                             force]: the road wheels give way under load
  The steering parts are dynamics the controller's model does not have:
    tau d(delta_eff)/dt = delta_cmd - c (Fy_left + Fy_right) - delta_eff
"""
import copy

import casadi as ca
import numpy as np

from models.planar.doubletrack_kappa.kinematics import WHEELS
from models.planar.doubletrack_kappa.planar_doubletrack_kappa import build_planar_doubletrack_kappa_model

INPUTS = ["delta_f", "delta_r", "T_fl", "T_fr", "T_rl", "T_rr"]
OUTPUTS = ["s", "vx", "vy", "r", "ax", "ay", "omega_fl", "omega_fr", "omega_rl", "omega_rr"]

# A plausible "other car": heavier, CG further back, peakier tyres, slower
# steering with compliance. Each item alone is a few % to 20 % off.
DIFFERENT_CAR = {
    "mass_scale": 1.10, "Iz_scale": 1.20, "xCG_shift": 0.10, "roll_share_f": 0.60,
    "C_y": 1.5, "E_y": -0.5, "mu_y_scale": 0.95,
    "steer_lag_f": 0.05, "steer_lag_r": 0.08,
    "steer_compl_f": 0.10, "steer_compl_r": 0.05,
}
_NO_STRUCTURE = {
    "mass_scale": 1.0, "Iz_scale": 1.0, "xCG_shift": 0.0, "roll_share_f": None,
    "C_y": None, "E_y": None, "mu_y_scale": 1.0,
    "steer_lag_f": 0.0, "steer_lag_r": 0.0, "steer_compl_f": 0.0, "steer_compl_r": 0.0,
}


def apply_structure(veh, st):
    """Vehicle-parameter part of the structural differences (returns a copy)."""
    veh = copy.deepcopy(veh)
    veh["mass"]["m"] *= st["mass_scale"]
    veh["mass"]["Iz"] *= st["Iz_scale"]
    veh["geometry"]["xCG"] += st["xCG_shift"]
    if st["roll_share_f"] is not None:
        tot = veh["suspension"]["k_roll_f"] + veh["suspension"]["k_roll_r"]
        veh["suspension"]["k_roll_f"] = st["roll_share_f"] * tot
        veh["suspension"]["k_roll_r"] = (1 - st["roll_share_f"]) * tot
    for axle in ("front", "rear"):
        tp = veh["tyres"][axle]
        tp["mu_y"] *= st["mu_y_scale"]
        if st["C_y"] is not None:
            tp["C_y"] = st["C_y"]
        if st["E_y"] is not None:
            tp["E_y"] = st["E_y"]
    return veh


class ExampleVehicleFMU:
    def __init__(self, veh, settings, I_w=1.5, n_sub=10, v_min=1.0, mu_scale=1.0, Kx_scale=1.0,
                 Ky_scale_f=1.0, Ky_scale_r=1.0, structure=None):
        st = dict(_NO_STRUCTURE, **(structure or {}))
        unknown = set(structure or {}) - set(_NO_STRUCTURE)
        if unknown:
            raise KeyError(f"unknown structure entries {sorted(unknown)}; known: {sorted(_NO_STRUCTURE)}")
        self.structure = st
        veh = apply_structure(veh, st)
        for axle in ("front", "rear"):
            veh["tyres"][axle]["mu_x"] *= mu_scale
            veh["tyres"][axle]["K_x0"] *= Kx_scale
        veh["tyres"]["front"]["K_y0"] *= Ky_scale_f
        veh["tyres"]["rear"]["K_y0"] *= Ky_scale_r
        self.veh = veh

        m = build_planar_doubletrack_kappa_model(veh, settings)
        x, u, z, p = m["x"], m["u"], m["z"], m["p"]
        av = m["all_vars"]
        if m["p_names"]:
            from core.parameters import extract_param_vector
            pn = ca.DM(extract_param_vector(veh, m["p_names"]))
        else:
            pn = ca.DM([])
        fM = ca.Function("m", [x, u, z, p], [m["x_dot"], ca.vertcat(*[av[f"Fx_{w}"] for w in WHEELS]),
                                             ca.vertcat(*[av[f"vx_w_{w}"] for w in WHEELS]), m["g_alg"],
                                             ca.vertcat(*[av[f"Fy_{w}"] for w in WHEELS])])
        self.R = np.array([veh["tyres"]["front" if w[0] == "f" else "rear"]["roll_rad"] for w in WHEELS])
        R, I = ca.DM(self.R), ca.DM(np.broadcast_to(np.asarray(I_w, float), (4,)))

        # State X = [s, vx, vy, r, omega x4, delta_f_eff, delta_r_eff]
        X, Dc, T, Z = ca.MX.sym("X", 10), ca.MX.sym("D", 2), ca.MX.sym("T", 4), ca.MX.sym("Z", 2)
        xs, w, De = X[:4], X[4:8], X[8:10]
        vxw = fM(xs, ca.vertcat(De, ca.DM.zeros(4)), Z, pn)[2]     # independent of kappa
        kap = (w * R - vxw) / ca.fmax(ca.fabs(vxw), v_min)
        xdot, Fx, _, g, Fy = fM(xs, ca.vertcat(De, kap), Z, pn)

        d2r = np.pi / 180
        lag = [st["steer_lag_f"], st["steer_lag_r"]]
        compl = [st["steer_compl_f"] * d2r / 1e3, st["steer_compl_r"] * d2r / 1e3]   # rad/N
        Fy_axle = ca.vertcat(Fy[0] + Fy[1], Fy[2] + Fy[3])
        De_target = Dc - ca.DM(compl) * Fy_axle
        self._steer_dyn = any(t > 0 for t in lag)
        if any(t > 0 for t in lag):
            tau = ca.DM([max(t, 1e-3) for t in lag])
            dDe = (De_target - De) / tau
        else:
            dDe = ca.DM.zeros(2)
        f = ca.Function("f", [X, Dc, T, Z], [ca.vertcat(xdot, (T - R * Fx) / I, dDe)])
        self.rf = ca.rootfinder("rf", "newton", ca.Function("g", [Z, X], [g]), {"abstol": 1e-10})
        # Without lag, the road-wheel steer is algebraic: solve
        # De = Dc - c Fy(De) by fixed-point iteration at each step.
        self.f_target = ca.Function("tgt", [X, Dc, Z], [De_target])

        Hs = ca.MX.sym("h")
        h = Hs / n_sub
        Xn = X
        for _ in range(n_sub):
            k1 = f(Xn, Dc, T, Z)
            k2 = f(Xn + h / 2 * k1, Dc, T, Z)
            k3 = f(Xn + h / 2 * k2, Dc, T, Z)
            k4 = f(Xn + h * k3, Dc, T, Z)
            Xn = Xn + h / 6 * (k1 + 2 * k2 + 2 * k3 + k4)
        self.F = ca.Function("F", [X, Dc, T, Z, Hs], [Xn])
        self.setup()

    # ------------------------------------------------------------ FMU-style API
    def setup(self, vx0=20.0, t0=0.0):
        """Initial state: straight running at vx0, wheels free rolling."""
        self.X = np.zeros(10)
        self.X[1] = vx0
        self.X[4:8] = vx0 / self.R
        self.u = dict.fromkeys(INPUTS, 0.0)
        self.z = np.zeros(2)
        self.t = t0
        self._solve_z()

    def set_real(self, names, values):
        for n, v in zip(names, values):
            if n not in self.u:
                raise KeyError(f"'{n}' is not an input ({INPUTS})")
            self.u[n] = float(v)

    def get_real(self, names):
        out = {"s": self.X[0], "vx": self.X[1], "vy": self.X[2], "r": self.X[3],
               "ax": self.z[0], "ay": self.z[1], "delta_f_eff": self.X[8], "delta_r_eff": self.X[9]}
        out.update({f"omega_{w}": self.X[4 + i] for i, w in enumerate(WHEELS)})
        return [float(out[n]) for n in names]

    def do_step(self, t, h):
        Dc = np.array([self.u["delta_f"], self.u["delta_r"]])
        T = np.array([self.u[f"T_{w}"] for w in WHEELS])
        if not self._steer_dyn:                 # compliance only (or nothing): algebraic steer
            for _ in range(3):
                self.X[8:10] = np.array(self.f_target(self.X, Dc, self.z)).flatten()
                self._solve_z()
        self._solve_z()
        Xn = np.array(self.F(self.X, Dc, T, self.z, h)).flatten()
        lock = (T <= 0) & (Xn[4:8] < 0)         # a brake stops the wheel, never reverses it
        Xn[4:8][lock] = 0.0
        self.X = Xn
        self.t = t + h
        self._solve_z()                          # ax, ay at t + h
        return True

    def _solve_z(self):
        self.z = np.array(self.rf(self.z, self.X)).flatten()
