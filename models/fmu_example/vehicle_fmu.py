"""
Example vehicle "FMU": a co-simulation-style vehicle model with the
interface of a torque-driven FMU, standing in for a real FMU in tests.

    inputs   delta_f, delta_r [rad]              front / rear road-wheel steer
             T_fl, T_fr, T_rl, T_rr [Nm]         wheel torques (+ drive, - brake)
    outputs  s [m], vx, vy [m/s], r [rad/s]      vehicle states (body frame)
             ax, ay [m/s^2]                      CG accelerations (body frame)
             omega_fl .. omega_rr [rad/s]        wheel speeds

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
Load transfer (ax, ay) is solved by Newton at the start of each do_step and
held over it; the step is integrated with RK4 in n_sub substeps. A braking
torque cannot drive a wheel backwards (it stops at omega = 0, i.e. locks).

Its tyres can be made different from the vehicle YAML (mu_scale: mu_x,
Kx_scale: K_x0, Ky_scale_f / Ky_scale_r: front / rear cornering stiffness
K_y0, which changes the understeer), so the model the controller uses and
the "FMU" do not match, as with a real FMU.
"""
import copy

import casadi as ca
import numpy as np

from models.planar.doubletrack_kappa.kinematics import WHEELS
from models.planar.doubletrack_kappa.planar_doubletrack_kappa import build_planar_doubletrack_kappa_model

INPUTS = ["delta_f", "delta_r", "T_fl", "T_fr", "T_rl", "T_rr"]
OUTPUTS = ["s", "vx", "vy", "r", "ax", "ay", "omega_fl", "omega_fr", "omega_rl", "omega_rr"]


class ExampleVehicleFMU:
    def __init__(self, veh, settings, I_w=1.5, n_sub=10, v_min=1.0, mu_scale=1.0, Kx_scale=1.0,
                 Ky_scale_f=1.0, Ky_scale_r=1.0):
        veh = copy.deepcopy(veh)
        for axle in ("front", "rear"):
            veh["tyres"][axle]["mu_x"] *= mu_scale
            veh["tyres"][axle]["K_x0"] *= Kx_scale
        veh["tyres"]["front"]["K_y0"] *= Ky_scale_f
        veh["tyres"]["rear"]["K_y0"] *= Ky_scale_r
        m = build_planar_doubletrack_kappa_model(veh, settings)
        x, u, z, p = m["x"], m["u"], m["z"], m["p"]
        av = m["all_vars"]
        if m["p_names"]:
            from core.parameters import extract_param_vector
            pn = ca.DM(extract_param_vector(veh, m["p_names"]))
        else:
            pn = ca.DM([])
        fM = ca.Function("m", [x, u, z, p], [m["x_dot"], ca.vertcat(*[av[f"Fx_{w}"] for w in WHEELS]),
                                             ca.vertcat(*[av[f"vx_w_{w}"] for w in WHEELS]), m["g_alg"]])
        self.R = np.array([veh["tyres"]["front" if w[0] == "f" else "rear"]["roll_rad"] for w in WHEELS])
        R, I = ca.DM(self.R), ca.DM(np.broadcast_to(np.asarray(I_w, float), (4,)))

        X, D, T, Z = ca.MX.sym("X", 8), ca.MX.sym("D", 2), ca.MX.sym("T", 4), ca.MX.sym("Z", 2)
        xs, w = X[:4], X[4:]
        vxw = fM(xs, ca.vertcat(D, ca.DM.zeros(4)), Z, pn)[2]     # independent of kappa
        kap = (w * R - vxw) / ca.fmax(ca.fabs(vxw), v_min)
        xdot, Fx, _, g = fM(xs, ca.vertcat(D, kap), Z, pn)
        f = ca.Function("f", [X, D, T, Z], [ca.vertcat(xdot, (T - R * Fx) / I)])
        self.rf = ca.rootfinder("rf", "newton", ca.Function("g", [Z, ca.vertcat(X, D)], [g]), {"abstol": 1e-10})

        Hs = ca.MX.sym("h")
        h = Hs / n_sub
        Xn = X
        for _ in range(n_sub):
            k1 = f(Xn, D, T, Z)
            k2 = f(Xn + h / 2 * k1, D, T, Z)
            k3 = f(Xn + h / 2 * k2, D, T, Z)
            k4 = f(Xn + h * k3, D, T, Z)
            Xn = Xn + h / 6 * (k1 + 2 * k2 + 2 * k3 + k4)
        self.F = ca.Function("F", [X, D, T, Z, Hs], [Xn])
        self.setup()

    # ------------------------------------------------------------ FMU-style API
    def setup(self, vx0=20.0, t0=0.0):
        """Initial state: straight running at vx0, wheels free rolling."""
        self.X = np.zeros(8)
        self.X[1] = vx0
        self.X[4:] = vx0 / self.R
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
               "ax": self.z[0], "ay": self.z[1]}
        out.update({f"omega_{w}": self.X[4 + i] for i, w in enumerate(WHEELS)})
        return [float(out[n]) for n in names]

    def do_step(self, t, h):
        D = np.array([self.u["delta_f"], self.u["delta_r"]])
        T = np.array([self.u[f"T_{w}"] for w in WHEELS])
        self._solve_z()
        Xn = np.array(self.F(self.X, D, T, self.z, h)).flatten()
        lock = (T <= 0) & (Xn[4:] < 0)          # a brake stops the wheel, never reverses it
        Xn[4:][lock] = 0.0
        self.X = Xn
        self.t = t + h
        self._solve_z()                          # ax, ay at t + h with the current inputs
        return True

    def _solve_z(self):
        D = [self.u["delta_f"], self.u["delta_r"]]
        self.z = np.array(self.rf(self.z, ca.vertcat(self.X, D))).flatten()
