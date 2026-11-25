"""
Slip-ratio feedback loop test (control/slip_controller.py) on a torque-driven
plant, standing in for an FMU whose inputs are wheel torques.

Plant ("FMU stand-in"): the slip-ratio double track
(models/planar/doubletrack_kappa) with four wheel-speed states added:
    I_w omega_dot_i = T_i - R_i Fx_i(kappa_i, alpha_i, Fz_i)
    kappa_i = (omega_i R_i - v_i) / max(|v_i|, v_min)
Its tyres can be made different from the controller's model (--mu-scale,
--Kx-scale) to show what model mismatch does to the feedforward torque.

Controller side (what the MPC would give, here prescribed):
    kappa_ref(t)  a drive phase then a braking phase, same on all wheels
    T_ff          = R Fx from the NOMINAL model at kappa_ref (the MPC's
                    feedforward, evaluated at the plant's current state)
Three runs: feedforward only on a matching plant, feedforward only on the
mismatched plant, feedforward + slip PI on the mismatched plant.

    python slip_control_demo.py --demo
    python slip_control_demo.py --demo --mu-scale 0.8 --kappa-brake -0.15
"""
import argparse
import copy
from pathlib import Path

import casadi as ca
import numpy as np

from control.slip_controller import SlipController, WHEELS, wheel_limits_from_vehicle
from models.planar.doubletrack_kappa.planar_doubletrack_kappa import build_planar_doubletrack_kappa_model


def _radii(veh):
    return np.array([veh["tyres"]["front" if w[0] == "f" else "rear"]["roll_rad"] for w in WHEELS])


class TorquePlant:
    """Double track + wheel-speed states, torque inputs. State [s, vx, vy, r, omega x4]."""

    def __init__(self, veh, settings, I_w, dt, n_sub=10, v_min=1.0):
        m = build_planar_doubletrack_kappa_model(veh, settings)
        x, u, z, p = m["x"], m["u"], m["z"], m["p"]
        av = m["all_vars"]
        pn = ca.DM([]) if not m["p_names"] else ca.DM(_params(veh, m["p_names"]))
        fM = ca.Function("m", [x, u, z, p], [m["x_dot"], ca.vertcat(*[av[f"Fx_{w}"] for w in WHEELS]),
                                             ca.vertcat(*[av[f"vx_w_{w}"] for w in WHEELS]), m["g_alg"]])
        self.R = _radii(veh)
        R, I = ca.DM(self.R), ca.DM(np.broadcast_to(I_w, (4,)))
        X, D, T, Z = ca.MX.sym("X", 8), ca.MX.sym("D", 2), ca.MX.sym("T", 4), ca.MX.sym("Z", 2)
        xs, w = X[:4], X[4:]
        vxw = fM(xs, ca.vertcat(D, ca.DM.zeros(4)), Z, pn)[2]          # does not depend on kappa
        kap = (w * R - vxw) / ca.fmax(ca.fabs(vxw), v_min)
        xdot, Fx, _, g = fM(xs, ca.vertcat(D, kap), Z, pn)
        wdot = (T - R * Fx) / I
        self.f = ca.Function("f", [X, D, T, Z], [ca.vertcat(xdot, wdot)])
        self.f_meas = ca.Function("meas", [X, D, Z], [kap, vxw, Fx])
        self.rf = ca.rootfinder("rf", "newton", ca.Function("g", [Z, ca.vertcat(X, D)], [g]), {"abstol": 1e-10})
        h = dt / n_sub
        Xn = X
        for _ in range(n_sub):                                          # RK4, z held over dt
            k1 = self.f(Xn, D, T, Z)
            k2 = self.f(Xn + h / 2 * k1, D, T, Z)
            k3 = self.f(Xn + h / 2 * k2, D, T, Z)
            k4 = self.f(Xn + h * k3, D, T, Z)
            Xn = Xn + h / 6 * (k1 + 2 * k2 + 2 * k3 + k4)
        self.F = ca.Function("F", [X, D, T, Z], [Xn])
        self.z = np.zeros(2)

    def solve_z(self, X, D):
        self.z = np.array(self.rf(self.z, ca.vertcat(X, D))).flatten()
        return self.z

    def measure(self, X, D, z):
        k, v, Fx = (np.array(a).flatten() for a in self.f_meas(X, D, z))
        return k, v, Fx

    def step(self, X, D, T, z):
        return np.array(self.F(X, D, T, z)).flatten()


def _params(veh, names):
    from core.parameters import extract_param_vector
    return extract_param_vector(veh, names)


def _smooth_step(t, t0, t1):
    s = np.clip((t - t0) / (t1 - t0), 0.0, 1.0)
    return s * s * (3 - 2 * s)


def kappa_profile(k_drive, k_brake, ramp=0.05):
    def k(t):
        return (k_drive * (_smooth_step(t, 0.2, 0.2 + ramp) - _smooth_step(t, 1.2, 1.2 + ramp))
                + k_brake * (_smooth_step(t, 1.5, 1.5 + ramp) - _smooth_step(t, 2.5, 2.5 + ramp)))
    return k


def run(plant, f_Tff, ctrl, kref, vx0, T_end, dt, feedback=True):
    X = np.zeros(8)
    X[1] = vx0
    X[4:] = vx0 / plant.R
    D = np.zeros(2)
    if ctrl is not None:
        ctrl.reset()
    log = {k: [] for k in ("t", "kappa", "kappa_ref", "T", "T_ff", "vx")}
    for i in range(int(round(T_end / dt))):
        t = i * dt
        z = plant.solve_z(X, D)
        kap, v, _ = plant.measure(X, D, z)
        kr = np.full(4, kref(t))
        T_ff = np.array(f_Tff(X[:4], np.concatenate([D, kr]), z)).flatten()
        if feedback:
            T, _ = ctrl.update(kr, T_ff, X[4:], v)
        else:
            lo, hi = ctrl.limits(X[4:])
            T = np.clip(T_ff, lo, hi)
        log["t"].append(t); log["kappa"].append(kap); log["kappa_ref"].append(kr)
        log["T"].append(T); log["T_ff"].append(T_ff); log["vx"].append(X[1])
        X = plant.step(X, D, T, z)
        if X[1] < 2.0:
            break
    return {k: np.array(v) for k, v in log.items()}


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--demo", action="store_true")
    ap.add_argument("--vehicle", default="data/vehicles/my_vehicle.yaml")
    ap.add_argument("--settings", default="data/settings/model_settings.yaml")
    ap.add_argument("--I-w", type=float, default=1.5, help="wheel + motor inertia [kg m^2]")
    ap.add_argument("--mu-scale", type=float, default=0.9, help="plant mu_x / model mu_x")
    ap.add_argument("--Kx-scale", type=float, default=0.8, help="plant K_x0 / model K_x0")
    ap.add_argument("--kappa-drive", type=float, default=0.04)
    ap.add_argument("--kappa-brake", type=float, default=-0.12)
    ap.add_argument("--kp", type=float, default=400.0, help="normalised P gain [1/s]")
    ap.add_argument("--ki", type=float, default=1.0e5, help="normalised I gain [1/s^2]")
    ap.add_argument("--dt", type=float, default=0.001, help="controller / FMU step [s]")
    ap.add_argument("--vx0", type=float, default=20.0)
    ap.add_argument("--T", type=float, default=3.0)
    ap.add_argument("--no-plot", action="store_true")
    ap.add_argument("--save-fig", default=None)
    args = ap.parse_args()

    from core.parameters import load_vehicle_parameters
    from core.load_settings import load_model_settings

    root = Path(__file__).resolve().parent
    if args.demo:
        args.vehicle = "examples/vehicles/demo_4wd.yaml"
        args.settings = "examples/settings/demo_4wd_settings.yaml"
    veh = load_vehicle_parameters(str(root / args.vehicle))
    settings = load_model_settings(str(root / args.settings))

    veh_mis = copy.deepcopy(veh)
    for ax in ("front", "rear"):
        veh_mis["tyres"][ax]["mu_x"] *= args.mu_scale
        veh_mis["tyres"][ax]["K_x0"] *= args.Kx_scale

    # nominal model -> feedforward torque T_ff = R Fx(kappa_ref)
    m = build_planar_doubletrack_kappa_model(veh, settings)
    av = m["all_vars"]
    pn = ca.DM([]) if not m["p_names"] else ca.DM(_params(veh, m["p_names"]))
    fT = ca.Function("Tff", [m["x"], m["u"], m["z"], m["p"]], [ca.vertcat(*[av[f"T_{w}"] for w in WHEELS])])
    f_Tff = lambda x, u, z: fT(x, u, z, pn)

    Td, Tb, Pd = wheel_limits_from_vehicle(veh)
    ctrl = SlipController(_radii(veh), args.I_w, args.dt, kp_n=args.kp, ki_n=args.ki,
                          T_drive_max=Td, T_brake_max=Tb, P_drive_max=Pd)
    kref = kappa_profile(args.kappa_drive, args.kappa_brake)

    plant_nom = TorquePlant(veh, settings, args.I_w, args.dt)
    plant_mis = TorquePlant(veh_mis, settings, args.I_w, args.dt)
    runs = {
        "FF only, matching tyres": run(plant_nom, f_Tff, ctrl, kref, args.vx0, args.T, args.dt, feedback=False),
        f"FF only, tyres mu x{args.mu_scale}, Kx x{args.Kx_scale}":
            run(plant_mis, f_Tff, ctrl, kref, args.vx0, args.T, args.dt, feedback=False),
        "FF + slip PI, same mismatch": run(plant_mis, f_Tff, ctrl, kref, args.vx0, args.T, args.dt, feedback=True),
    }

    print(f"Vehicle {args.vehicle}; wheel inertia {args.I_w} kg m^2; step {1e3 * args.dt:.0f} ms; "
          f"kappa_ref drive {args.kappa_drive}, brake {args.kappa_brake}; kp_n {args.kp}, ki_n {args.ki:g}")
    print(f"{'run':>42} | {'slip err RMS':>12} | {'max |err|':>9} | {'kappa range':>17} | ended at")
    for name, lg in runs.items():
        e = lg["kappa"] - lg["kappa_ref"]
        print(f"{name:>42} | {np.sqrt(np.mean(e**2)):12.4f} | {np.abs(e).max():9.4f} | "
              f"{lg['kappa'].min():7.3f} .. {lg['kappa'].max():6.3f} | t = {lg['t'][-1]:.2f} s, vx {lg['vx'][-1]:.1f} m/s")

    if not args.no_plot or args.save_fig:
        import matplotlib
        if args.no_plot:
            matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        fig, axs = plt.subplots(3, 2, figsize=(11, 8), sharex=True)
        for col, (wi, wn) in enumerate(((0, "front left"), (2, "rear left"))):
            for name, lg in runs.items():
                axs[0, col].plot(lg["t"], lg["kappa"][:, wi], label=name)
                axs[1, col].plot(lg["t"], lg["T"][:, wi], label=name)
            lg = runs["FF + slip PI, same mismatch"]
            axs[0, col].plot(lg["t"], lg["kappa_ref"][:, wi], "k--", lw=1, label="kappa_ref")
            axs[0, col].set_ylim(-0.4, 0.2)
            axs[1, col].plot(lg["t"], lg["T_ff"][:, wi], "k--", lw=1, label="T_ff (nominal model)")
            axs[2, col].plot(lg["t"], lg["T"][:, wi] - lg["T_ff"][:, wi], color="tab:green")
            axs[0, col].set_title(wn)
            axs[0, col].set_ylabel("kappa"); axs[1, col].set_ylabel("T [Nm]")
            axs[2, col].set_ylabel("T - T_ff, PI run [Nm]"); axs[2, col].set_xlabel("t [s]")
        axs[0, 0].legend(fontsize=7); axs[1, 0].legend(fontsize=7)
        plt.tight_layout()
        if args.save_fig:
            fig.savefig(args.save_fig, dpi=130)
        if not args.no_plot:
            plt.show()
