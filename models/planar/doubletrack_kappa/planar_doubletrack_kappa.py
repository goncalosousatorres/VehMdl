"""
Planar double-track model with slip ratios as inputs (no powertrain, no wheel
rotational states), and independent front and rear steering.

Intended for quasi-steady analysis (acceleration envelopes / GGV) of a 4WD
vehicle with independent wheel actuators: each wheel's slip ratio is a free
input, and the wheel torque it implies is recovered as T_i = R_i * Fx_i
(wheel inertia neglected). Actuator limits (motor torque/power, brakes) are
applied as constraints in the optimisation scripts, not in the model.

    x = [s, vx, vy, r]
    u = [delta_f, delta_r, kappa_fl, kappa_fr, kappa_rl, kappa_rr]
    z = [ax_lt, ay_lt]   accelerations used for load transfer (algebraic)
    p = symbolic vehicle parameters (settings["symbolic_parameters"])

The model returns x_dot(x, u, z, p) and g_alg(x, u, z, p) = z - [ax, ay].
Any consumer must enforce g_alg = 0 (as an NLP constraint, or a rootfinder
for forward simulation).
"""
import casadi as ca

from core.parameters import make_veh_sym
from models.planar.doubletrack.aero import compute_aero
from models.planar.doubletrack_kappa.kinematics import (
    WHEELS, wheel_positions, wheel_steer_angles, wheel_frame_velocities,
    slip_angles, wheel_speeds,
)
from models.planar.doubletrack_kappa.vertical_loads import compute_vertical_loads
from models.planar.doubletrack_kappa.tyre_forces import compute_tyre_forces
from models.planar.doubletrack_kappa.dynamics import compute_dynamics

X_NAMES = ["s", "vx", "vy", "r"]
U_NAMES = ["delta_f", "delta_r", "kappa_fl", "kappa_fr", "kappa_rl", "kappa_rr"]
Z_NAMES = ["ax_lt", "ay_lt"]


def build_planar_doubletrack_kappa_model(veh_num, settings):
    veh, p, p_names = make_veh_sym(veh_num, settings.get("symbolic_parameters", []))

    x = ca.vertcat(*[ca.MX.sym(n) for n in X_NAMES])
    u = ca.vertcat(*[ca.MX.sym(n) for n in U_NAMES])
    z = ca.vertcat(*[ca.MX.sym(n) for n in Z_NAMES])

    delta_f, delta_r = u[0], u[1]
    kappa = {n: u[2 + i] for i, n in enumerate(WHEELS)}
    ax_lt, ay_lt = z[0], z[1]

    all_vars = {}

    def out(expr, name):
        all_vars[name] = expr
        return expr

    for i, n in enumerate(X_NAMES):
        out(x[i], n)
    out(ca.atan2(x[2], x[1]), "beta")

    # Kinematics
    positions = wheel_positions(veh)
    steer = wheel_steer_angles(delta_f, delta_r)
    vx_w, vy_w = wheel_frame_velocities(x, positions, steer, out)
    alpha = slip_angles(vx_w, vy_w, out)
    for n in WHEELS:
        out(kappa[n], f"kappa_{n}")
    omega = wheel_speeds(kappa, vx_w, veh, out)

    # Aero
    F_drag, F_down_f, F_down_r = compute_aero(x, veh, settings, out)

    # Vertical loads (driven by the algebraic accelerations z)
    Fz_raw, Fz = compute_vertical_loads(veh, F_down_f, F_down_r, ax_lt, ay_lt, settings, out)

    # Tyre forces
    Fx_w, Fy_w, Fx_b, Fy_b = compute_tyre_forces(kappa, alpha, Fz, steer, veh, settings, out)

    # Wheel torque / power implied by the slip ratio (steady wheel: T = R Fx)
    for n in WHEELS:
        R = veh["tyres"]["front" if n[0] == "f" else "rear"]["roll_rad"]
        T = out(R * Fx_w[n], f"T_{n}")
        out(T * omega[n], f"P_{n}")

    # Dynamics
    x_dot, ax, ay, r_dot = compute_dynamics(x, veh, positions, Fx_b, Fy_b, F_drag, out)

    g_alg = ca.vertcat(ax_lt - ax, ay_lt - ay)

    return {
        "x": x, "u": u, "z": z, "p": p, "p_names": p_names,
        "x_names": X_NAMES, "u_names": U_NAMES, "z_names": Z_NAMES,
        "x_dot": x_dot, "g_alg": g_alg,
        "all_vars": all_vars,
    }
