import casadi as ca

from models.planar.doubletrack_kappa.kinematics import WHEELS


def compute_dynamics(x, veh, positions, Fx_b, Fy_b, F_drag, out):
    """
    Planar rigid-body dynamics in the body frame.

    Returns the CG accelerations / yaw acceleration produced by the tyre and
    aero forces:
        ax    = Fx / m        (CG acceleration, body x)
        ay    = Fy / m        (CG acceleration, body y)
        r_dot = Mz / Iz
    and the state derivative
        [s_dot, vx_dot, vy_dot, r_dot] with vx_dot = ax + r vy, vy_dot = ay - r vx.

    Drag uses the same sign convention as models/planar/doubletrack
    (Fx_total = sum(Fx) - F_drag, with F_drag = -0.5 rho CxA v^2).
    """
    vx, vy, r = x[1], x[2], x[3]
    m = veh["mass"]["m"]
    Iz = veh["mass"]["Iz"]

    Fx_tot = out(sum(Fx_b[n] for n in WHEELS) - F_drag, "Fx_total")
    Fy_tot = out(sum(Fy_b[n] for n in WHEELS), "Fy_total")

    # Mz = sum(x_i * Fy_i - y_i * Fx_i) about the CG
    Mz = out(sum(positions[n][0] * Fy_b[n] - positions[n][1] * Fx_b[n] for n in WHEELS), "Mz")

    ax = out(Fx_tot / m, "ax")
    ay = out(Fy_tot / m, "ay")
    r_dot = out(Mz / Iz, "r_dot")

    s_dot = out(vx, "s_dot")
    vx_dot = out(ax + r * vy, "vx_dot")
    vy_dot = out(ay - r * vx, "vy_dot")

    x_dot = ca.vertcat(s_dot, vx_dot, vy_dot, r_dot)
    return x_dot, ax, ay, r_dot
