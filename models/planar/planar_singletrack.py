# ============================================================
#   PLANAR VEHICLE MODEL — FORWARD DYNAMICS ONLY
#   This file contains:
#     - States, inputs, parameters
#     - Slip angles
#     - Magic Formula tyre forces
#     - Longitudinal, lateral, yaw dynamics
#     - CasADi functions for forward simulation
# ============================================================

import casadi as ca


# ============================================================
#   BUILD FORWARD MODEL (symbolic)
# ============================================================
def build_planar_forward_model(settings):
    # Unpack settings
    b_aerodrag       = settings.get("aero_drag", True)
    b_aerodown  = settings.get("aero_downforce", True)
    b_tire_model     = settings.get("lat_tire_model", "pacejka")
    b_load_transfer  = settings.get("load_transfer", False)    
    # ------------------------------------------------------------
    # States (all in body frame)
    # ------------------------------------------------------------
    s   = ca.MX.sym('s')     # longitudinal position
    v   = ca.MX.sym('v')     # forward velocity
    vy  = ca.MX.sym('vy')    # lateral velocity
    r   = ca.MX.sym('r')     # yaw rate
    x = ca.vertcat(s, v, vy, r)

    # ------------------------------------------------------------
    # Inputs
    # ------------------------------------------------------------
    F_drive = ca.MX.sym('F_drive')   # engine force at wheels
    F_brake = ca.MX.sym('F_brake')   # braking force at wheels
    delta   = ca.MX.sym('delta')     # front wheel steer angle
    u = ca.vertcat(F_drive, F_brake, delta)

    # ------------------------------------------------------------
    # Parameters
    # ------------------------------------------------------------
    m   = ca.MX.sym('m')     # mass
    Iz  = ca.MX.sym('Iz')    # yaw inertia
    lf  = ca.MX.sym('lf')    # CoM → front axle
    lr  = ca.MX.sym('lr')    # CoM → rear axle
    CdA = ca.MX.sym('CdA')   # drag coefficient * frontal area
    ClA = ca.MX.sym('ClA')   # downforce coefficient * area
    rho = ca.MX.sym('rho')   # air density

    # Tyre Magic Formula parameters
    B = ca.MX.sym('B')
    C = ca.MX.sym('C')
    D = ca.MX.sym('D')
    E = ca.MX.sym('E')

    p = ca.vertcat(m, Iz, lf, lr, CdA, ClA, rho, B, C, D, E)

    g = 9.81

    # ------------------------------------------------------------
    # Aerodynamics
    # ------------------------------------------------------------
    v_safe = ca.sqrt(v*v + 1e-6)

    if b_aerodrag:
        F_drag = 0.5 * rho * CdA * v*v
    else:
        F_drag = 0.0

    if b_aerodown:
        F_down = 0.5 * rho * ClA * v*v
    else:
        F_down = 0.0

    # ------------------------------------------------------------
    # Longitudinal forces
    # ------------------------------------------------------------
    Fx = F_drive - F_brake
    F_long = Fx - F_drag     # include aero drag

    # Forward longitudinal dynamics
    v_dot = F_long / m
    s_dot = v

    # ------------------------------------------------------------
    # Slip Angles (front & rear)
    # ------------------------------------------------------------
    alpha_f = -delta + ca.atan((vy + lf*r) / v_safe)
    alpha_r = ca.atan((vy - lr*r) / v_safe)

    #alpha_f = ca.arctan2(vy + lf * r, v_safe) - delta
    #alpha_r = ca.arctan2(vy - lr * r, v_safe)

    # ------------------------------------------------------------
    # Tyre normal loads (simple static + aero)
    # ------------------------------------------------------------
    Fz_f = (m * g * lr) / (lf + lr) + 0.5 * F_down
    Fz_r = (m * g * lf) / (lf + lr) + 0.5 * F_down

    Df = D * Fz_f
    Dr = D * Fz_r

    # ------------------------------------------------------------
    # Lateral tyre forces (Magic Formula)
    # ------------------------------------------------------------
    def MF(alpha, B, C, D, E):
        return D * ca.sin(C * ca.atan(B*alpha - E*(B*alpha - ca.atan(B*alpha))))
    
    if b_tire_model == "linear":
        Fyf = -B * C * Df * alpha_f
        Fyr = -B * C * Dr * alpha_r
    elif b_tire_model == "pacejka":
        Fyf = MF(-alpha_f, B, C, Df, E)
        Fyr = MF(-alpha_r, B, C, Dr, E)

    # ------------------------------------------------------------
    # Lateral + yaw dynamics
    # ------------------------------------------------------------
    vy_dot = (Fyf * ca.cos(delta) + Fyr) / m - r * v
    r_dot  = (lf * Fyf - lr * Fyr) / Iz

    # ------------------------------------------------------------
    # Pack state derivative
    # ------------------------------------------------------------
    x_dot = ca.vertcat(s_dot, v_dot, vy_dot, r_dot)

    # ------------------------------------------------------------
    # Extra expressions (optional logging)
    # ------------------------------------------------------------
    expr = {
        'alpha_f': alpha_f,
        'alpha_r': alpha_r,
        'Fyf': Fyf,
        'Fyr': Fyr,
        'Fx': Fx,
        'F_long': F_long,
        'ay': vy_dot + r * v,
        'F_drag': F_drag,
        'F_down': F_down,
    }

    return {
        'x': x,
        'u': u,
        'p': p,
        'x_dot': x_dot,
        'expr': expr
    }


def make_output_functions(model):
    x = model['x']
    u = model['u']
    p = model['p']
    e = model['expr']

    f_slip = ca.Function('slip_angles', [x, u, p], [e['alpha_f'], e['alpha_r']])
    f_forces = ca.Function('forces_MF', [x, u, p], [e['Fyf'], e['Fyr']])
    f_misc = ca.Function('misc_outputs', [x, u, p], [e['ay'], e['F_drag'], e['F_down']])

    return f_slip, f_forces, f_misc
