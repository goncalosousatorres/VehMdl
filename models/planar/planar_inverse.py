# ============================================================
#   PLANAR VEHICLE MODEL — INVERSE DYNAMICS ONLY
#
#   Given:
#       - states  (v, vy, r)
#       - measured accelerations (v_dot, vy_dot, r_dot)
#       - steering angle delta
#       - vehicle parameters (m, Iz, lf, lr, CdA)
#
#   Computes:
#       - Slip angles (kinematic)
#       - Fx_total (longitudinal force)
#       - Fyf_inv, Fyr_inv (lateral forces)
#
#   NO TYRE MODEL. NO MAGIC FORMULA.
#   Uses pure Newton–Euler (algebraic inversion).
# ============================================================

import casadi as ca


# ============================================================
#   BUILD INVERSE MODEL (symbolic)
# ============================================================
def build_planar_inverse_model():
    # ------------------------------------------------------------
    # Inputs (measured state & derivatives)
    # ------------------------------------------------------------
    # State
    s   = ca.MX.sym('s')     # not used, but kept for consistency
    v   = ca.MX.sym('v')     # forward speed
    vy  = ca.MX.sym('vy')    # lateral speed
    r   = ca.MX.sym('r')     # yaw rate
    x = ca.vertcat(s, v, vy, r)

    # Measured accelerations
    s_dot  = ca.MX.sym('s_dot')   # unused, kept for completeness
    v_dot  = ca.MX.sym('v_dot')   # longitudinal acceleration
    vy_dot = ca.MX.sym('vy_dot')  # lateral acceleration
    r_dot  = ca.MX.sym('r_dot')   # yaw acceleration
    xdot = ca.vertcat(s_dot, v_dot, vy_dot, r_dot)

    # ------------------------------------------------------------
    # Inputs (driver)
    # ------------------------------------------------------------
    delta = ca.MX.sym('delta')   # steering
    u = ca.vertcat(delta)

    # ------------------------------------------------------------
    # Vehicle parameters
    # ------------------------------------------------------------
    m   = ca.MX.sym('m')
    Iz  = ca.MX.sym('Iz')
    lf  = ca.MX.sym('lf')
    lr  = ca.MX.sym('lr')
    CdA = ca.MX.sym('CdA')   # needed for Fx_total
    rho = ca.MX.sym('rho')
    p = ca.vertcat(m, Iz, lf, lr, CdA, rho)

    # ------------------------------------------------------------
    # Slip angles (pure kinematics)
    # ------------------------------------------------------------
    v_safe = ca.sqrt(v*v + 1e-6)
    alpha_f = delta - ca.atan((vy + lf*r) / v_safe)
    alpha_r = ca.atan((vy - lr*r) / v_safe)

    # ------------------------------------------------------------
    # Longitudinal inverse dynamics: Fx_total
    #   Fx_total = m*v_dot + F_drag
    # ------------------------------------------------------------
    F_drag = 0.5 * rho * CdA * v*v
    Fx_total = m * v_dot + F_drag

    # ------------------------------------------------------------
    # Lateral inverse dynamics:
    #   Solve:
    #     Fyf*cos(delta) + Fyr = m(vy_dot + r*v)
    #     lf*Fyf - lr*Fyr = Iz*r_dot
    # ------------------------------------------------------------
    Ay_term = m * (vy_dot + r * v)

    den = lf + lr * ca.cos(delta)

    Fyf_inv = (Ay_term * lr + Iz*r_dot) / den
    Fyr_inv = (Ay_term * lf - Iz*r_dot * ca.cos(delta)) / den

    # ------------------------------------------------------------
    # Pack outputs
    # ------------------------------------------------------------
    outputs = {
        'alpha_f': alpha_f,
        'alpha_r': alpha_r,
        'Fx_total': Fx_total,
        'Fyf_inv': Fyf_inv,
        'Fyr_inv': Fyr_inv
    }

    return {
        'x': x,
        'xdot': xdot,
        'u': u,
        'p': p,
        'outputs': outputs
    }


# ============================================================
#   CASADI FUNCTION BUILDER
# ============================================================
def make_inverse_function(inv_model):
    x = inv_model['x']
    xdot = inv_model['xdot']
    u = inv_model['u']
    p = inv_model['p']
    e = inv_model['outputs']

    # This function maps:
    #   (state, measured accelerations, steering, params)
    # → (Fx_total, Fyf_inv, Fyr_inv, alpha_f, alpha_r)
    return ca.Function(
        'planar_inverse',
        [x, xdot, u, p],
        [e['Fx_total'], e['Fyf_inv'], e['Fyr_inv'], e['alpha_f'], e['alpha_r']]
    )
