import casadi as ca

def build_lateral_model():
    # === Parameters ===
    m   = ca.MX.sym('m')          # mass [kg]
    Iz  = ca.MX.sym('Iz')         # yaw inertia [kg·m²]
    lf  = ca.MX.sym('lf')         # distance from CG to front axle [m]
    lr  = ca.MX.sym('lr')         # distance from CG to rear axle [m]
    ClA  = ca.MX.sym('Cl')         # downforce coefficient
    Cf  = ca.MX.sym('Cf')         # front cornering stiffness [N/rad]
    Cr  = ca.MX.sym('Cr')         # rear cornering stiffness [N/rad]
    Vx  = ca.MX.sym('Vx')         # longitudinal velocity [m/s] (assumed constant)
    p   = ca.vertcat(m, Iz, lf, lr, ClA, Cf, Cr, Vx)

    # === States ===
    vy = ca.MX.sym('vy')          # lateral velocity [m/s]
    r  = ca.MX.sym('r')           # yaw rate [rad/s]
    x  = ca.vertcat(vy, r)

    # === Inputs ===
    delta = ca.MX.sym('delta')    # steering angle [rad]
    u     = ca.vertcat(delta)

    # === Slip angles ===
    alpha_f = delta - (vy + lf*r) / Vx
    alpha_r = - (vy - lr*r) / Vx

    # === Lateral tyre forces ===
    Fyf = Cf * alpha_f
    Fyr = Cr * alpha_r

    # === Dynamics ===
    vy_dot = (Fyf + Fyr) / m - r * Vx
    r_dot  = (lf * Fyf - lr * Fyr) / Iz

    x_dot = ca.vertcat(vy_dot, r_dot)

    return {
        'x': x,
        'u': u,
        'p': p,
        'x_dot': x_dot,
        'expr': {
            'Fyf': Fyf,
            'Fyr': Fyr,
            'alpha_f': alpha_f,
            'alpha_r': alpha_r
        }
    }
