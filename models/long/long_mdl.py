import casadi as ca

def build_vehicle_model():
    # Parameters
    m = ca.MX.sym('m')
    Cd = ca.MX.sym('Cd')
    A = ca.MX.sym('A')
    rho = ca.MX.sym('rho')
    p = ca.vertcat(m, Cd, A, rho)

    # States
    s = ca.MX.sym('s')
    v = ca.MX.sym('v')
    x = ca.vertcat(s, v)

    # Inputs
    F_drive = ca.MX.sym('F_drive')
    F_brake = ca.MX.sym('F_brake')
    u = ca.vertcat(F_drive, F_brake)

    # Algebraic expressions
    F_drag = 0.5 * rho * Cd * A * v**2
    s_dot = v
    v_dot = (F_drive - F_brake - F_drag) / m
    x_dot = ca.vertcat(s_dot, v_dot)

    # Dictionary of all symbolic variables and expressions
    model = {
        'x': x,
        'u': u,
        'p': p,
        'x_dot': x_dot,
        'expr': {
            's_dot': s_dot,
            'v_dot': v_dot,
            'F_drag': F_drag,
        }
    }

    return model
