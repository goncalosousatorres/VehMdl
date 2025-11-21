import casadi as ca

def make_forward_function(model):
    f_fwd = ca.Function("forward_model", [model['x'], model['u'], model['p']], [model['x_dot']])
    return f_fwd

def make_inverse_drive_function(model):
    # known: x, v_dot_meas, F_brake, p
    v = model['x'][1]
    F_brake = model['u'][1]
    v_dot_meas = ca.MX.sym('v_dot_meas')

    # Solve for F_drive symbolically
    F_drag = model['expr']['F_drag']
    m = model['p'][0]
    F_drive = m * v_dot_meas + F_brake + F_drag

    f_inv = ca.Function("inverse_drive", [model['x'], v_dot_meas, model['u'][1], model['p']], [F_drive])
    return f_inv

def make_loss_function(model):
    x = model['x']
    u = model['u']
    p = model['p']
    v_dot_meas = ca.MX.sym('v_dot_meas')

    x_dot = model['x_dot']
    cost = (x_dot[1] - v_dot_meas)**2

    loss = ca.Function("loss", [x, u, p, v_dot_meas], [cost])
    return loss

