import casadi as ca

def make_forward_function(model):
    return ca.Function("lat_forward", [model['x'], model['u'], model['p']], [model['x_dot']])

def make_alpha_function(model):
    return ca.Function("compute_slip_angles", [model['x'], model['u'], model['p']],
                       [model['expr']['alpha_f'], model['expr']['alpha_r']])
