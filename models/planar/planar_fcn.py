import casadi as ca

def make_forward_function(model):
    x = model['x']
    u = model['u']
    p = model['p']
    x_dot = model['x_dot']
    f = ca.Function('f_combined_fwd', [x, u, p], [x_dot])
    return f

def make_output_functions(model):
    x = model['x']
    u = model['u']
    p = model['p']
    expr = model['expr']

    f_slip = ca.Function('slip_angles', [x, u, p],
                         [expr['alpha_f'], expr['alpha_r']])
    f_forces = ca.Function('lateral_forces', [x, u, p],
                           [expr['Fyf'], expr['Fyr']])
    f_downforce = ca.Function('downforce', [x, u, p],
                              [expr['F_down']])
    f_long_force = ca.Function('long_force', [x, u, p],
                               [expr['Fx']])
    
    f_inverse_dyn = ca.Function('inverse_dynamics', [expr['ay'], expr['r'], expr['r_dot']],
                               [expr['Fyf'], expr['Fyr']])

    return f_slip, f_forces, f_downforce, f_long_force, f_inverse_dyn
