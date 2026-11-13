# models/planar/dt_core.py
import casadi as ca

# models/planar/dt_core.py
import casadi as ca

def build_states(veh=None):
    """
    Define the state vector for the planar double-track model.

    If the rear differential is locked, use a single rear axle speed state w_r
    instead of separate w_rl and w_rr.
    """
    s   = ca.MX.sym('s')
    v   = ca.MX.sym('v')
    vy  = ca.MX.sym('vy')
    r   = ca.MX.sym('r')

    w_fl = ca.MX.sym("w_fl")
    w_fr = ca.MX.sym("w_fr")

    # -------- Differential-dependent rear wheel speed state(s)
    if veh['powertrain']['diff_locking']:
        w_r = ca.MX.sym("w_r")  # single rear axle speed
        x = ca.vertcat(s, v, vy, r, w_fl, w_fr, w_r)
    else:
        w_rl = ca.MX.sym("w_rl")
        w_rr = ca.MX.sym("w_rr")
        x = ca.vertcat(s, v, vy, r, w_fl, w_fr, w_rl, w_rr)

    return x



def build_inputs():
    delta   = ca.MX.sym('delta')
    r_pedal = ca.MX.sym('r_pedal')

    Fext_x  = ca.MX.sym('Fext_x')   # + forward in body frame
    Fext_y  = ca.MX.sym('Fext_y')   # + left in body frame
    Mext_z  = ca.MX.sym('Mext_z')   # + yaw moment (about CG)

    u = ca.vertcat(delta, r_pedal, Fext_x, Fext_y, Mext_z)
    return u



def make_out_collector():
    """
    Create a collector for all intermediate variables.

    Returns:
        out_fn(expr, name) -> expr  (and stores expr under that name)
        all_vars: dict name -> expr
    """
    all_vars = {}

    def out(expr, name: str):
        all_vars[name] = expr
        return expr

    return out, all_vars
