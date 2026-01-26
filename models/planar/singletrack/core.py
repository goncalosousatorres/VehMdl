import casadi as ca

def build_states():
    """
    State vector for single-track model:
      s      - distance along track
      v      - longitudinal velocity
      vy     - lateral velocity
      r      - yaw rate
      w_f    - front wheel angular velocity
      w_r    - rear wheel angular velocity
    """

    s   = ca.MX.sym('s')
    v   = ca.MX.sym('v')
    vy  = ca.MX.sym('vy')
    r   = ca.MX.sym('r')

    w_f = ca.MX.sym("w_f")
    w_r = ca.MX.sym("w_r")

    x = ca.vertcat(s, v, vy, r, w_f, w_r)
    return x


def build_inputs():
    """
    Inputs: steering angle and throttle/brake pedal.
    """
    delta   = ca.MX.sym('delta')
    r_pedal = ca.MX.sym('r_pedal')
    return ca.vertcat(delta, r_pedal)


def make_out_collector():
    """
    Same out-collector utility as in DT model.
    """
    all_vars = {}

    def out(expr, name: str):
        all_vars[name] = expr
        return expr

    return out, all_vars
