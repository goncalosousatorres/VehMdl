def compute_aero(x, veh, settings, out):
    """
    Compute aerodynamic drag and downforce on front and rear axle.

    Returns:
        F_drag, F_down_f, F_down_r
    """
    v = x[1]  # assuming x = [s, v, vy, r, w_fl, w_fr, w_rl, w_rr]

    rho = 1.225  # air density
    CxA  = veh["aero"]["CxA"]
    CzAF = veh["aero"]["CzAF"]
    CzAR = veh["aero"]["CzAR"]

    if settings["vehicle_dynamics"].get("aero", True):
        F_drag   = out(-0.5 * rho * CxA  * v**2, "F_drag")
        F_down_f = out(-0.5 * rho * CzAF * v**2, "F_down_f")
        F_down_r = out(-0.5 * rho * CzAR * v**2, "F_down_r")
    else:
        F_drag   = out(0.0, "F_drag")
        F_down_f = out(0.0, "F_down_f")
        F_down_r = out(0.0, "F_down_r")

    return F_drag, F_down_f, F_down_r
