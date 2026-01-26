import casadi as ca

def compute_dynamics(
    x,
    veh,
    settings,
    Fx_wheel, Fy_wheel,     # wheel-frame forces: keys "f", "r"
    Fx_body,  Fy_body,      # body-frame forces: keys "f", "r"
    F_drag,
    T_f, T_r,               # torques at front & rear tyres
    out
):
    """
    SINGLE-TRACK vehicle dynamics:

        States:  s, v, vy, r, w_f, w_r

    Inputs:
        Fx_wheel, Fy_wheel : dict {"f": Fx_f, "r": Fx_r} in WHEEL frame
        Fx_body,  Fy_body  : dict {"f": Fx_f_b, "r": Fx_r_b} in BODY frame
        T_f, T_r           : tyre torques from powertrain (front, rear)
        F_drag             : aerodynamic drag (body x-direction, opposite sign)
    """

    # ------------------------------
    # Unpack states
    # ------------------------------
    s   = x[0]
    v   = x[1]
    vy  = x[2]
    r   = x[3]

    w_f = x[4]
    w_r = x[5]

    # ------------------------------
    # Vehicle parameters
    # ------------------------------
    m  = veh["mass"]["m"]
    Iz = veh["mass"]["Iz"]

    lf = veh["geometry"]["xCG"]
    lr = veh["geometry"]["l"] - lf

    Iyy_whl_f = veh["tyres"]["front"]["wheel_inertia"]
    Iyy_whl_r = veh["tyres"]["rear"]["wheel_inertia"]

    Rf = veh["tyres"]["front"]["roll_rad"]
    Rr = veh["tyres"]["rear"]["roll_rad"]

    long_dyn_on = settings["vehicle_dynamics"].get("longitudinal_dynamics", True)

    # ------------------------------
    # Total body-frame forces
    # ------------------------------
    Fx_total = out(
        Fx_body["f"] + Fx_body["r"] - F_drag,
        "Fx_total"
    )

    Fy_total = out(
        Fy_body["f"] + Fy_body["r"],
        "Fy_total"
    )

    # ------------------------------
    # Longitudinal dynamics
    # ------------------------------
    if long_dyn_on:
        v_dot = out(Fx_total / m + r * vy, "v_dot")
    else:
        v_dot = out(0.0, "v_dot")

    # Always integrate arc-length
    s_dot = out(v, "s_dot")

    # ------------------------------
    # Lateral dynamics
    # ------------------------------
    vy_dot = out(Fy_total / m - r * v, "vy_dot")

    # ------------------------------
    # Yaw dynamics (single-track)
    # ------------------------------
    # No track width → no (Fx * t/2) terms
    # Classic bicycle model:
    #
    #   Mz = lf * Fy_f  -  lr * Fy_r
    #
    Mz = out(
        Fy_body["f"] * lf - Fy_body["r"] * lr,
        "Mz"
    )

    r_dot = out(Mz / Iz, "r_dot")

    # ------------------------------
    # Wheel rotational dynamics
    # ------------------------------
    if long_dyn_on:
        # Front wheel
        w_f_dot = out(
            (T_f - Fx_wheel["f"] * Rf) / Iyy_whl_f,
            "w_f_dot"
        )
        # Rear wheel
        w_r_dot = out(
            (T_r - Fx_wheel["r"] * Rr) / Iyy_whl_r,
            "w_r_dot"
        )
    else:
        w_f_dot = out(0.0, "w_f_dot")
        w_r_dot = out(0.0, "w_r_dot")

    # ------------------------------
    # Useful accelerations in body frame
    # ------------------------------
    ax = out(v_dot - r * vy, "ax")
    ay = out(vy_dot + r * v, "ay")

    # ------------------------------
    # Return state derivative
    # ------------------------------
    return ca.vertcat(
        s_dot, v_dot, vy_dot, r_dot,
        w_f_dot, w_r_dot
    )
