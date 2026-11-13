import casadi as ca

def compute_dynamics(
    x,
    veh,
    settings,
    Fx_wheel, Fy_wheel,     # wheel-frame forces
    Fx_body,  Fy_body,      # body-frame forces
    F_drag,
    # powertrain outputs (NEW API)
    T_drive_fl, T_drive_fr, T_drive_ax_r,
    T_brk_fl, T_brk_fr, T_brk_rl, T_brk_rr,
    out,
    Fext_x = 0, Fext_y = 0, Mext_z = 0
):
    """
    Vehicle dynamics + wheel/axle rotational dynamics with open/locked rear diff.

    State layout:
      - Always: [s, v, vy, r, w_fl, w_fr, ...]
      - Open rear diff:  ... w_rl, w_rr     (len(x)=8)
      - Locked rear diff: ... w_r           (len(x)=7)

    Rear diff flag:
      veh["powertrain"]["diff_locking"] : True = locked, False = open
    """

    # ------------------------------
    # Unpack states (common)
    # ------------------------------
    s   = x[0]
    v   = x[1]
    vy  = x[2]
    r   = x[3]

    w_fl = x[4]
    w_fr = x[5]

    # ------------------------------
    # Parameters
    # ------------------------------
    m  = veh["mass"]["m"]
    Iz = veh["mass"]["Iz"]

    lf = veh["geometry"]["xCG"]
    lr = veh["geometry"]["l"] - lf

    tf = veh["geometry"]["tf"]
    tr = veh["geometry"]["tr"]

    Iyy_whl_f = veh["tyres"]["front"]["wheel_inertia"]
    Iyy_whl_r = veh["tyres"]["rear"]["wheel_inertia"]

    Rf = veh["tyres"]["front"]["roll_rad"]
    Rr = veh["tyres"]["rear"]["roll_rad"]

    long_dyn_on = settings["vehicle_dynamics"].get("longitudinal_dynamics", True)

    # diff flag (rear)
    pt = veh.get("powertrain", {})
    diff_locked_r = bool(pt.get("diff_locking", False))

    # ------------------------------
    # Total forces and moments in body frame
    # ------------------------------
    Fx_total = out(
        Fx_body["fl"] + Fx_body["fr"] + Fx_body["rl"] + Fx_body["rr"] - 
        F_drag +
        Fext_x,
        "Fx_total"
    )

    Fy_total = out(
        Fy_body["fl"] + Fy_body["fr"] + Fy_body["rl"] + Fy_body["rr"] +
        Fext_y,
        "Fy_total"
    )

    Mz = out(
        (Fy_body["fl"] + Fy_body["fr"]) * lf -
        (Fy_body["rl"] + Fy_body["rr"]) * lr +
        (Fx_body["fr"] - Fx_body["fl"]) * tf/2 +
        (Fx_body["rr"] - Fx_body["rl"]) * tr/2 + 
        Mext_z,
        "Mz"
    )

    # ------------------------------
    # Plane Dynamics
    # ------------------------------
    s_dot = out(v, "s_dot")

    if long_dyn_on:
        v_dot = out(Fx_total / m + r * vy, "v_dot")
    else:
        v_dot = out(0.0, "v_dot")

    vy_dot = out(Fy_total / m - r * v, "vy_dot")

    r_dot = out(Mz / Iz, "r_dot")

    # ------------------------------
    # Wheel / axle rotational dynamics
    # ------------------------------
    if long_dyn_on:
        # Net front wheel torques (drive - brake), downstream braking
        T_fl = out(T_drive_fl - T_brk_fl, "T_fl")
        T_fr = out(T_drive_fr - T_brk_fr, "T_fr")

        w_fl_dot = out((T_fl - Rf * Fx_wheel["fl"]) / Iyy_whl_f, "w_fl_dot")
        w_fr_dot = out((T_fr - Rf * Fx_wheel["fr"]) / Iyy_whl_f, "w_fr_dot")

        # Rear axle
        if diff_locked_r:
            # locked: single rear axle speed state at x[6]
            w_r = x[6]

            # Net rear axle torque = driveline torque - sum of wheel brakes
            T_ax_r_net = out(T_drive_ax_r - (T_brk_rl + T_brk_rr), "T_ax_r_net")

            I_ax_r  = 2.0 * Iyy_whl_r
            Fx_ax_r = Fx_wheel["rl"] + Fx_wheel["rr"]

            w_r_dot = out((T_ax_r_net - Rr * Fx_ax_r) / I_ax_r, "w_r_dot")

            # return 7-state derivative
            xdot = ca.vertcat(
                s_dot, v_dot, vy_dot, r_dot,
                w_fl_dot, w_fr_dot, w_r_dot
            )
        else:
            # open: independent rear wheel speeds at x[6], x[7]
            w_rl = x[6]
            w_rr = x[7]

            # Ideal open diff: equal driveline torque split
            T_drv_rl = out(0.5 * T_drive_ax_r, "T_drv_rl")
            T_drv_rr = out(0.5 * T_drive_ax_r, "T_drv_rr")

            T_rl = out(T_drv_rl - T_brk_rl, "T_rl")
            T_rr = out(T_drv_rr - T_brk_rr, "T_rr")

            w_rl_dot = out((T_rl - Rr * Fx_wheel["rl"]) / Iyy_whl_r, "w_rl_dot")
            w_rr_dot = out((T_rr - Rr * Fx_wheel["rr"]) / Iyy_whl_r, "w_rr_dot")

            # return 8-state derivative
            xdot = ca.vertcat(
                s_dot, v_dot, vy_dot, r_dot,
                w_fl_dot, w_fr_dot, w_rl_dot, w_rr_dot
            )

    else:
        # Longitudinal dynamics disabled: freeze wheel speeds
        w_fl_dot = out(0.0, "w_fl_dot")
        w_fr_dot = out(0.0, "w_fr_dot")

        if diff_locked_r:
            w_r_dot = out(0.0, "w_r_dot")
            xdot = ca.vertcat(
                s_dot, v_dot, vy_dot, r_dot,
                w_fl_dot, w_fr_dot, w_r_dot
            )
        else:
            w_rl_dot = out(0.0, "w_rl_dot")
            w_rr_dot = out(0.0, "w_rr_dot")
            xdot = ca.vertcat(
                s_dot, v_dot, vy_dot, r_dot,
                w_fl_dot, w_fr_dot, w_rl_dot, w_rr_dot
            )

    # ------------------------------
    # Convenience outputs
    # ------------------------------
    ax = out(v_dot - r * vy, "ax")
    ay = out(vy_dot + r * v, "ay")

    return xdot
