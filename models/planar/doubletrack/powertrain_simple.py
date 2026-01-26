import casadi as ca

def compute_powertrain(x, u, veh, settings, out):
    """
    Powertrain model.

    Outputs:
      - Front wheel drive torques: T_drive_fl, T_drive_fr
      - Rear axle drive torque:    T_drive_ax_r
      - Wheel brake torques:       T_brk_fl, T_brk_fr, T_brk_rl, T_brk_rr

    Differential logic is NOT handled here.
    """

    pt = veh["powertrain"]
    br = veh["brakes"]

    # --------------------------------------------------
    # INPUT
    # --------------------------------------------------
    r_pedal = u[1]  # [-1, 1]

    r_throttle = out(ca.fmax(0.0, r_pedal), "r_throttle")
    r_brake    = out(-ca.fmin(0.0, r_pedal), "r_brake")

    # --------------------------------------------------
    # ENGINE / DRIVE TORQUE
    # --------------------------------------------------
    T_engine_max = pt.get("T_engine_max", 20000.0)
    torque_split = pt.get("torque_split", 0.0)  # 0 = RWD, 1 = FWD

    T_engine = out(r_throttle * T_engine_max, "T_engine")

    # Axle drive torques
    T_drive_ax_f = out(torque_split * T_engine, "T_drive_ax_f")
    T_drive_ax_r = out((1.0 - torque_split) * T_engine, "T_drive_ax_r")

    # Front axle is assumed open
    T_drive_fl = out(0.5 * T_drive_ax_f, "T_drive_fl")
    T_drive_fr = out(0.5 * T_drive_ax_f, "T_drive_fr")

    # --------------------------------------------------
    # BRAKING TORQUES (DOWNSTREAM OF DIFF)
    # --------------------------------------------------
    brake_bal = br.get("brake_bal", 0.6)  # front fraction

    T_brk_f_max = br.get("brake_torque_front", 0.0)
    T_brk_r_max = br.get("brake_torque_rear",  0.0)

    # Axle brake torques
    T_brk_ax_f = out(r_brake * brake_bal       * T_brk_f_max, "T_brk_ax_f")
    T_brk_ax_r = out(r_brake * (1.0-brake_bal) * T_brk_r_max, "T_brk_ax_r")

    # Wheel brake torques (symmetric by default)
    T_brk_fl = out(0.5 * T_brk_ax_f, "T_brk_fl")
    T_brk_fr = out(0.5 * T_brk_ax_f, "T_brk_fr")
    T_brk_rl = out(0.5 * T_brk_ax_r, "T_brk_rl")
    T_brk_rr = out(0.5 * T_brk_ax_r, "T_brk_rr")

    return {
        # drive torques
        "T_drive_fl": T_drive_fl,
        "T_drive_fr": T_drive_fr,
        "T_drive_ax_r": T_drive_ax_r,

        # brake torques
        "T_brk_fl": T_brk_fl,
        "T_brk_fr": T_brk_fr,
        "T_brk_rl": T_brk_rl,
        "T_brk_rr": T_brk_rr,
    }
