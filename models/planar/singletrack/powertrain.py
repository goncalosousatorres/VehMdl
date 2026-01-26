import casadi as ca

def compute_powertrain(x, u, veh, settings, out, Fx_wheel=None):
    """
    Single-track powertrain with one pedal input:

        u[0] = delta         (steering)  [ignored here]
        u[1] = r_pedal ∈ [-1, 1]
                -1 = full brake
                +1 = full throttle

    Outputs:
        - T_f : torque at front tyre  (positive = driving, negative = braking)
        - T_r : torque at rear  tyre
    """

    pt = veh["powertrain"]

    # --------------------------------------------------------------
    # INPUTS
    # --------------------------------------------------------------
    delta   = u[0]                # not used here, but kept for clarity
    r_pedal = u[1]

    # Split pedal into throttle and brake components in [0, 1]
    r_throttle = out(ca.fmax(0.0, r_pedal), "r_throttle")
    r_brake    = out(-ca.fmin(0.0, r_pedal), "r_brake")

    # --------------------------------------------------------------
    # BASIC PARAMETERS
    # --------------------------------------------------------------
    torque_split = pt.get("torque_split", 0.0)   # 0 = pure RWD, 1 = pure FWD

    # Simple engine torque model (constant max torque scaled by pedal)
    T_engine_max = pt.get("T_engine_max", 20000.0)
    T_engine     = out(r_throttle * T_engine_max, "T_engine")

    # Drive torques per axle (single tyre per axle in single-track)
    T_drive_f = out(torque_split        * T_engine, "T_drive_f")
    T_drive_r = out((1.0 - torque_split) * T_engine, "T_drive_r")

    # Brake torques (positive = braking magnitude)
    T_brk_f_max = pt.get("brake_torque_front", 0.0)
    T_brk_r_max = pt.get("brake_torque_rear",  0.0)

    T_brk_f = out(r_brake * T_brk_f_max, "T_brk_f")
    T_brk_r = out(r_brake * T_brk_r_max, "T_brk_r")

    # --------------------------------------------------------------
    # TORQUE AT TYRES (single-track)
    # --------------------------------------------------------------
    # Sign convention:
    #   +T_drive  → accelerates wheel
    #   +T_brake  → opposes rotation
    # Net torque = drive - brake
    T_f = out(T_drive_f - T_brk_f, "T_f")
    T_r = out(T_drive_r - T_brk_r, "T_r")

    return {
        "T_engine":   T_engine,
        "T_drive_f":  T_drive_f,
        "T_drive_r":  T_drive_r,
        "T_brk_f":    T_brk_f,
        "T_brk_r":    T_brk_r,
        "r_throttle": r_throttle,
        "r_brake":    r_brake,
        "T_f":        T_f,
        "T_r":        T_r,
    }
