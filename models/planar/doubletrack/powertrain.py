import casadi as ca
import numpy as np

import numpy as np

def _build_pwt_envelopes(
    pwt,
    roll_rad,
    v_min=2.0,
    Nv=2000,
    plot=False,
):
    if "env_w_grid" in pwt:
        return  # already built

    gears = np.asarray(pwt["gears"], dtype=float)
    i_f   = float(pwt["final_drive"])
    eta   = float(pwt["efficiency"])
    rev_limit_rpm = float(pwt["rev_limit"])

    rpm_grid = np.asarray(pwt["map"]["rpm"], dtype=float)
    tq_drive = np.asarray(pwt["map"]["torque_drv"], dtype=float)
    tq_brake = np.asarray(pwt["map"]["torque_brk"], dtype=float)

    # -----------------------------
    # Max speed from rev limit
    # -----------------------------
    g_top = np.min(gears)
    w_e_max = 2.0 * np.pi * rev_limit_rpm / 60.0
    w_w_max = w_e_max / (i_f * g_top)
    v_max   = w_w_max * roll_rad

    v_grid = np.linspace(v_min, v_max, Nv)
    w_grid = v_grid / roll_rad

    # Engine rpm per gear
    rpm_e = w_grid[None, :] * (i_f * gears[:, None]) * 60.0 / (2.0*np.pi)

    # Interpolate engine maps
    Te_d = np.interp(rpm_e, rpm_grid, tq_drive, left=0.0, right=0.0)
    Te_b = np.interp(rpm_e, rpm_grid, tq_brake, left=0.0, right=0.0)

    # Wheel torques
    Tw_d = eta * (i_f * gears[:, None]) * Te_d
    Tw_b = eta * (i_f * gears[:, None]) * Te_b

    # Rev limiter
    valid = (rpm_e >= rpm_grid.min()) & (rpm_e <= rev_limit_rpm)
    Tw_d = np.where(valid, Tw_d, 0.0)
    Tw_b = np.where(valid, Tw_b, 0.0)

    # Envelopes
    Tw_drive_env = np.max(Tw_d, axis=0)
    Tw_brake_env = np.min(Tw_b, axis=0)

    pwt["env_w_grid"]     = w_grid.tolist()
    pwt["env_Tw_drive"]   = Tw_drive_env.tolist()
    pwt["env_Tw_brake"]   = Tw_brake_env.tolist()
    pwt["env_gear_drive"] = (1 + np.argmax(Tw_d, axis=0)).tolist()
    pwt["env_gear_brake"] = (1 + np.argmin(Tw_b, axis=0)).tolist()

    # -----------------------------
    # OPTIONAL DIAGNOSTIC PLOTS
    # -----------------------------
    if plot:
        _plot_powertrain_envelope(
            v_grid=v_grid,
            Tw_d=Tw_d,
            Tw_b=Tw_b,
            Tw_drive_env=Tw_drive_env,
            Tw_brake_env=Tw_brake_env,
            gear_drive=pwt["env_gear_drive"],
        )

def _plot_powertrain_envelope(
    v_grid,
    Tw_d,
    Tw_b,
    Tw_drive_env,
    Tw_brake_env,
    gear_drive,
):
    import matplotlib.pyplot as plt

    plt.figure(figsize=(10, 6))

    # Per-gear drive torques
    for g in range(Tw_d.shape[0]):
        plt.plot(v_grid, Tw_d[g], "--", alpha=0.4, label=f"Gear {g+1} drive")

    # Envelope
    plt.plot(v_grid, Tw_drive_env, "k", lw=2.5, label="Drive envelope")
    plt.plot(v_grid, Tw_brake_env, "r", lw=2.0, label="Brake envelope")

    plt.xlabel("Vehicle speed [m/s]")
    plt.ylabel("Wheel torque [Nm]")
    plt.title("Powertrain wheel torque envelopes")
    plt.grid(True)
    #plt.legend(ncol=2)
    plt.tight_layout()

    # -----------------------------
    # Best gear map
    # -----------------------------
    plt.figure(figsize=(9, 4))
    plt.plot(v_grid, gear_drive)
    plt.xlabel("Vehicle speed [m/s]")
    plt.ylabel("Best gear (drive)")
    plt.title("Best gear vs speed")
    plt.grid(True)
    plt.tight_layout()

    plt.show()


def compute_powertrain(x, u, veh, settings, out):
    """
    Powertrain model using OFFLINE wheel-torque envelopes (no per-gear loop in CasADi).

    Requires pt to contain:
      - env_w_grid
      - env_Tw_drive
      - env_Tw_brake
    Optional (debug/logging only):
      - env_gear_drive
      - env_gear_brake
    """

    pwt = veh["powertrain"]
    br = veh["brakes"]

    # --------------------------------------------------
    # BUILD ENVELOPES ONCE (LAZY INIT)
    # --------------------------------------------------
    torque_split = float(pwt.get("torque_split", 0.0))
    roll_rad_f = float(veh["tyres"]["front"]["roll_rad"])
    roll_rad_r = float(veh["tyres"]["rear"]["roll_rad"])
    roll_rad = (1.0 - torque_split) * roll_rad_r + torque_split * roll_rad_f

    _build_pwt_envelopes(
        pwt,
        roll_rad=roll_rad,
        v_min=2.0,
        Nv=2000,
        plot=False
    )

    # --------------------------------------------------
    # INPUT
    # --------------------------------------------------
    r_pedal = u[1]  # [-1, 1]
    r_throttle = out(ca.fmax(0.0, r_pedal), "r_throttle")  # [0,1]
    r_brake    = out(-ca.fmin(0.0, r_pedal), "r_brake")    # [0,1]

    # --------------------------------------------------
    # PARAMETERS
    # --------------------------------------------------
    torque_split = float(pwt.get("torque_split", 0.0))  # 0=RWD, 1=FWD

    # --------------------------------------------------
    # WHEEL SPEEDS FROM STATE VECTOR x
    # --------------------------------------------------
    w_fl = out(x[4], "w_fl")
    w_fr = out(x[5], "w_fr")
    w_f  = out(0.5 * (w_fl + w_fr), "w_f")

    if pwt.get("diff_locking", False):
        w_r = out(x[6], "w_r")  # locked rear axle
    else:
        w_rl = out(x[6], "w_rl")
        w_rr = out(x[7], "w_rr")
        w_r  = out(0.5 * (w_rl + w_rr), "w_r")

    w_drv = out((1.0 - torque_split) * w_r + torque_split * w_f, "w_drv")

    # --------------------------------------------------
    # ENVELOPE INTERPOLANTS (wheel speed -> wheel torque)
    # --------------------------------------------------
    w_grid = pwt["env_w_grid"]
    Tw_drive_grid = pwt["env_Tw_drive"]
    Tw_brake_grid = pwt["env_Tw_brake"]

    f_Tw_drive = ca.interpolant("f_Tw_drive_env", "linear", [w_grid], Tw_drive_grid)
    f_Tw_brake = ca.interpolant("f_Tw_brake_env", "linear", [w_grid], Tw_brake_grid)

    Tw_max = out(f_Tw_drive(w_drv), "Tw_max_env")   # >= 0
    Tw_min = out(f_Tw_brake(w_drv), "Tw_min_env")   # <= 0 (engine braking)

    # Optional: log best-gear maps (diagnostic only)
    if "env_gear_drive" in pwt and "env_gear_brake" in pwt:
        g_drive_grid = pwt["env_gear_drive"]
        g_brake_grid = pwt["env_gear_brake"]
        f_g_drive = ca.interpolant("f_g_drive_best", "linear", [w_grid], g_drive_grid)
        f_g_brake = ca.interpolant("f_g_brake_best", "linear", [w_grid], g_brake_grid)

        g_drive = out(f_g_drive(w_drv), "gear_drive_best")
        g_brake = out(f_g_brake(w_drv), "gear_brake_best")
        out(r_throttle * g_drive + (1.0 - r_throttle) * g_brake, "gear_eff")

    # --------------------------------------------------
    # APPLY DRIVER COMMAND (THROTTLE) + ENGINE BRAKING (COAST)
    # --------------------------------------------------
    Tw_drive_cmd = out(r_throttle * Tw_max + (1-r_throttle) * Tw_min, "Tw_drive_cmd")

    # Treat Tw_net as TOTAL driven axle torque (sum L+R)
    T_drive_ax_f = out(torque_split * Tw_drive_cmd, "T_drive_ax_f")
    T_drive_ax_r = out((1.0 - torque_split) * Tw_drive_cmd, "T_drive_ax_r")

    T_drive_fl = out(0.5 * T_drive_ax_f, "T_drive_fl")
    T_drive_fr = out(0.5 * T_drive_ax_f, "T_drive_fr")

    # --------------------------------------------------
    # BRAKING TORQUES (DOWNSTREAM OF DIFF) - unchanged
    # --------------------------------------------------
    brake_bal = float(br.get("brake_bal", 0.6))

    T_brk_f_max = float(br.get("brake_torque_front", 20000.0))
    T_brk_r_max = float(br.get("brake_torque_rear",  20000.0))

    T_brk_ax_f = out(r_brake * brake_bal       * T_brk_f_max, "T_brk_ax_f")
    T_brk_ax_r = out(r_brake * (1.0-brake_bal) * T_brk_r_max, "T_brk_ax_r")

    T_brk_fl = out(0.5 * T_brk_ax_f, "T_brk_fl")
    T_brk_fr = out(0.5 * T_brk_ax_f, "T_brk_fr")
    T_brk_rl = out(0.5 * T_brk_ax_r, "T_brk_rl")
    T_brk_rr = out(0.5 * T_brk_ax_r, "T_brk_rr")

    return {
        "T_drive_fl": T_drive_fl,
        "T_drive_fr": T_drive_fr,
        "T_drive_ax_r": T_drive_ax_r,
        "T_brk_fl": T_brk_fl,
        "T_brk_fr": T_brk_fr,
        "T_brk_rl": T_brk_rl,
        "T_brk_rr": T_brk_rr,
    }
