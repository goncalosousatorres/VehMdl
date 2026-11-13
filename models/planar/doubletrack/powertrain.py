import casadi as ca
import numpy as np

import numpy as np

# -----------------------------
# Helper: smooth max/min and smooth clamp
# -----------------------------
def smooth_max(a, b, eps=1e-6):
    # C1 smooth approximation of max(a,b)
    return 0.5 * (a + b + ca.sqrt((a - b)**2 + eps**2))

def smooth_min(a, b, eps=1e-6):
    # C1 smooth approximation of min(a,b)
    return 0.5 * (a + b - ca.sqrt((a - b)**2 + eps**2))

def smooth_clip(xv, lo, hi, eps=1e-6):
    # Smoothly clamp xv to [lo, hi]
    return smooth_min(smooth_max(xv, lo, eps), hi, eps)

def _smooth_envelope(y, window=9, passes=2):
    """
    Light symmetric moving-average smoothing.
    - window must be odd.
    - passes=1..3 typically.
    This reduces small kinks without changing levels much.
    """
    y = np.asarray(y, dtype=float).copy()
    window = int(window)
    if window < 3:
        return y
    if window % 2 == 0:
        window += 1

    kernel = np.ones(window, dtype=float) / window
    pad = window // 2

    for _ in range(int(passes)):
        ypad = np.pad(y, (pad, pad), mode="edge")
        y = np.convolve(ypad, kernel, mode="valid")

    return y

def _build_pwt_envelopes(
    pwt,
    roll_rad,
    v_min=2.0,
    Nv=2000,
    plot=False,
):
    
    rpm_smooth_band= 150.0   # rpm smoothing band near min rpm and rev limit
    softmax_beta=0.02       # 1/Nm, softmax sharpness for max/min across gears

    if "env_w_grid" in pwt:
        return  # already built

    gears = np.asarray(pwt["gears"], dtype=float)
    i_f   = float(pwt["final_drive"])
    eta   = float(pwt["efficiency"])

    rev_limit_rpm = float(pwt["rev_limit"])

    rpm_grid = np.asarray(pwt["map"]["rpm"], dtype=float)
    tq_drive = np.asarray(pwt["map"]["torque_drv"], dtype=float)
    tq_brake = np.asarray(pwt["map"]["torque_brk"], dtype=float)

    rpm_min = float(rpm_grid.min())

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

    # numerically stable sigmoid
    def sigmoid(z):
        z = np.clip(z, -60.0, 60.0)
        return 1.0 / (1.0 + np.exp(-z))
    
    band = max(rpm_smooth_band, 1e-6)

    s_low  = sigmoid((rpm_e - rpm_min) / band)              # ~0 below rpm_min, ~1 above
    s_high = sigmoid((rev_limit_rpm - rpm_e) / band)        # ~1 below limit, ~0 above
    s_valid = s_low * s_high                                # smooth "window"

    # Rev limiter
    valid = (rpm_e >= rpm_grid.min()) & (rpm_e <= rev_limit_rpm)
    Tw_d = np.where(valid, Tw_d, 0.0)
    Tw_b = np.where(valid, Tw_b, 0.0)

    #Tw_d = Tw_d * s_valid
    #Tw_b = Tw_b * s_valid

    # -----------------------------
    # Smooth max/min across gears
    # softmax(T) = sum(T_i * exp(beta*T_i))/sum(exp(beta*T_i))
    # softmin(T) = -softmax(-T)
    # -----------------------------
    beta = float(softmax_beta)

    # guard: if beta too small, it becomes an average; too large, may overflow
    beta = max(beta, 1e-8)

    # For numerical stability, subtract max before exp
    def softmax_weighted(T, beta):
        # T shape (Ng, Nv)
        Tm = np.max(T, axis=0, keepdims=True)  # (1, Nv)
        W = np.exp(beta * (T - Tm))
        return np.sum(T * W, axis=0) / np.sum(W, axis=0)


    # Envelopes
    Tw_drive_env = np.max(Tw_d, axis=0)
    Tw_brake_env = np.min(Tw_b, axis=0)

    # --- NEW: light post-smoothing ---
    # choose small window; Nv=2000 so window=7..21 is mild
    Tw_drive_env = _smooth_envelope(Tw_drive_env, window=11, passes=2)
    Tw_brake_env = _smooth_envelope(Tw_brake_env, window=11, passes=2)

    #Tw_drive_env = softmax_weighted(Tw_d, beta)                 # smooth max
    #Tw_brake_env = -softmax_weighted(-Tw_b, beta)               # smooth min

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

    # You can tune these if IPOPT still struggles
    eps_split = float(settings.get("powertrain", {}).get("smooth_eps_split", 1e-6))
    eps_clip  = float(settings.get("powertrain", {}).get("smooth_eps_clip",  1e-6))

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
        plot=True
    )

    # --------------------------------------------------
    # INPUT
    # --------------------------------------------------
    r_pedal = u[1]  # [-1, 1]
    r_throttle = out(smooth_max(0.0, r_pedal, eps_split), "r_throttle")  # [0,1] ideally
    r_brake    = out(-smooth_min(0.0, r_pedal, eps_split), "r_brake")    # [0,1] ideally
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
