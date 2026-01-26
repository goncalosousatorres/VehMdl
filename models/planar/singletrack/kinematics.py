import casadi as ca

# -------------------------------------------------------------
# 1. WHEEL POSITIONS (SINGLE-TRACK)
# -------------------------------------------------------------
def wheel_positions(veh):
    """
    Front wheel at +lf, rear wheel at -lr.
    No track width.
    """

    lf = veh["geometry"]["xCG"]
    lr = veh["geometry"]["l"] - lf

    return {
        "f": ( lf,  0.0 ),   # front wheel
        "r": ( -lr, 0.0 ),   # rear wheel
    }


# -------------------------------------------------------------
# 2. WHEEL VELOCITIES IN BODY FRAME
# -------------------------------------------------------------
def wheel_velocities(x, positions, out):
    """
    vx_wheel = v  - r * y
    vy_wheel = vy + r * x

    Single-track => y = 0 for both wheels.
    """

    v  = x[1]
    vy = x[2]
    r  = x[3]

    vx_i = {}
    vy_i = {}

    for name, (xi, yi) in positions.items():
        vx_wheel = v  - r * yi
        vy_wheel = vy + r * xi

        vx_i[name] = out(vx_wheel, f"vx_{name}")
        vy_i[name] = out(vy_wheel, f"vy_{name}")

    return vx_i, vy_i


# -------------------------------------------------------------
# 3. SLIP ANGLES (BICYCLE MODEL)
# -------------------------------------------------------------
def slip_angles(vx_i, vy_i, delta, out):
    """
    Standard bicycle-model slip angles:

      Front:  α_f = δ - atan2(vy_f, vx_f)
      Rear :  α_r =      -atan2(vy_r, vx_r)
    """

    alpha = {}

    # FRONT
    vx_f = vx_i["f"]
    vy_f = vy_i["f"]
    vx_safe_f = vx_f + 1e-6

    alpha_raw_f = ca.atan2(vy_f, vx_safe_f)
    alpha_f = delta - alpha_raw_f
    alpha["f"] = out(alpha_f, "alpha_f")

    # REAR
    vx_r = vx_i["r"]
    vy_r = vy_i["r"]
    vx_safe_r = vx_r + 1e-6

    alpha_raw_r = ca.atan2(vy_r, vx_safe_r)
    alpha_r = -alpha_raw_r
    alpha["r"] = out(alpha_r, "alpha_r")

    return alpha


# -------------------------------------------------------------
# 4. SLIP RATIOS (SINGLE-TRACK)
# -------------------------------------------------------------
def slip_ratios(x, vx_i, veh, settings, out):
    """
    κ = (ω*R - vx) / |vx|

    Only one front wheel speed (w_f) and one rear wheel speed (w_r).
    """

    long_dyn_on = settings["vehicle_dynamics"].get("longitudinal_dynamics", True)

    # radii
    Rf = veh["tyres"]["front"]["roll_rad"]
    Rr = veh["tyres"]["rear"]["roll_rad"]

    # wheel speeds
    w_f = x[4]
    w_r = x[5]

    # no longitudinal wheel dynamics -> slip = 0
    if not long_dyn_on:
        return {
            "f": out(0.0, "kappa_f"),
            "r": out(0.0, "kappa_r"),
        }

    def kappa(vx, w, R, name):
        vx_safe = ca.sqrt(vx*vx + 1e-6)
        return out((w*R - vx) / vx_safe, name)

    k_f = kappa(vx_i["f"], w_f, Rf, "kappa_f")
    k_r = kappa(vx_i["r"], w_r, Rr, "kappa_r")

    return {"f": k_f, "r": k_r}
