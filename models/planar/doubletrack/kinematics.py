import casadi as ca

def wheel_positions(veh):
    lf = veh["geometry"]["xCG"]
    lr = veh["geometry"]["l"] - lf
    tf = veh["geometry"]["tf"]
    tr = veh["geometry"]["tr"]

    return {
        "fl": ( lf,  tf/2),
        "fr": ( lf, -tf/2),
        "rl": (-lr,  tr/2),
        "rr": (-lr, -tr/2),
    }

def wheel_velocities(x, positions, out):
    v, vy, r = x[1], x[2], x[3]

    vx_i = {}
    vy_i = {}

    for name, (xi, yi) in positions.items():
        vx_wheel = v  - r * yi
        vy_wheel = vy + r * xi
        vx_i[name] = out(vx_wheel, f"vx_{name}")
        vy_i[name] = out(vy_wheel, f"vy_{name}")

    return vx_i, vy_i

def slip_angles(vx_i, vy_i, delta, out):
    """
    Compute slip angles per wheel:
        alpha = atan2(vy_local, vx_local) - steering_angle

    For rear wheels, steering_angle = 0
    """

    alpha = {}

    for name in ["fl", "fr", "rl", "rr"]:
        vx = vx_i[name]
        vy = vy_i[name]

        # avoid division by zero while preserving sign
        vx_safe = vx + 1e-6

        # base slip angle
        alpha_raw = ca.atan2(vy, vx_safe)

        # subtract steering for front wheels
        if name in ["fl", "fr"]:
            alpha_i = delta - alpha_raw
        else:
            alpha_i = -alpha_raw

        alpha[name] = out(alpha_i, f"alpha_{name}")

    return alpha

def slip_ratios(x, vx_i, veh, settings, out):
    """
    Compute slip ratio κ for each wheel.

    Open diff:
        κ_rl uses w_rl (x[6]) and κ_rr uses w_rr (x[7])

    Locked diff:
        rear axle has a single speed state w_r (x[6])
        κ_rl and κ_rr both use w_r, but with their own vx at the wheel centers
    """
    long_dyn_on = settings["vehicle_dynamics"].get("longitudinal_dynamics", True)

    # wheel radii
    Rf = veh["tyres"]["front"]["roll_rad"]
    Rr = veh["tyres"]["rear"]["roll_rad"]

    # diff flag (True = locked, False = open)
    diff_locked = bool(veh["powertrain"].get("diff_locking", False))

    # state wheel speeds (front always independent)
    w_fl = x[4]
    w_fr = x[5]

    # For longitudinal_dynamics OFF:
    # κ must remain zero, because wheel speed is frozen and vx_i is driven purely by v.
    if not long_dyn_on:
        return {
            "fl": out(0.0, "kappa_fl"),
            "fr": out(0.0, "kappa_fr"),
            "rl": out(0.0, "kappa_rl"),
            "rr": out(0.0, "kappa_rr"),
        }

    # Define safe slip ratio function
    def kappa(vx, w, R, name):
        vx_safe = ca.sqrt(vx * vx + 1e-6)
        return out((w * R - vx) / vx_safe, name)

    if diff_locked:
        # Locked rear diff: single rear axle speed state at x[6]
        w_r = x[6]
        kappa_rl = kappa(vx_i["rl"], w_r, Rr, "kappa_rl")
        kappa_rr = kappa(vx_i["rr"], w_r, Rr, "kappa_rr")
    else:
        # Open rear diff: independent rear wheel speeds at x[6], x[7]
        w_rl = x[6]
        w_rr = x[7]
        kappa_rl = kappa(vx_i["rl"], w_rl, Rr, "kappa_rl")
        kappa_rr = kappa(vx_i["rr"], w_rr, Rr, "kappa_rr")

    # Compute slip ratios
    return {
        "fl": kappa(vx_i["fl"], w_fl, Rf, "kappa_fl"),
        "fr": kappa(vx_i["fr"], w_fr, Rf, "kappa_fr"),
        "rl": kappa_rl,
        "rr": kappa_rr,
    }


