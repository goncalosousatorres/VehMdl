def compute_vertical_loads(veh, F_down_f, F_down_r, ay, settings, out):
    """
    Compute static + aero-based vertical loads on each wheel,
    optionally including quasi-static lateral weight transfer.

    Inputs
    ------
    veh      : vehicle parameter dict
    F_down_f : aerodynamic downforce on front axle [N] (negative)
    F_down_r : aerodynamic downforce on rear axle [N] (negative)
    ay       : lateral acceleration at CG in BODY frame [m/s^2]
               (positive = acceleration to +y / left)
    settings : full model settings dict
    out      : collector function

    Returns
    -------
    dict with:
        "fl", "fr", "rl", "rr" : wheel loads
        "axle_f", "axle_r"     : total axle loads
    """
    m  = veh["mass"]["m"]
    g  = 9.81

    lf = veh["geometry"]["xCG"]
    lr = veh["geometry"]["l"] - lf

    tf = veh["geometry"]["tf"]
    tr = veh["geometry"]["tr"]

    # CG height (try several common keys, fallback if missing)
    geom = veh["geometry"]
    h_cg = geom.get("hCG", geom.get("h_cg", 0.3))

    # --------------------------------------------------------
    # 1) STATIC + AERO AXLE LOADS (same as before)
    # --------------------------------------------------------
    Fz_f0 = m * g * lr / (lf + lr) + F_down_f
    Fz_r0 = m * g * lf / (lf + lr) + F_down_r

    Fz_f0 = out(Fz_f0, "Fz_f_static")
    Fz_r0 = out(Fz_r0, "Fz_r_static")

    # Default: no weight transfer → symmetric split
    Fz_fl = Fz_f0 / 2.0
    Fz_fr = Fz_f0 / 2.0
    Fz_rl = Fz_r0 / 2.0
    Fz_rr = Fz_r0 / 2.0

    # --------------------------------------------------------
    # 2) LATERAL WEIGHT TRANSFER (if enabled)
    # --------------------------------------------------------
    if settings["vehicle_dynamics"].get("weight_transfer", False):
        # Total roll moment at CG due to lateral acceleration
        # Ay positive (to +y / left) → car rolls to the RIGHT
        # → more load on right-hand wheels (y < 0).
        M_roll_total = m * ay * h_cg

        # Try to use roll stiffness distribution if available
        susp_data = veh.get("suspension", {})
        k_roll_f = susp_data.get("k_roll_f", None)
        k_roll_r = susp_data.get("k_roll_r", None)

        if k_roll_f is not None and k_roll_r is not None and (k_roll_f + k_roll_r) > 0:
            # Distribute roll moment by roll stiffness front/rear
            M_f = M_roll_total * k_roll_f / (k_roll_f + k_roll_r)
            M_r = M_roll_total * k_roll_r / (k_roll_f + k_roll_r)
        else:
            # Fallback: distribute by static axle load proportion
            denom = Fz_f0 + Fz_r0 + 1e-6
            M_f = M_roll_total * (Fz_f0 / denom)
            M_r = M_roll_total * (Fz_r0 / denom)

        # Convert roll moment at axle to *axle* load transfer.
        # Sign convention:
        #  - Ay > 0 (left corner) → roll to the RIGHT → more load on right wheels.
        #  - Right wheels have y < 0 in your geometry.
        #  We define dFz_axle so that:
        #     Fz_left  = Fz_axle/2 - dFz_axle/2
        #     Fz_right = Fz_axle/2 + dFz_axle/2
        #
        # Therefore for Ay>0 we want dFz_axle > 0.
        #
        dFz_f = out(M_f / tf, "dFz_f")
        dFz_r = out(M_r / tr, "dFz_r")

        # Apply to each wheel
        Fz_fl = Fz_f0 / 2.0 - dFz_f / 2.0
        Fz_fr = Fz_f0 / 2.0 + dFz_f / 2.0

        Fz_rl = Fz_r0 / 2.0 - dFz_r / 2.0
        Fz_rr = Fz_r0 / 2.0 + dFz_r / 2.0

    # Store final wheel loads
    Fz_fl = out(Fz_fl, "Fz_fl")
    Fz_fr = out(Fz_fr, "Fz_fr")
    Fz_rl = out(Fz_rl, "Fz_rl")
    Fz_rr = out(Fz_rr, "Fz_rr")

    return {
        "fl": Fz_fl,
        "fr": Fz_fr,
        "rl": Fz_rl,
        "rr": Fz_rr,
        "axle_f": Fz_f0,
        "axle_r": Fz_r0,
    }
