import casadi as ca

def compute_vertical_loads(veh, F_down_f, F_down_r, ay, settings, out):
    """
    Compute static + aero vertical loads for a SINGLE-TRACK model.

    Returns:
        {
            "f":  Fz_f,     # front tire vertical load
            "r":  Fz_r,     # rear  tire vertical load
            "axle_f": Fz_f, # provided for compatibility
            "axle_r": Fz_r
        }
    """

    m  = veh["mass"]["m"]
    g  = 9.81

    lf = veh["geometry"]["xCG"]
    lr = veh["geometry"]["l"] - lf

    # CG height
    geom = veh["geometry"]
    h_cg = geom.get("hCG", geom.get("h_cg", 0.3))

    # ---------------------------------------------
    # 1) STATIC + AERO AXLE LOADS (same physics)
    # ---------------------------------------------
    Fz_f0 = m * g * lr / (lf + lr) + F_down_f
    Fz_r0 = m * g * lf / (lf + lr) + F_down_r

    Fz_f0 = out(Fz_f0, "Fz_f_static")
    Fz_r0 = out(Fz_r0, "Fz_r_static")

    Fz_f = Fz_f0
    Fz_r = Fz_r0

    # ---------------------------------------------
    # 2) QUASI-STATIC LATERAL WEIGHT TRANSFER
    # ---------------------------------------------
    # IMPORTANT:
    #   In a single-track model, weight transfer CANNOT be left/right.
    #   Instead, we can optionally model a small longitudinal
    #   shift of vertical load due to lateral forces acting at CG height:
    #
    #       ΔF = ay * m * h_cg / wheelbase
    #
    #   - Ay > 0 → more load on the outer wheels,
    #     but since we have no left/right, we shift load
    #     slightly from rear to front (approximation often used in
    #     bicycle models for roll effects).
    #
    if settings["vehicle_dynamics"].get("weight_transfer", False):

        # roll-induced moment about CG
        M_roll = m * ay * h_cg

        # distribute front/rear based on stiffness if present
        susp = veh.get("suspension", {})
        kf = susp.get("Kphi_f", None)
        kr = susp.get("Kphi_r", None)

        if kf is not None and kr is not None and (kf + kr) > 0:
            M_f = M_roll * kf / (kf + kr)
            M_r = M_roll * kr / (kf + kr)
        else:
            # fallback: proportion of static load
            denom = Fz_f0 + Fz_r0 + 1e-6
            M_f = M_roll * (Fz_f0 / denom)
            M_r = M_roll * (Fz_r0 / denom)

        # Convert moments into vertical load shifts
        # Since single-track has no track widths, this reduces to:
        #
        # ΔF_front =  M_f / (lf + lr)
        # ΔF_rear  = -ΔF_front
        #
        # (this represents a small longitudinal load transfer effect,
        # not real left/right rolling)
        #
        wheelbase = lf + lr

        dF_f = out(M_f / wheelbase, "dF_f")
        dF_r = out(-dF_f,           "dF_r")   # must conserve total load

        Fz_f = Fz_f0 + dF_f
        Fz_r = Fz_r0 + dF_r

    # ---------------------------------------------
    # Store final loads
    # ---------------------------------------------
    Fz_f = out(Fz_f, "Fz_f")
    Fz_r = out(Fz_r, "Fz_r")

    return {
        "f": Fz_f,
        "r": Fz_r,
        "axle_f": Fz_f,
        "axle_r": Fz_r,
    }
