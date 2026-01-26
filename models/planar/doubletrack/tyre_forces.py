import casadi as ca

def compute_tyre_forces(kappa_i, alpha_i, Fz_i, veh, settings, delta, out):
    """
    Compute tyre forces for each wheel, in BOTH:
      - wheel coordinate frame: Fx, Fy
      - body frame: Fx_b, Fy_b

    Additionally computes instantaneous tyre stiffnesses:
      - Ck = dFx/dkappa
      - Ca = dFy/dalpha

    Inputs:
        kappa_i: dict { "fl": κ_fl, ... }
        alpha_i: dict { "fl": α_fl, ... }
        Fz_i:    dict { "fl": Fz_fl, ... }
    """

    tyre_model = settings["tyre_model"]["model"]
    combined   = settings["tyre_model"].get("combined_slip", False)

    # ------------------------------------------------------------
    # Local helper: forces + stiffness for one wheel
    # ------------------------------------------------------------
    def tyre_force_and_stiffness(name, axle):
        κ  = kappa_i[name]
        α  = alpha_i[name]
        Fz = Fz_i[name]
        tyre_params = veh["tyres"][axle]

        if tyre_model == "MF52":
            if combined:
                from models.tyres.mf52 import mf52_combined
                Fx, Fy = mf52_combined(tyre_params["tir"], κ, α, Fz)
            else:
                from models.tyres.mf52 import mf52_pure
                Fx, Fy = mf52_pure(tyre_params["tir"], κ, α, Fz)

        elif tyre_model == "simple_pac":
            from models.tyres.simple_pac import simple_pacejka
            Fx, Fy = simple_pacejka(tyre_params, κ, α, Fz, combined)

        elif tyre_model == "linear":
            Kx = tyre_params["K_x0"]
            Ky = tyre_params["K_y0"]
            from models.tyres.linear import linear_tyre_forces
            Fx, Fy = linear_tyre_forces(κ, α, Fz, Kx, Ky)


        Fx_o = out(Fx, f"Fx_{name}")
        Fy_o = out(Fy, f"Fy_{name}")
        Ck_o = 0
        Ca_o = 0

        return Fx_o, Fy_o, Ck_o, Ca_o

    # ------------------------------------------------------------
    # Wheel forces + stiffness (wheel frame)
    # ------------------------------------------------------------
    Fx_fl, Fy_fl, Ck_fl, Ca_fl = tyre_force_and_stiffness("fl", "front")
    Fx_fr, Fy_fr, Ck_fr, Ca_fr = tyre_force_and_stiffness("fr", "front")
    Fx_rl, Fy_rl, Ck_rl, Ca_rl = tyre_force_and_stiffness("rl", "rear")
    Fx_rr, Fy_rr, Ck_rr, Ca_rr = tyre_force_and_stiffness("rr", "rear")

    # ------------------------------------------------------------
    # Rotate front wheels into body frame
    # ------------------------------------------------------------
    c = ca.cos(delta)
    s = ca.sin(delta)

    Fx_fl_b = out(Fx_fl * c - Fy_fl * s, "Fx_fl_b")
    Fy_fl_b = out(Fx_fl * s + Fy_fl * c, "Fy_fl_b")

    Fx_fr_b = out(Fx_fr * c - Fy_fr * s, "Fx_fr_b")
    Fy_fr_b = out(Fx_fr * s + Fy_fr * c, "Fy_fr_b")

    # Rear wheels (no steering)
    Fx_rl_b = out(Fx_rl, "Fx_rl_b")
    Fy_rl_b = out(Fy_rl, "Fy_rl_b")

    Fx_rr_b = out(Fx_rr, "Fx_rr_b")
    Fy_rr_b = out(Fy_rr, "Fy_rr_b")

    # ------------------------------------------------------------
    # Pack dictionaries
    # ------------------------------------------------------------
    Fx_wheel = {"fl": Fx_fl, "fr": Fx_fr, "rl": Fx_rl, "rr": Fx_rr}
    Fy_wheel = {"fl": Fy_fl, "fr": Fy_fr, "rl": Fy_rl, "rr": Fy_rr}

    Fx_body  = {"fl": Fx_fl_b, "fr": Fx_fr_b, "rl": Fx_rl_b, "rr": Fx_rr_b}
    Fy_body  = {"fl": Fy_fl_b, "fr": Fy_fr_b, "rl": Fy_rl_b, "rr": Fy_rr_b}

    # Instantaneous stiffness (wheel frame)
    Ck = {"fl": Ck_fl, "fr": Ck_fr, "rl": Ck_rl, "rr": Ck_rr}
    Ca = {"fl": Ca_fl, "fr": Ca_fr, "rl": Ca_rl, "rr": Ca_rr}

    return Fx_wheel, Fy_wheel, Fx_body, Fy_body
