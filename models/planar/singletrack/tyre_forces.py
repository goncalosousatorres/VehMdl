import casadi as ca

def compute_tyre_forces(kappa_i, alpha_i, Fz_i, veh, settings, delta, out):
    """
    Compute tyre forces for SINGLE-TRACK model.

    Additionally computes instantaneous tyre stiffnesses:
        Ck = dFx/dkappa
        Ca = dFy/dalpha

    Outputs:
        Fx_wheel, Fy_wheel
        Fx_body,  Fy_body
        Ck, Ca    (per axle)
    """

    tyre_model = settings["tyre_model"]["model"]
    combined   = settings["tyre_model"].get("combined_slip", False)

    # ------------------------------------------------------------------
    # 1. Helper: compute forces AND stiffness for one axle
    # ------------------------------------------------------------------
    def tyre_force_and_stiffness(kappa, alpha, Fz, tyre_params, name):
        # --- Tyre forces ------------------------------------------------
        if tyre_model == "MF52":
            if combined:
                from models.tyres.mf52 import mf52_combined
                Fx, Fy = mf52_combined(tyre_params["tir"], kappa, alpha, Fz)
            else:
                from models.tyres.mf52 import mf52_pure
                Fx, Fy = mf52_pure(tyre_params["tir"], kappa, alpha, Fz)

        elif tyre_model == "simple_pac":
            from models.tyres.simple_pac import simple_pacejka
            Fx, Fy = simple_pacejka(tyre_params, kappa, alpha, Fz, combined)

        elif tyre_model == "linear":
            Kx = tyre_params["K_x0"]
            Ky = tyre_params["K_y0"]
            from models.tyres.linear import linear_tyre_forces
            Fx, Fy = linear_tyre_forces(kappa, alpha, Fz, Kx, Ky)

        # --- Instantaneous stiffness -----------------------------------
        # Tangent stiffness at the current operating point
        #Ck = ca.jacobian(Fx, kappa)   # dFx/dkappa
        #Ca = ca.jacobian(Fy, alpha)   # dFy/dalpha

        # Register outputs
        Fx_o = out(Fx, f"Fx_{name}")
        Fy_o = out(Fy, f"Fy_{name}")

        Ck_o = 0 # out(Ck, f"Ck_{name}")  # longitudinal stiffness
        Ca_o = 0 # out(Ca, f"Ca_{name}")  # cornering stiffness

        return Fx_o, Fy_o, Ck_o, Ca_o

    # ------------------------------------------------------------------
    # 2. FRONT TYRE (steered)
    # ------------------------------------------------------------------
    κf  = kappa_i["f"]
    αf  = alpha_i["f"]
    Fzf = Fz_i["f"]
    front_params = veh["tyres"]["front"]

    Fx_f, Fy_f, Ck_f, Ca_f = tyre_force_and_stiffness(
        κf, αf, Fzf, front_params, "f"
    )

    # Rotate front forces into body frame
    c = ca.cos(delta)
    s = ca.sin(delta)

    Fx_f_b = out(Fx_f * c - Fy_f * s, "Fx_f_b")
    Fy_f_b = out(Fx_f * s + Fy_f * c, "Fy_f_b")

    # ------------------------------------------------------------------
    # 3. REAR TYRE (not steered)
    # ------------------------------------------------------------------
    κr  = kappa_i["r"]
    αr  = alpha_i["r"]
    Fzr = Fz_i["r"]
    rear_params = veh["tyres"]["rear"]

    Fx_r, Fy_r, Ck_r, Ca_r = tyre_force_and_stiffness(
        κr, αr, Fzr, rear_params, "r"
    )

    Fx_r_b = out(Fx_r, "Fx_r_b")
    Fy_r_b = out(Fy_r, "Fy_r_b")

    # ------------------------------------------------------------------
    # 4. Pack dictionaries
    # ------------------------------------------------------------------
    Fx_wheel = {"f": Fx_f, "r": Fx_r}
    Fy_wheel = {"f": Fy_f, "r": Fy_r}

    Fx_body  = {"f": Fx_f_b, "r": Fx_r_b}
    Fy_body  = {"f": Fy_f_b, "r": Fy_r_b}

    # Instantaneous stiffness (wheel frame)
    Ck = {"f": Ck_f, "r": Ck_r}   # dFx/dkappa
    Ca = {"f": Ca_f, "r": Ca_r}   # dFy/dalpha

    return Fx_wheel, Fy_wheel, Fx_body, Fy_body
