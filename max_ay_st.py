import casadi as ca
import numpy as np

from core.parameters import load_vehicle_parameters, extract_param_vector
from core.load_settings import load_model_settings
from models.planar.singletrack.planar_singletrack import build_planar_singletrack_model


# ===================================================================
# 0. Helper: build functions for dynamics and all intermediate vars
# ===================================================================
def build_aux_functions(model):
    """
    Build:
      - f_dyn(x, u, p) -> x_dot
      - f_all(x, u, p) -> vector of all intermediate vars
        plus the list of names (in the same order).
    """
    x_sym = model["x"]
    u_sym = model["u"]
    p_sym = model["p"]
    x_dot_expr = model["x_dot"]

    # Dynamics function
    f_dyn = ca.Function("f_dyn", [x_sym, u_sym, p_sym], [x_dot_expr])

    # All intermediate variables
    all_names = list(model["all_vars"].keys())
    all_exprs = [model["all_vars"][k] for k in all_names]

    f_all = ca.Function(
        "f_all",
        [model["x"], model["u"], model["p"]],
        all_exprs,              # list of MX expressions
        ["x", "u", "p"],
        all_names               # list of names, same length as all_exprs
    )



    return f_dyn, f_all, all_names


# ===================================================================
# 1. Build NLP to maximize lateral acceleration at fixed speed v_ref
# ===================================================================
def make_max_ay_nlp(model, f_dyn, f_all, all_names, v_ref, p_val, settings, scales):

    # ---------------------------------------------------------------
    # Scaled decision variables (order ~ O(1))
    # ---------------------------------------------------------------
    vy_s      = ca.MX.sym("vy_s")
    r_s       = ca.MX.sym("r_s")
    w_f_s     = ca.MX.sym("w_f_s")
    w_r_s     = ca.MX.sym("w_r_s")
    delta_s   = ca.MX.sym("delta_s")
    r_pedal_s = ca.MX.sym("r_pedal_s")

    z_s = ca.vertcat(vy_s, r_s, w_f_s, w_r_s, delta_s, r_pedal_s)

    # ---------------------------------------------------------------
    # Unscale to physical variables
    # ---------------------------------------------------------------
    vy      = scales["vy"]      * vy_s
    r       = scales["r"]       * r_s
    w_f     = scales["w_f"]     * w_f_s
    w_r     = scales["w_r"]     * w_r_s
    delta   = scales["delta"]   * delta_s
    r_pedal = scales["r_pedal"] * r_pedal_s

    # ---------------------------------------------------------------
    # Full state / input vectors
    # ---------------------------------------------------------------
    s = 0.0
    x_vec = ca.vertcat(s, v_ref, vy, r, w_f, w_r)
    u_vec = ca.vertcat(delta, r_pedal)

    # ---------------------------------------------------------------
    # Dynamics constraints
    # ---------------------------------------------------------------
    x_dot = f_dyn(x_vec, u_vec, p_val)

    g_dyn = ca.vertcat(
        x_dot[1],  # v_dot
        x_dot[2],  # vy_dot
        x_dot[3],  # r_dot
        x_dot[4],  # w_f_dot
        x_dot[5],  # w_r_dot
    )

    # ---------------------------------------------------------------
    # Internal variables
    # ---------------------------------------------------------------
    allvars = f_all(x_vec, u_vec, p_val)

    idx_af = all_names.index("alpha_f")
    idx_ar = all_names.index("alpha_r")
    idx_kf = all_names.index("kappa_f")
    idx_kr = all_names.index("kappa_r")

    alpha_f = allvars[idx_af]
    alpha_r = allvars[idx_ar]
    kappa_f = allvars[idx_kf]
    kappa_r = allvars[idx_kr]

    # ---------------------------------------------------------------
    # Slip constraints
    # ---------------------------------------------------------------
    alpha_max = settings["vehicle_dynamics"].get("alpha_max", np.deg2rad(15.0))
    kappa_max = settings["vehicle_dynamics"].get("kappa_max", 0.15)

    g_alpha = ca.vertcat(
        alpha_f - alpha_max,
        -alpha_f - alpha_max,
        alpha_r - alpha_max,
        -alpha_r - alpha_max,
    )

    g_kappa = ca.vertcat(
        kappa_f - kappa_max,
        -kappa_f - kappa_max,
        kappa_r - kappa_max,
        -kappa_r - kappa_max,
    )

    g = ca.vertcat(g_dyn, g_alpha, g_kappa)

    # ---------------------------------------------------------------
    # Objective (still physical!)
    # ---------------------------------------------------------------
    ay = v_ref * r
    J = -ay

    nlp = {"x": z_s, "f": J, "g": g}
    return nlp, ay, (alpha_f, alpha_r, kappa_f, kappa_r)


# ===================================================================
# 2. Wrapper to easily solve max lateral acceleration at fixed speed
# ===================================================================
def solve_max_ay(model, f_dyn, f_all, all_names, settings, veh, v_ref):

    p_val = extract_param_vector(veh, model["p_names"])

    scales = decision_variable_scales(v_ref, veh, settings)

    nlp, ay_sym, extra_syms = make_max_ay_nlp(
        model, f_dyn, f_all, all_names, v_ref, p_val, settings, scales
    )
    alpha_f_sym, alpha_r_sym, kappa_f_sym, kappa_r_sym = extra_syms

    # IPOPT settings
    solver = ca.nlpsol("solver", "ipopt", nlp, {
        "ipopt.print_level": 0,
        "ipopt.sb": "yes",
        "print_time": False,
    })

    # Variable bounds: vy, r, w_f, w_r, delta, r_pedal
    roll_rad_f = veh['tyres']['front']['roll_rad']
    roll_rad_r = veh['tyres']['rear']['roll_rad']

    delta_max = settings["vehicle_dynamics"].get("delta_max", np.deg2rad(30.0))
    beta_max  = settings["vehicle_dynamics"].get("beta_max",  np.deg2rad(15.0))

    

    # Physical bounds (unchanged)
    lb_phys = np.array([
        -v_ref * np.tan(beta_max),   # vy
        1e-6,                        # r
        0.0,                         # w_f
        0.0,                         # w_r
        0.0,                         # delta
        -1.0,                        # r_pedal
    ])

    ub_phys = np.array([
        +v_ref * np.tan(beta_max),   # vy
        3.0,                         # r
        v_ref / roll_rad_f * 1.5,    # w_f
        v_ref / roll_rad_r * 1.5,    # w_r
        delta_max,                   # delta
        +1.0,                        # r_pedal
    ])

    S = np.array([
        scales["vy"],
        scales["r"],
        scales["w_f"],
        scales["w_r"],
        scales["delta"],
        scales["r_pedal"],
    ])

    lbx = lb_phys / S
    ubx = ub_phys / S

    # Constraint bounds
    n_dyn   = 5   # v_dot, vy_dot, r_dot, w_f_dot, w_r_dot
    n_alpha = 4   # alpha constraints
    n_kappa = 4   # kappa constraints

    lbg = [0.0] * n_dyn + [-ca.inf] * (n_alpha + n_kappa)
    ubg = [0.0] * n_dyn + [0.0]     * (n_alpha + n_kappa)

    # Initial guess (physical → scaled)
    z0_phys = np.array([
        0.0,
        0.0,
        v_ref / roll_rad_f,
        v_ref / roll_rad_r,
        0.00,
        0.0,
    ])
    

    z0 = z0_phys / S

    sol = solver(
        x0=z0,
        lbx=lbx,
        ubx=ubx,
        lbg=lbg,
        ubg=ubg,
    )

    z_s_opt = sol["x"].full().flatten()
    z_opt = z_s_opt * S

    vy_opt, r_opt, w_f_opt, w_r_opt, delta_opt, r_p_opt = z_opt

    ay_opt = float(v_ref * r_opt)

    # Recompute internal variables at the optimum to get alpha/kappa values
    x_vec_opt = ca.vertcat(0.0, v_ref, vy_opt, r_opt, w_f_opt, w_r_opt)
    u_vec_opt = ca.vertcat(delta_opt, r_p_opt)

    # Need numeric p_val as a DM
    p_dm = ca.DM(p_val)

    # We can either:
    #  - re-evaluate f_all and index, or
    #  - evaluate the symbolic expressions alpha_f_sym, etc. directly
    allvars_opt = ca.vertcat(*f_all(x_vec_opt, u_vec_opt, p_val))
    allvars_opt = np.array(allvars_opt.full()).flatten()


    idx_af = all_names.index("alpha_f")
    idx_ar = all_names.index("alpha_r")
    idx_kf = all_names.index("kappa_f")
    idx_kr = all_names.index("kappa_r")

    alpha_f_val = float(allvars_opt[idx_af])
    alpha_r_val = float(allvars_opt[idx_ar])
    kappa_f_val = float(allvars_opt[idx_kf])
    kappa_r_val = float(allvars_opt[idx_kr])

    return {
        "v_ref": v_ref,
        "ay_max": ay_opt,
        "vy": vy_opt,
        "r": r_opt,
        "w_f": w_f_opt,
        "w_r": w_r_opt,
        "delta": delta_opt,
        "r_pedal": r_p_opt,
        "alpha_f": alpha_f_val,
        "alpha_r": alpha_r_val,
        "kappa_f": kappa_f_val,
        "kappa_r": kappa_r_val,
    }

def decision_variable_scales(v_ref, veh, settings):
    roll_rad_f = veh['tyres']['front']['roll_rad']
    roll_rad_r = veh['tyres']['rear']['roll_rad']

    return {
        "vy":       10,                  # m/s
        "r":        1,                 # rad/s (≈ curvature 1/20 m)
        "w_f":      300,           # rad/s
        "w_r":      300,           # rad/s
        "delta":    1,                          # rad
        "r_pedal":  1.0,                          # [-1,1]
    }


# ===================================================================
# 3. EXAMPLE: compute max lateral acceleration sweep
# ===================================================================
if __name__ == "__main__":

    settings = load_model_settings("data/settings/model_settings.yaml")
    veh = load_vehicle_parameters("data/vehicles/my_vehicle.yaml")
    model = build_planar_singletrack_model(veh, settings)

    # Build helper functions
    f_dyn, f_all, all_names = build_aux_functions(model)

    speeds = [20, 25, 30, 35, 40, 45, 50, 80]  # m/s
    results = []

    for v_ref in speeds:
        res = solve_max_ay(model, f_dyn, f_all, all_names, settings, veh, v_ref)
        results.append(res)

        print(f"v={v_ref:>4.1f} m/s → ay_max = {res['ay_max']:.3f} m/s², delta={res['delta']:.4f}")
        print(
            f"vy={res['vy']:>5.2f} m/s ; r={res['r']:.3f} ; "
            f"w_f={res['w_f']:.3f} ; w_r={res['w_r']:.3f} ; r_p={res['r_pedal']:.3f}"
        )
        print(
            f"alpha_f={np.rad2deg(res['alpha_f']):.2f}° ; "
            f"alpha_r={np.rad2deg(res['alpha_r']):.2f}° ; "
            f"kappa_f={res['kappa_f']:.3f} ; kappa_r={res['kappa_r']:.3f}"
        )

    # Optional plot
    try:
        import matplotlib.pyplot as plt
        plt.figure()
        plt.plot(speeds, [r["ay_max"] for r in results], marker="o")
        plt.xlabel("Speed [m/s]")
        plt.ylabel("Max lateral acceleration [m/s²]")
        plt.grid(True)
        plt.show()
    except Exception:
        pass
