import casadi as ca
import numpy as np

from core.parameters import load_vehicle_parameters, extract_param_vector
from core.load_settings import load_model_settings

# Adjust this import to match your project structure if needed
from models.planar.doubletrack.planar_doubletrack import build_planar_doubletrack_model


# ===================================================================
# 0. Helper: build functions for dynamics and all intermediate vars
# ===================================================================
def build_aux_functions(model):
    """
    Build:
      - f_dyn(x, u, p) -> x_dot
      - f_all(x, u, p) -> tuple of all intermediate vars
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

    # f_all returns one output per element in all_exprs (tuple-like)
    f_all = ca.Function(
        "f_all",
        [x_sym, u_sym, p_sym],
        all_exprs,
        ["x", "u", "p"],
        all_names,
    )

    return f_dyn, f_all, all_names


# ===================================================================
# 1. Build NLP to maximize lateral acceleration at fixed speed v_ref
# ===================================================================
def make_max_ay_nlp(model, f_dyn, f_all, all_names, v_ref, p_val, settings, scales):

    # ---------------------------------------------------------------
    # Scaled decision variables (solver space)
    # ---------------------------------------------------------------
    vy_s      = ca.MX.sym("vy_s")
    r_s       = ca.MX.sym("r_s")
    w_fl_s    = ca.MX.sym("w_fl_s")
    w_fr_s    = ca.MX.sym("w_fr_s")
    w_rl_s    = ca.MX.sym("w_rl_s")
    w_rr_s    = ca.MX.sym("w_rr_s")
    delta_s   = ca.MX.sym("delta_s")
    r_pedal_s = ca.MX.sym("r_pedal_s")

    z_s = ca.vertcat(
        vy_s, r_s,
        w_fl_s, w_fr_s, w_rl_s, w_rr_s,
        delta_s, r_pedal_s
    )

    # ---------------------------------------------------------------
    # Unscale to physical variables
    # ---------------------------------------------------------------
    vy      = scales["vy"]      * vy_s
    r       = scales["r"]       * r_s
    w_fl    = scales["w_fl"]    * w_fl_s
    w_fr    = scales["w_fr"]    * w_fr_s
    w_rl    = scales["w_rl"]    * w_rl_s
    w_rr    = scales["w_rr"]    * w_rr_s
    delta   = scales["delta"]   * delta_s
    r_pedal = scales["r_pedal"] * r_pedal_s

    # ---------------------------------------------------------------
    # State & input vectors
    # ---------------------------------------------------------------
    s = 0.0
    x_vec = ca.vertcat(
        s, v_ref, vy, r,
        w_fl, w_fr, w_rl, w_rr
    )
    u_vec = ca.vertcat(delta, r_pedal)

    p_dm = ca.DM(p_val)

    # ---------------------------------------------------------------
    # Dynamics constraints
    # ---------------------------------------------------------------
    x_dot = f_dyn(x_vec, u_vec, p_dm)

    g_dyn = ca.vertcat(
        x_dot[1],  # v_dot
        x_dot[2],  # vy_dot
        x_dot[3],  # r_dot
        x_dot[4],  # w_fl_dot
        x_dot[5],  # w_fr_dot
        x_dot[6],  # w_rl_dot
        x_dot[7],  # w_rr_dot
    )

    # ---------------------------------------------------------------
    # Internal variables
    # ---------------------------------------------------------------
    allvars_tuple = f_all(x_vec, u_vec, p_dm)
    name_to_expr = {name: allvars_tuple[i] for i, name in enumerate(all_names)}

    try:
        alpha_fl = name_to_expr["alpha_fl"]
        alpha_fr = name_to_expr["alpha_fr"]
        alpha_rl = name_to_expr["alpha_rl"]
        alpha_rr = name_to_expr["alpha_rr"]

        kappa_fl = name_to_expr["kappa_fl"]
        kappa_fr = name_to_expr["kappa_fr"]
        kappa_rl = name_to_expr["kappa_rl"]
        kappa_rr = name_to_expr["kappa_rr"]
    except KeyError as e:
        raise RuntimeError(f"Missing expected variable in model['all_vars']: {e}")

    # ---------------------------------------------------------------
    # Slip constraints
    # ---------------------------------------------------------------
    alpha_max = settings["vehicle_dynamics"].get("alpha_max", np.deg2rad(15.0))
    kappa_max = settings["vehicle_dynamics"].get("kappa_max", 0.15)

    g_alpha = ca.vertcat(
        alpha_fl - alpha_max, -alpha_fl - alpha_max,
        alpha_fr - alpha_max, -alpha_fr - alpha_max,
        alpha_rl - alpha_max, -alpha_rl - alpha_max,
        alpha_rr - alpha_max, -alpha_rr - alpha_max,
    )

    g_kappa = ca.vertcat(
        kappa_fl - kappa_max, -kappa_fl - kappa_max,
        kappa_fr - kappa_max, -kappa_fr - kappa_max,
        kappa_rl - kappa_max, -kappa_rl - kappa_max,
        kappa_rr - kappa_max, -kappa_rr - kappa_max,
    )

    g = ca.vertcat(g_dyn, g_alpha, g_kappa)

    # ---------------------------------------------------------------
    # Objective (physical)
    # ---------------------------------------------------------------
    ay = v_ref * r
    J = -r   # equivalent to -ay / v_ref

    nlp = {"x": z_s, "f": J, "g": g}

    return nlp, ay


# ===================================================================
# 2. Solve max lateral acceleration at fixed speed (double track)
# ===================================================================
def solve_max_ay_doubletrack(model, f_dyn, f_all, all_names, settings, veh, v_ref):

    p_val = extract_param_vector(veh, model["p_names"])
    scales = decision_variable_scales_doubletrack(v_ref, veh, settings)

    nlp, ay_sym = make_max_ay_nlp(
        model, f_dyn, f_all, all_names,
        v_ref, p_val, settings, scales
    )

    solver = ca.nlpsol("solver", "ipopt", nlp, {
        "ipopt.print_level": 0,
        "ipopt.sb": "yes",
        "ipopt.tol": 1e-3,
        "ipopt.constr_viol_tol": 1e-3,
        "print_time": False,
    })

    roll_rad_f = veh['tyres']['front']['roll_rad']
    roll_rad_r = veh['tyres']['rear']['roll_rad']

    delta_max = settings["vehicle_dynamics"].get("delta_max", np.deg2rad(30.0))
    beta_max  = settings["vehicle_dynamics"].get("beta_max",  np.deg2rad(6.0))

    # ---------------------------------------------------------------
    # Physical bounds
    # ---------------------------------------------------------------
    lb_phys = np.array([
        -v_ref * np.tan(beta_max),
        1e-6,
        0.0, 0.0, 0.0, 0.0,
        0.0,
        -1.0,
    ])

    ub_phys = np.array([
        +v_ref * np.tan(beta_max),
        3.0,
        v_ref / roll_rad_f * 1.5,
        v_ref / roll_rad_f * 1.5,
        v_ref / roll_rad_r * 1.5,
        v_ref / roll_rad_r * 1.5,
        delta_max,
        +1.0,
    ])

    S = np.array([
        scales["vy"],
        scales["r"],
        scales["w_fl"],
        scales["w_fr"],
        scales["w_rl"],
        scales["w_rr"],
        scales["delta"],
        scales["r_pedal"],
    ])

    lbx = lb_phys / S
    ubx = ub_phys / S

    # ---------------------------------------------------------------
    # Constraint bounds
    # ---------------------------------------------------------------
    n_dyn   = 7
    n_alpha = 8
    n_kappa = 8

    lbg = [0.0] * n_dyn + [-ca.inf] * (n_alpha + n_kappa)
    ubg = [0.0] * n_dyn + [0.0]     * (n_alpha + n_kappa)

    # ---------------------------------------------------------------
    # Initial guess (physical → scaled)
    # ---------------------------------------------------------------
    z0_phys = np.array([
        0.0,
        0.0,
        v_ref / roll_rad_f,
        v_ref / roll_rad_f,
        v_ref / roll_rad_r,
        v_ref / roll_rad_r,
        0.0,
        0.0,
    ])

    z0 = z0_phys / S

    sol = solver(x0=z0, lbx=lbx, ubx=ubx, lbg=lbg, ubg=ubg)

    z_s_opt = sol["x"].full().flatten()
    z_opt = z_s_opt * S

    # ---------------------------------------------------------------
    # Evaluate internal variables at optimum
    # ---------------------------------------------------------------
    x_vec_opt = ca.vertcat(
        0.0, v_ref, vy_opt, r_opt,
        w_fl_opt, w_fr_opt, w_rl_opt, w_rr_opt
    )
    u_vec_opt = ca.vertcat(delta_opt, r_p_opt)
    p_dm = ca.DM(p_val)

    allvars_tuple = f_all(x_vec_opt, u_vec_opt, p_dm)
    allvars_vec = ca.vertcat(*allvars_tuple)
    allvars_np = np.array(allvars_vec.full()).flatten()

    # Indexes for debugging / logging
    idx = {name: i for i, name in enumerate(all_names)}

    alpha_fl_val = allvars_np[idx["alpha_fl"]]
    alpha_fr_val = allvars_np[idx["alpha_fr"]]
    alpha_rl_val = allvars_np[idx["alpha_rl"]]
    alpha_rr_val = allvars_np[idx["alpha_rr"]]

    kappa_fl_val = allvars_np[idx["kappa_fl"]]
    kappa_fr_val = allvars_np[idx["kappa_fr"]]
    kappa_rl_val = allvars_np[idx["kappa_rl"]]
    kappa_rr_val = allvars_np[idx["kappa_rr"]]

    return {
        "v_ref": v_ref,
        "ay_max": ay_opt,
        "vy": vy_opt,
        "r": r_opt,
        "w_fl": w_fl_opt,
        "w_fr": w_fr_opt,
        "w_rl": w_rl_opt,
        "w_rr": w_rr_opt,
        "delta": delta_opt,
        "r_pedal": r_p_opt,
        "alpha_fl": alpha_fl_val,
        "alpha_fr": alpha_fr_val,
        "alpha_rl": alpha_rl_val,
        "alpha_rr": alpha_rr_val,
        "kappa_fl": kappa_fl_val,
        "kappa_fr": kappa_fr_val,
        "kappa_rl": kappa_rl_val,
        "kappa_rr": kappa_rr_val,
    }

def decision_variable_scales_doubletrack(v_ref, veh, settings):
    roll_rad_f = veh['tyres']['front']['roll_rad']
    roll_rad_r = veh['tyres']['rear']['roll_rad']

    return {
        "vy":      10,            # m/s
        "r":       1,            # rad/s
        "w_fl":    300,          # rad/s
        "w_fr":    300,
        "w_rl":    300,
        "w_rr":    300,
        "delta":   1.0,                     # rad
        "r_pedal": 1.0,                     # [-1, 1]
    }


# ===================================================================
# 3. EXAMPLE: compute max lateral acceleration sweep (double track)
# ===================================================================
if __name__ == "__main__":

    settings = load_model_settings("data/settings/model_settings.yaml")
    veh = load_vehicle_parameters("data/vehicles/my_vehicle.yaml")

    # Adjust builder if your actual path/signature differs
    model = build_planar_doubletrack_model(veh, settings)

    # Build helper functions
    f_dyn, f_all, all_names = build_aux_functions(model)

    speeds = [30]  # m/s
    #speeds = [20, 25]
    results = []

    for v_ref in speeds:
        res = solve_max_ay_doubletrack(model, f_dyn, f_all, all_names, settings, veh, v_ref)
        results.append(res)

        print(f"v={v_ref:>4.1f} m/s → ay_max = {res['ay_max']:.3f} m/s², delta={res['delta']:.4f}")
        print(
            f"vy={res['vy']:>5.2f} m/s ; r={res['r']:.4f} ; "
            f"w_fl={res['w_fl']:.3f} ; w_fr={res['w_fr']:.3f} ; "
            f"w_rl={res['w_rl']:.3f} ; w_rr={res['w_rr']:.3f} ; r_p={res['r_pedal']:.3f}"
        )
        print(
            f"alpha_fl={np.rad2deg(res['alpha_fl']):.2f}° ; "
            f"alpha_fr={np.rad2deg(res['alpha_fr']):.2f}° ; "
            f"alpha_rl={np.rad2deg(res['alpha_rl']):.2f}° ; "
            f"alpha_rr={np.rad2deg(res['alpha_rr']):.2f}°"
        )
        print(
            f"kappa_fl={res['kappa_fl']:.3f} ; "
            f"kappa_fr={res['kappa_fr']:.3f} ; "
            f"kappa_rl={res['kappa_rl']:.3f} ; "
            f"kappa_rr={res['kappa_rr']:.3f}"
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
