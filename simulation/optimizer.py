import casadi as ca
import numpy as np

def maximize_ay_at_speed(model, params, v_target):
    """
    Maximize lateral acceleration at a given speed using a quasi-steady cornering
    assumption.

    Inputs
    ------
    model : dict
        Vehicle model dict with keys ["x", "u", "p", "x_dot", "all_vars"].
    params : array-like
        Parameter vector matching model["p"].
    v_target : float
        Target speed [m/s].

    Returns
    -------
    result : dict
        {
            "x": optimal state vector,
            "u": optimal input vector,
            "ay_max": maximum lateral acceleration [m/s^2],
            "x_names": list of state names,
            "u_names": list of input names,
        }
    """

    # -----------------------------
    # Unpack model symbols
    # -----------------------------
    x_sym = model["x"]
    u_sym = model["u"]
    p_sym = model["p"]
    xdot_sym = model["x_dot"]
    all_vars = model["all_vars"]

    n_x = int(x_sym.shape[0])
    n_u = int(u_sym.shape[0])

    x_names = [str(x_sym[i]) for i in range(n_x)]
    u_names = [str(u_sym[i]) for i in range(n_u)]

    x_index = {name: i for i, name in enumerate(x_names)}
    u_index = {name: i for i, name in enumerate(u_names)}

    # Basic checks
    for needed in ["s", "v", "vy", "r", "w_fl", "w_fr", "w_rl", "w_rr"]:
        if needed not in x_index:
            raise KeyError(f"State '{needed}' not found in model.x")

    for needed in ["delta", "r_pedal"]:
        if needed not in u_index:
            raise KeyError(f"Input '{needed}' not found in model.u")

    if "ay" not in all_vars:
        raise KeyError("Model all_vars does not contain 'ay'.")

    # -----------------------------
    # Decision variables
    # -----------------------------
    X = ca.MX.sym("X", n_x)  # all states
    U = ca.MX.sym("U", n_u)  # all inputs

    # Dynamics and ay
    f_dyn = ca.Function("f_dyn", [x_sym, u_sym, p_sym], [xdot_sym])
    xdot = f_dyn(X, U, params)

    ay_fun = ca.Function("ay_fun", [x_sym, u_sym, p_sym], [all_vars["ay"]])
    ay_expr = ay_fun(X, U, params)

    #beta
    beta_fun = ca.Function("beta_fun", [x_sym, u_sym, p_sym], [all_vars["beta"]])
    beta_expr = beta_fun(X, U, params)

    # -----------------------------
    # Constraints
    # -----------------------------
    g_list = []

    # 1) Quasi-steady: lateral & yaw equilibrium + wheel spin equilibrium
    steady_states = ["vy", "r", "w_fl", "w_fr", "w_rl", "w_rr"]
    for name in steady_states:
        g_list.append(xdot[x_index[name]])

    # 2) Fix speed to v_target
    g_list.append(X[x_index["v"]] - v_target)

    # -----------------------------
    # Constraints (SLIP ADDITION)
    # -----------------------------
    # ... [previous equality constraints for steady_states, v_target, and r_pedal] ...

    # Store the number of EQUALITY constraints
    n_eq = len(g_list) 

    # 1) Body-slip angle INEQUALITY constraint
    beta_expr = beta_fun(X, U, params)
    g_list.append(beta_expr) 

    # 2) Longitudinal Slip INEQUALITY constraints
    # Define a maximum allowable slip (e.g., 10% or 0.1 is standard for "pure" rolling)
    kappa_max = 0.1 
    kappa_names = ["kappa_fl", "kappa_fr", "kappa_rl", "kappa_rr"]

    for k_name in kappa_names:
        k_fun = ca.Function(f"{k_name}_fun", [x_sym, u_sym, p_sym], [all_vars[k_name]])
        g_list.append(k_fun(X, U, params))

    g = ca.vertcat(*g_list)

    # --- Bounds for Constraints (g) ---
    # Equality bounds (0.0)
    lbg = ca.vertcat(ca.DM.zeros(n_eq))
    ubg = ca.vertcat(ca.DM.zeros(n_eq))

    # Beta bounds
    lbg = ca.vertcat(lbg, -np.deg2rad(8.0))
    ubg = ca.vertcat(ubg, np.deg2rad(8.0))

    # Kappa bounds (limit slip for all 4 wheels)
    for _ in kappa_names:
        lbg = ca.vertcat(lbg, -kappa_max)
        ubg = ca.vertcat(ubg, kappa_max)

    # -----------------------------
    # Objective: maximize ay -> minimize -ay
    # -----------------------------
    J = -ay_expr

    # -----------------------------
    # NLP definition
    # -----------------------------
    z = ca.vertcat(X, U)
    n_z = n_x + n_u

    nlp = {"x": z, "f": J, "g": g}

    # -----------------------------
    # Bounds on variables
    # -----------------------------
    lbz = -ca.inf * ca.DM.ones(n_z)
    ubz =  ca.inf * ca.DM.ones(n_z)

    for name in ["w_fl", "w_fr", "w_rl", "w_rr"]:
        lbz[x_index[name]] = 0
        ubz[x_index[name]] = v_target / 0.3 * 2

    # Steering bounds: left corner only, 0..15 deg
    delta_max_rad = np.deg2rad(15.0)
    i_delta = n_x + u_index["delta"]
    lbz[i_delta] = 0.0
    ubz[i_delta] = delta_max_rad

    # OPTIONAL: enforce r >= 0 for left-hand corner (if your sign convention matches)
    # Comment out if your yaw-rate sign is opposite.
    i_r = x_index["r"]
    lbz[i_r] = 0  # left turn
    ubz[i_r] =  ca.inf 

    # Throttle is constrained via equality, so we don't need explicit bounds,
    # but it's safe to keep it in physical range [0, 1].
    i_rp = n_x + u_index["r_pedal"]
    lbz[i_rp] = 0.0
    ubz[i_rp] = 1.0  # strictly fixed to zero

    # -----------------------------
    # Initial guess
    # -----------------------------
    z0 = np.zeros(n_z)

    # Speed
    z0[x_index["v"]] = v_target

    # Rough guess for wheel speeds (generic wheel radius ~0.3 m)
    R_guess = 0.3
    for name in ["w_fl", "w_fr", "w_rl", "w_rr"]:
        z0[x_index[name]] = v_target / R_guess

    # Small initial steering
    z0[i_delta] = np.deg2rad(5.0)

    # -----------------------------
    # Solver options (internal only)
    # -----------------------------
    opts = {
        "ipopt.print_level": 0,
        "ipopt.max_iter": 300,
        "ipopt.tol": 1e-2,
        "ipopt.acceptable_tol": 1e-2,
        "ipopt.acceptable_constr_viol_tol": 1e-3,
        "print_time": 0,
    }

    solver = ca.nlpsol("solver", "ipopt", nlp, opts)

    sol = solver(
        x0=z0,
        lbx=lbz,
        ubx=ubz,
        lbg=lbg,
        ubg=ubg,
    )


    z_opt = np.array(sol["x"]).flatten()
    X_opt = z_opt[:n_x]
    U_opt = z_opt[n_x:]

    ay_opt = float(ay_fun(X_opt, U_opt, params))

    return {
        "x": X_opt,
        "u": U_opt,
        "ay_max": ay_opt,
        "x_names": x_names,
        "u_names": u_names,
    }
