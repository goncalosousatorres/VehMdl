import casadi as ca
import numpy as np

from core.parameters import load_vehicle_parameters, extract_param_vector
from core.load_settings import load_model_settings
from models.planar.doubletrack.planar_doubletrack import build_planar_doubletrack_model
from max_ay_dt import solve_max_ay
from max_ax_dt import solve_max_ax
from min_ax_dt import solve_min_ax

def solve_max_rho(model, veh, settings, v_ref, ang_ref, z0=None):
    """

    """
    # Extract model data
    x = model['x']
    u = model['u']
    p = model['p']
    x_dot = model["x_dot"]
    p_vals = extract_param_vector(veh, model['p_names'])
    
    # -----------------------
    # State vector
    # -----------------------
    s = 0.0
    vy = ca.MX.sym("vy")
    r = ca.MX.sym("r")
    w_fl = ca.MX.sym("w_fl")        # Unknown
    w_fr = ca.MX.sym("w_fr")        # Unknown
    w_rl = ca.MX.sym("w_rl")        # Unknown
    w_rr = ca.MX.sym("w_rr")        # Unknown

    x_expr = ca.vertcat(
        s,       
        v_ref,       
        vy,     # Unknown     
        r,      # Unknown    
        w_fl,   # Unknown
        w_fr,   # Unknown
        w_rl,   # Unknown
        w_rr    # Unknown
    )

    # -----------------------
    # Input vector
    # -----------------------
    delta = ca.MX.sym("delta")          # Unknown
    r_pedal = ca.MX.sym("r_pedal")      # Unknown

    u_expr = ca.vertcat(
        delta,          # delta
        r_pedal
    )

    # -----------------------
    # Decision variables
    # -----------------------
    z = ca.vertcat(vy, r, w_fl, w_fr, w_rl, w_rr, delta, r_pedal)

    # -----------------------
    # Objective Function: maximize rho
    # -----------------------
    all_vars = model['all_vars']
    ay = all_vars['ay']
    ay = ca.substitute(ay, x, x_expr)
    ay = ca.substitute(ay, u, u_expr)
    ay = ca.substitute(ay, p, p_vals)

    ax = all_vars['ax']
    ax = ca.substitute(ax, x, x_expr)
    ax = ca.substitute(ax, u, u_expr)
    ax = ca.substitute(ax, p, p_vals)

    rho = ax*ax + ay*ay

    J = -rho

    # Auxiliary variables
    # Create kappa variables
    kappa = ca.vertcat(all_vars["kappa_fl"], all_vars["kappa_fr"], all_vars["kappa_rl"], all_vars["kappa_rr"])
    kappa = ca.substitute(kappa, x, x_expr)
    kappa = ca.substitute(kappa, u, u_expr)
    kappa = ca.substitute(kappa, p, p_vals)

    # Create alpha variables
    alpha = ca.vertcat(all_vars["alpha_fl"], all_vars["alpha_fr"], all_vars["alpha_rl"], all_vars["alpha_rr"])
    alpha = ca.substitute(alpha, x, x_expr)
    alpha = ca.substitute(alpha, u, u_expr)
    alpha = ca.substitute(alpha, p, p_vals)

    # Create fx variables
    Fx_wheel = ca.vertcat(all_vars["Fx_fl"], all_vars["Fx_fr"], all_vars["Fx_rl"], all_vars["Fx_rr"])
    Fx_wheel = ca.substitute(Fx_wheel, x, x_expr)
    Fx_wheel = ca.substitute(Fx_wheel, u, u_expr)
    Fx_wheel = ca.substitute(Fx_wheel, p, p_vals)
  
    # Create kappa_dot function (chain rule: d_kappa/dt = d_kappa/dx * dx/dt)
    dkappa_dx = ca.jacobian(kappa, x)
    kappa_dot = dkappa_dx @ x_dot
    kappa_dot = ca.substitute(kappa_dot, x, x_expr)
    kappa_dot = ca.substitute(kappa_dot, u, u_expr)
    kappa_dot = ca.substitute(kappa_dot, p, p_vals)

    #W_dot
    w_dot = ca.vertcat(x_dot[4], x_dot[5], x_dot[6], x_dot[7])
    w_dot = ca.substitute(w_dot, x, x_expr)
    w_dot = ca.substitute(w_dot, u, u_expr)
    w_dot = ca.substitute(w_dot, p, p_vals)

    #Beta
    beta = all_vars['beta']
    beta = ca.substitute(beta, x, x_expr)
    beta = ca.substitute(beta, u, u_expr)
    beta = ca.substitute(beta, p, p_vals)

    #v_dot, vy_dot, r_dot
    v_dot = x_dot[1]
    v_dot = ca.substitute(v_dot, x, x_expr)
    v_dot = ca.substitute(v_dot, u, u_expr)
    v_dot = ca.substitute(v_dot, p, p_vals)

    vy_dot = x_dot[2]
    vy_dot = ca.substitute(vy_dot, x, x_expr)
    vy_dot = ca.substitute(vy_dot, u, u_expr)
    vy_dot = ca.substitute(vy_dot, p, p_vals)

    r_dot = x_dot[3]
    r_dot = ca.substitute(r_dot, x, x_expr)
    r_dot = ca.substitute(r_dot, u, u_expr)
    r_dot = ca.substitute(r_dot, p, p_vals)

    # Create braking torques
    T_brk = ca.vertcat(all_vars["T_brk_fl"], all_vars["T_brk_fr"], all_vars["T_brk_rl"], all_vars["T_brk_rr"])
    T_brk = ca.substitute(T_brk, x, x_expr)
    T_brk = ca.substitute(T_brk, u, u_expr)
    T_brk = ca.substitute(T_brk, p, p_vals)

    # -----------------------
    # Constraints
    # -----------------------
    # initialize
    g   = []
    lbg = []
    ubg = []

    # Equality constraints -> ggv angle
    # direction (parallel)
    g += [ay*ca.sin(ang_ref) - ax*ca.cos(ang_ref)]
    lbg += [0.0]; ubg += [0.0]

    # orientation (pick the correct ray, not the opposite)
    g += [ay*ca.cos(ang_ref) + ax*ca.sin(ang_ref)]
    lbg += [0.0]; ubg += [ca.inf]


    # Equality constraints -> Wheel speed derivative = 0 (constant wheel speed)
    g += [w_dot]
    lbg += [0.0, 0.0, 0.0, 0.0]
    ubg += [0.0, 0.0, 0.0, 0.0]

    # Equality constraints -> yaw rate derivative = 0
    g += [r_dot]
    lbg += [0.0]
    ubg += [0.0]

    # 2) Equality constraints -> Braking distribution
    brake_bias = veh['brakes']['brake_bal']
    g += [T_brk[0] - brake_bias*(T_brk[0] + T_brk[2])]
    lbg += [0.0]
    ubg += [0.0]

    # Equality constraints -> vy derivative = 0
    g += [vy_dot]
    lbg += [0.0]
    ubg += [0.0]

    # Inequality constraints -> Beta
    beta_lim = np.deg2rad(15)
    g += [beta]
    lbg += [-beta_lim]
    ubg += [beta_lim]

    # Inequality constraints -> Beta
    g += [kappa[0], kappa[1], kappa[2], kappa[3]]
    lbg += [-0.15, -0.15, -0.15, -0.15]
    ubg += [0.0, 0.0, 0.15, 0.15]

    # Inequality constraints -> limit slip angle range ( -alpha_max <= alpha <= alpha_max)
    alpha_max = float(settings.get("vehicle_dynamics", {}).get("alpha_max", 15))
    alpha_max = np.deg2rad(alpha_max)

    g += [alpha]
    lbg += [-alpha_max, -alpha_max,-alpha_max, -alpha_max]
    ubg += [ alpha_max,  alpha_max, alpha_max, alpha_max]


    # Convert to CasADi / NumPy format
    g   = ca.vertcat(*g)
    lbg = np.array(lbg, dtype=float)
    ubg = np.array(ubg, dtype=float)

    # -----------------------
    # NLP
    # -----------------------
    nlp = {"x": z, "f": J, "g": g}

    solver = ca.nlpsol("solver", "ipopt", nlp, {
        "ipopt.print_level": 0,
        "ipopt.sb": "yes",
        "ipopt.tol": 1e-5,
        "ipopt.constr_viol_tol": 1e-5,
        "ipopt.max_iter": 600,
        "print_time": False,
    })

    # -----------------------
    # Bounds and initial guess
    # -----------------------

    w0_f = v_ref / veh["tyres"]["front"]["roll_rad"]
    w0_r = v_ref / veh["tyres"]["rear"]["roll_rad"]

    

    # Lower bound for decision variables
    lbx = np.array([
        -np.inf,                        # vy
        0.0,                            # r must be positive
        0.0, 0.0, 0.0, 0.0,             # wheel speeds must be positive
        0.0,                            # delta must be positive
        -1.0                             # pedal in the interval [0, 1]
    ], dtype=float)

    # Upper bound for decision variables
    ubx = np.array([
        np.inf,                         # vy
        np.inf,                         # r must be positive
        np.inf, np.inf, np.inf, np.inf, # wheel speeds must be positive
        np.inf,                         # delta must be positive
        1.0                             # pedal in the interval [0, 1]
    ], dtype=float)

    # -----------------------
    # Initial Guess (external or default)
    # -----------------------
    if z0 is None:
        x0 = np.array([
            0.0,                            # vy
            0.0,                            # r
            w0_f, w0_f, w0_r, w0_r,         # wheel speeds
            0.0,                            # delta
            0.0                             # pedal
        ], dtype=float)
    else:
        x0 = np.asarray(z0, dtype=float)

        if x0.size != z.size()[0]:
            raise ValueError(
                f"Initial guess z0 has wrong size ({x0.size}), "
                f"expected {z.size()[0]}"
            )


    sol = solver(x0=x0, lbx=lbx, ubx=ubx, lbg=lbg, ubg=ubg)

    z_opt = np.array(sol["x"].full()).flatten()
    rho_opt = np.sqrt(-float(sol["f"]))

    # evaluate kappa at optimum (for reporting)
    x_opt = ca.DM([s, v_ref, z_opt[0], z_opt[1], z_opt[2], z_opt[3], z_opt[4], z_opt[5]])
    u_opt = ca.DM([z_opt[6], z_opt[7]])

    return {
        "rho_max": rho_opt,
        "x_opt": x_opt,
        "u_opt": u_opt,
        "p": p_vals,
        "z_opt": z_opt,
    }


if __name__ == "__main__":
    import matplotlib.pyplot as plt
    from mpl_toolkits.mplot3d import Axes3D

    settings = load_model_settings("data/settings/model_settings.yaml")
    veh = load_vehicle_parameters("data/vehicles/my_vehicle.yaml")
    model = build_planar_doubletrack_model(veh, settings)

    # -------------------------------------------------
    # Speed levels
    # -------------------------------------------------
    v_list = [10, 20, 30, 40]   # m/s
    nang = 40
    ang_list = np.linspace(np.deg2rad(90), np.deg2rad(-90), nang)

    # -------------------------------------------------
    # CasADi output functions
    # -------------------------------------------------
    ax_fun = ca.Function(
        "f_ax",
        [model["x"], model["u"], model["p"]],
        [model["all_vars"]["ax"]],
    )
    ay_fun = ca.Function(
        "f_ay",
        [model["x"], model["u"], model["p"]],
        [model["all_vars"]["ay"]],
    )

    # -------------------------------------------------
    # Storage
    # -------------------------------------------------
    GG_data = []   # list of dicts {v, ax, ay}

    # -------------------------------------------------
    # Loop over speeds
    # -------------------------------------------------
    for v_ref in v_list:

        print(f"\n===== Solving GG @ v = {v_ref:.1f} m/s =====")

        ax_list = []
        ay_list = []

        # ---- get pure longitudinal solution for warm start
        res_90 = solve_max_ax(model, veh, settings, v_ref)
        x_opt_90, u_opt_90 = res_90["x_opt"], res_90["u_opt"]

        z_guess = np.array(
            [
                x_opt_90[2], x_opt_90[3],
                x_opt_90[4], x_opt_90[5],
                x_opt_90[6], x_opt_90[7],
                u_opt_90[0], u_opt_90[1],
            ],
            dtype=float,
        ).flatten()

        # ---- angle sweep
        for ang in ang_list:
            res = solve_max_rho(
                model,
                veh,
                settings,
                v_ref,
                ang,
                z0=z_guess,
            )

            ax_val = float(ax_fun(res["x_opt"], res["u_opt"], res["p"]))
            ay_val = float(ay_fun(res["x_opt"], res["u_opt"], res["p"]))

            ax_list.append(ax_val)
            ay_list.append(ay_val)

            z_guess = res["z_opt"]

        ax_half = np.array(ax_list)
        ay_half = np.array(ay_list)

        # ---- mirror
        ax_full = np.concatenate([ax_half,  ax_half[::-1]])
        ay_full = np.concatenate([ay_half, -ay_half[::-1]])

        GG_data.append(
            {
                "v": v_ref,
                "ax": ax_full,
                "ay": ay_full,
            }
        )

    # -------------------------------------------------
    # 3D PLOT
    # -------------------------------------------------
    fig = plt.figure(figsize=(9, 7))
    ax3d = fig.add_subplot(111, projection="3d")

    for gg in GG_data:
        v = gg["v"]
        ax_vals = gg["ax"]
        ay_vals = gg["ay"]
        v_vals = v * np.ones_like(ax_vals)

        ax3d.plot(
            ay_vals,
            ax_vals,
            v_vals,
            lw=2,
            label=f"v = {v:.0f} m/s",
        )

    ax3d.set_xlabel(r"$a_y$ [m/s$^2$]")
    ax3d.set_ylabel(r"$a_x$ [m/s$^2$]")
    ax3d.set_zlabel(r"$v$ [m/s]")

    ax3d.set_title("GG-V Diagram (Quasi-Steady)")
    ax3d.legend()
    ax3d.view_init(elev=25, azim=-135)

    plt.tight_layout()
    plt.show()



    


