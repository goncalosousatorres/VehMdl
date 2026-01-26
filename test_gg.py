import casadi as ca
import numpy as np

from core.parameters import load_vehicle_parameters, extract_param_vector
from core.load_settings import load_model_settings
from models.planar.doubletrack.planar_doubletrack import build_planar_doubletrack_model
from max_ay_dt import solve_max_ay
from max_ax_dt import solve_max_ax
from min_ax_dt import solve_min_ax

def solve_max_rho(model, veh, settings, v_ref, ang_ref, z0=None, ubx_phys=None, lbx_phys=None):

    # Extract model data
    x = model['x']
    u = model['u']
    p = model['p']
    x_dot = model["x_dot"]
    p_vals = extract_param_vector(veh, model['p_names'])

    # Scaling vector
    S = {
        'vy': 10,         # vy 
        'r': 1.0,        # r
        'w_fl': 300,        # w_fl
        'w_fr': 300,        # w_fr
        'w_rl': 300,        # w_rl
        'w_rr': 300,        # w_rr
        'delta': np.deg2rad(25),        # delta
        'r_pedal': 1.0,        # pedal
    }

    S_vals = np.array([
        S["vy"],
        S["r"],
        S["w_fl"],
        S["w_fr"],
        S["w_rl"],
        S["w_rr"],
        S["delta"],
        S["r_pedal"],
    ])
    
    # -----------------------
    # Decision Variables (Scaled)
    # -----------------------
    vy_s = ca.MX.sym("vy_s")
    r_s = ca.MX.sym("r")
    w_fl_s = ca.MX.sym("w_fl_s")            # Unknown
    w_fr_s = ca.MX.sym("w_fr_s")            # Unknown
    w_rl_s = ca.MX.sym("w_rl_s")            # Unknown
    w_rr_s = ca.MX.sym("w_rr_s")            # Unknown
    delta_s = ca.MX.sym("delta_s")          # Unknown
    r_pedal_s = ca.MX.sym("r_pedal_s")      # Unknown

    z_s = ca.vertcat(vy_s, r_s, w_fl_s, w_fr_s, w_rl_s, w_rr_s, delta_s, r_pedal_s)

    # -----------------------
    # Unscaled Variables
    # -----------------------
    vy = vy_s * S['vy']
    r = r_s * S['r']
    w_fl = w_fl_s * S['w_fl']
    w_fr = w_fr_s * S['w_fr']
    w_rl = w_rl_s * S['w_rl']
    w_rr = w_rr_s * S['w_rr']
    delta = delta_s * S['delta']
    r_pedal = r_pedal_s * S['r_pedal']


    # -----------------------
    # State Vector
    # -----------------------
    s = 0.0
    x_expr = ca.vertcat(
        s,    # s   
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
    u_expr = ca.vertcat(
        delta,          # delta
        r_pedal
    )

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
    #beta_lim = np.deg2rad(15)
    #g += [beta]
    #lbg += [-beta_lim]
    #ubg += [beta_lim]

    # Inequality constraints -> Kappa
    g += [kappa[0], kappa[1], kappa[2], kappa[3]]
    lbg += [-0.14, -0.14, -0.14, -0.14]
    ubg += [0.0, 0.0, 0.15, 0.15]

    # Inequality constraints -> limit slip angle range ( -alpha_max <= alpha <= alpha_max)
    alpha_max = float(settings.get("vehicle_dynamics", {}).get("alpha_max", 14))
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
    nlp = {"x": z_s, "f": J, "g": g}

    solver = ca.nlpsol("solver", "ipopt", nlp, {
        "ipopt.print_level": 0,
        "ipopt.sb": "yes",
        "ipopt.tol": 1e-3,
        "ipopt.constr_viol_tol": 1e-3,
        "ipopt.max_iter": 1000,
        "print_time": False,
    })

    # -----------------------
    # Bounds and initial guess
    # -----------------------

    w0_f = v_ref / veh["tyres"]["front"]["roll_rad"]
    w0_r = v_ref / veh["tyres"]["rear"]["roll_rad"]

    beta_lim = np.deg2rad(10)
    vy_lim = np.atan(beta_lim)*v_ref

    # Lower bound for decision variables
    if lbx_phys is None:
        lbx_phys = np.array([
            -vy_lim,                        # vy
            0.0,                            # r must be positive
            0.0, 0.0, 0.0, 0.0,             # wheel speeds must be positive
            0.0,                            # delta must be positive
            -1.0                            # pedal in the interval [0, 1]
        ], dtype=float)

    # Upper bound for decision variables
    if ubx_phys is None:
        ubx_phys = np.array([
            vy_lim,                             # vy
            5.0,                                # r must be positive
            2*w0_f, 2*w0_f, 2*w0_r, 2*w0_r,     # wheel speeds must be positive
            np.deg2rad(25),                     # delta must be positive
            1.0                                 # pedal in the interval [0, 1]
        ], dtype=float)

    lbx = lbx_phys / S_vals
    ubx = ubx_phys / S_vals

    # -----------------------
    # Initial Guess (external or default)
    # -----------------------
    if z0 is None:
        x0_phys = np.array([
            0.0,                            # vy
            0.0,                            # r
            w0_f, w0_f, w0_r, w0_r,         # wheel speeds
            0.0,                            # delta
            0.0                             # pedal
        ], dtype=float)
    else:
        x0_phys = np.asarray(z0, dtype=float)

        if x0_phys.size != z_s.size()[0]:
            raise ValueError(
                f"Initial guess z0 has wrong size ({x0_phys.size}), "
                f"expected {z_s.size()[0]}"
            )

    x0 = x0_phys / S_vals

    sol = solver(x0=x0, lbx=lbx, ubx=ubx, lbg=lbg, ubg=ubg)

    z_opt = np.array(sol["x"].full()).flatten()
    z_opt *= S_vals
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

    settings = load_model_settings("data/settings/model_settings.yaml")
    veh = load_vehicle_parameters("data/vehicles/my_vehicle.yaml")
    model = build_planar_doubletrack_model(veh, settings)

    v_ref = 20

    # -------------------------------------------------
    # Angle sweep: +90 deg -> -90 deg (upper half-plane)
    # -------------------------------------------------
    nang = 30
    ang_list = np.linspace(np.deg2rad(90), np.deg2rad(0), nang)

    ax_list = []
    ay_list = []

    # -------------------------------------------------
    # Get Pure Solutions
    # -------------------------------------------------
    #Max Long Acc
    res_90 = solve_max_ax(model, veh, settings, v_ref)
    x_opt_90, u_opt_90 = res_90['x_opt'], res_90['u_opt']
    z_opt_90 = np.array([x_opt_90[2], x_opt_90[3], x_opt_90[4], x_opt_90[5], x_opt_90[6], x_opt_90[7], u_opt_90[0], u_opt_90[1]], 
                        dtype=float).flatten()

    #Min Long Acc
    res_m90 = solve_min_ax(model, veh, settings, v_ref)
    x_opt_m90, u_opt_m90 = res_m90['x_opt'], res_m90['u_opt']
    z_opt_m90 = np.array([x_opt_m90[2], x_opt_m90[3], x_opt_m90[4], x_opt_m90[5], x_opt_m90[6], x_opt_m90[7], u_opt_m90[0], u_opt_m90[1]], 
                        dtype=float).flatten()


    #Max Lat Acc
    res_0 = solve_max_ay(model, veh, settings, v_ref)
    x_opt_0, u_opt_0 = res_0['x_opt'], res_0['u_opt']
    z_opt_0 = np.array([x_opt_0[2], x_opt_0[3], x_opt_0[4], x_opt_0[5], x_opt_0[6], x_opt_0[7], u_opt_0[0], u_opt_0[1]], 
                        dtype=float).flatten()

    z_guess = None  # start with default guess

    '''
    z_guess_ang0 = [
        1.41,
        1.03,
        36.39,
        43.61,
        36.81,
        44.33,
        0.355,
        0.173
    ]

    z_guess_ang90 = [
        0.0,
        0.0,
        40.00,
        40.00,
        45.77,
        45.77,
        0.0,
        0.863
    ]

    z_guess_angm90 = [
        0.0,
        0.0,
        37.03,
        37.03,
        34.21,
        34.21,
        0.0,
        -0.181
    ]
    '''

    # Evaluate actual ax/ay at optimum (don't reconstruct from rho+angle)
    ax_fun = ca.Function("f_ax", [model["x"], model["u"], model["p"]], [model["all_vars"]["ax"]])
    ay_fun = ca.Function("f_ay", [model["x"], model["u"], model["p"]], [model["all_vars"]["ay"]])

    # -----------------------------------------
    # Evaluate dynamics
    # -----------------------------------------
    x_dot_fun = ca.Function(
        "f_xdot",
        [model["x"], model["u"], model["p"]],
        [model["x_dot"]],
    )
    

    z_guess =  z_opt_90
    flag = 0
    for ang in ang_list:

        res = solve_max_rho(
            model,
            veh,
            settings,
            v_ref,
            ang,
            z0=z_guess,      # warm start
            ubx_phys = z_guess + np.abs(z_guess)*0.15,
            lbx_phys = z_guess - np.abs(z_guess)*0.15
        )

        ax_val = float(ax_fun(res['x_opt'], res['u_opt'], res['p']))
        ay_val = float(ay_fun(res['x_opt'], res['u_opt'], res['p']))


        ax_list.append(ax_val)
        ay_list.append(ay_val)

        # reuse solution as next initial guess
        z_guess = res["z_opt"]

        x_opt = res['x_opt']
        u_opt = res['u_opt']
        p_opt = res['p']

        x_dot_val = np.array(x_dot_fun(x_opt, u_opt, p_opt)).flatten()

        print('-------------------------------------------------')

        print("\nStates:")
        print(f"v        = {float(x_opt[1]):.2f} m/s")
        print(f"vy       = {float(x_opt[2]):.2f} m/s")
        print(f"beta     = {np.rad2deg(np.atan(float(x_opt[2]/x_opt[1]))):.2f} deg")
        print(f"r        = {float(x_opt[3]):.2f} rad/s^2")
        print(f"w_fl     = {float(x_opt[4]):.2f} rad/s^2")
        print(f"w_fr     = {float(x_opt[5]):.2f} rad/s^2")
        print(f"w_rl     = {float(x_opt[6]):.2f} rad/s^2")
        print(f"w_rr     = {float(x_opt[7]):.2f} rad/s^2")

        print("\nState Derivatives:")
        print(f"v_dot        = {x_dot_val[1]:.2f} m/s^2")
        print(f"vy_dot       = {x_dot_val[2]:.2f} m/s^2")
        print(f"r_dot        = {x_dot_val[3]:.2f} rad/s^2")
        print(f"w_fl_dot     = {x_dot_val[4]:.2f} rad/s^2")
        print(f"w_fr_dot     = {x_dot_val[5]:.2f} rad/s^2")
        print(f"w_rl_dot     = {x_dot_val[6]:.2f} rad/s^2")
        print(f"w_rr_dot     = {x_dot_val[7]:.2f} rad/s^2")


        print("\nInputs:")
        print(f"  delta    : {float(u_opt[0]):+.3f}")
        print(f"  r_pedal  : {float(u_opt[1]):+.3f}")

    ax_half = np.array(ax_list)
    ay_half = np.array(ay_list)

    # -------------------------------------------------
    # Mirror to lower half-plane (symmetry assumption)
    # -------------------------------------------------
    ax_full = np.concatenate([ax_half,  ax_half[::-1]])
    ay_full = np.concatenate([ay_half, -ay_half[::-1]])

    # -------------------------------------------------
    # Plot GG diagram
    # -------------------------------------------------
    plt.figure(figsize=(6, 6))
    plt.plot(ay_full, ax_full, "-o", lw=2, ms=4)
    plt.axhline(0, color="k", lw=0.5)
    plt.axvline(0, color="k", lw=0.5)
    plt.gca().set_aspect("equal", adjustable="box")

    plt.xlabel(r"$a_y$ [m/s$^2$]")
    plt.ylabel(r"$a_x$ [m/s$^2$]")
    plt.title(f"GG Diagram @ v = {v_ref:.1f} m/s")

    plt.grid(True)
    plt.tight_layout()
    plt.show()


    


