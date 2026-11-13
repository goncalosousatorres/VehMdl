import casadi as ca
import numpy as np

from core.parameters import load_vehicle_parameters, extract_param_vector
from core.load_settings import load_model_settings
from models.planar.doubletrack.planar_doubletrack import build_planar_doubletrack_model


def solve_max_ax(model, veh, settings, v_ref):
    """
    Maximise (ax = v_dot) @ fixed v_ref, straight line (vy=0,r=0,delta=0),
    with quasi-static slip condition:
        -  kappa_dot = 0 (for driven wheels).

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
    vy = 0.0
    r = 0.0
    w_f = v_ref / veh["tyres"]["front"]["roll_rad"]   # Zero slip on front wheels
    w_r = ca.MX.sym("w_r")        # Unknown

    x_expr = ca.vertcat(
        s,       
        v_ref,       
        vy,          
        r,       
        w_f,
        w_f,
        w_r,   # Unknown
        w_r    # Unknown
    )

    # -----------------------
    # Input vector
    # -----------------------
    delta = 0.0
    r_pedal = ca.MX.sym("r_pedal")
    Fext_x = ca.MX.sym("Fext_x")
    Fext_y = 0.0
    Mext_z = 0.0

    u_expr = ca.vertcat(
        delta,          # delta
        r_pedal,
        Fext_x,
        Fext_y,
        Mext_z
    )

    # -----------------------
    # Decision variables
    # -----------------------
    z = ca.vertcat(w_r, r_pedal, Fext_x)

    # -----------------------
    # Objective Function: maximize ax
    # -----------------------
    ax = model["x_dot"][1]
    ax = ca.substitute(ax, x, x_expr)
    ax = ca.substitute(ax, u, u_expr)
    ax = ca.substitute(ax, p, p_vals)

    J = Fext_x 

    # -----------------------
    # Auxiliary variables
    # -----------------------
    # Kappa
    all_vars = model['all_vars']
    kappa = ca.vertcat(all_vars["kappa_fl"], all_vars["kappa_fr"], all_vars["kappa_rl"], all_vars["kappa_rr"])
    dkappa_dx = ca.jacobian(kappa, x)
    f_kappa = ca.Function("f_kappa", [x, u, p], [kappa], ["x", "u", "p"], ["kappa"])

    kappa = ca.substitute(kappa, x, x_expr)
    kappa = ca.substitute(kappa, u, u_expr)
    kappa = ca.substitute(kappa, p, p_vals)
    
    # Kappa_dot
    kappa_dot = dkappa_dx @ x_dot
    kappa_dot = ca.substitute(kappa_dot, x, x_expr)
    kappa_dot = ca.substitute(kappa_dot, u, u_expr)
    kappa_dot = ca.substitute(kappa_dot, p, p_vals)

    #W_dot
    w_r_dot = ca.vertcat(x_dot[6], x_dot[7])
    
    w_r_dot = ca.substitute(w_r_dot, x, x_expr)
    w_r_dot = ca.substitute(w_r_dot, u, u_expr)
    w_r_dot = ca.substitute(w_r_dot, p, p_vals)

    # -----------------------
    # Constraints
    # -----------------------
    # initialize
    g   = []
    lbg = []
    ubg = []

    # 1) Equality constraints -> v_dot = 0
    
    v_dot = model["x_dot"][1]
    v_dot = ca.substitute(v_dot, x, x_expr)
    v_dot = ca.substitute(v_dot, u, u_expr)
    v_dot = ca.substitute(v_dot, p, p_vals)

    g += [v_dot]
    lbg += [0.0]
    ubg += [0.0]


    # 1) Equality constraints -> zero slip derivative condition on driven wheels (d_kappa = 0)
    #g += [kappa_dot[2], kappa_dot[3]]
    #lbg += [0.0, 0.0]
    #ubg += [0.0, 0.0]

    # 1) Equality constraints -> zero wheel speed derivative condition on driven wheels (d_wheel = 0)
    g += [w_r_dot]
    lbg += [0.0, 0.0]
    ubg += [0.0, 0.0]

    # 2) Inequality constraints -> limit slip ratio range ( -kappa_max <= kappa <= kappa_max)
    kappa_max = float(settings.get("vehicle_dynamics", {}).get("kappa_max", 0.15))

    g += [kappa[2]]
    lbg += [-kappa_max]
    ubg += [ kappa_max]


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
        "ipopt.tol": 1e-3,
        "ipopt.constr_viol_tol": 1e-3,
        "ipopt.max_iter": 400,
        "print_time": False,
    })

    # -----------------------
    # Bounds and initial guess
    # -----------------------
    w0_r = v_ref / veh["tyres"]["rear"]["roll_rad"]

    # Lower bound for decision variables
    lbx = np.array([
        0.0,
        0.0,
        -np.inf
    ], dtype=float)

    # Upper bound for decision variables
    ubx = np.array([
        350.0,
        1.0,
        0.0
    ], dtype=float)

    # Initial Guess
    x0 = np.array([w0_r, 1.0, -5000000.0], dtype=float)

    sol = solver(x0=x0, lbx=lbx, ubx=ubx, lbg=lbg, ubg=ubg)

    z_opt = np.array(sol["x"].full()).flatten()
    Fx_max = float(-sol["f"])
    # evaluate kappa at optimum (for reporting)
    x_opt = ca.DM([s, v_ref, vy, r, w_f, w_f, z_opt[0], z_opt[0]])
    u_opt = ca.DM([delta, z_opt[1], z_opt[2], Fext_y, Mext_z])

    return {
        "Fx_max": Fx_max,
        "x_opt": x_opt,
        "u_opt": u_opt,
        "p": p_vals,
        "z_opt": z_opt,
    }


if __name__ == "__main__":
    settings = load_model_settings("data/settings/model_settings.yaml")
    veh = load_vehicle_parameters("data/vehicles/my_vehicle.yaml")
    model = build_planar_doubletrack_model(veh, settings)
    print(veh["mass"])

    v_ref = 15
    res = solve_max_ax(model, veh, settings, v_ref)

    z_opt = res['z_opt']

    # -----------------------------------------
    # Rebuild x,u at optimum
    # -----------------------------------------
    x_opt = res['x_opt']
    u_opt = res['u_opt']
    p_opt = res["p"]

    # -----------------------------------------
    # Evaluate dynamics
    # -----------------------------------------
    x_dot_fun = ca.Function(
        "f_xdot",
        [model["x"], model["u"], model["p"]],
        [model["x_dot"]],
    )
    x_dot_val = np.array(x_dot_fun(x_opt, u_opt, p_opt)).flatten()

    ax_max = res["Fx_max"] / veh["mass"]["m"]

    # -----------------------------------------
    # Evaluate forces & torques
    # -----------------------------------------
    all_vars = model["all_vars"]

    Fx_fun = ca.Function(
        "f_Fx",
        [model["x"], model["u"], model["p"]],
        [
            all_vars["Fx_fl"],
            all_vars["Fx_fr"],
            all_vars["Fx_rl"],
            all_vars["Fx_rr"],
        ],
    )

    Tbrk_fun = ca.Function(
        "f_Tbrk",
        [model["x"], model["u"], model["p"]],
        [
            all_vars["T_brk_fl"],
            all_vars["T_brk_fr"],
            all_vars["T_brk_rl"],
            all_vars["T_brk_rr"],
        ],
    )


    kappa_fun = ca.Function(
        "f_kappa",
        [model["x"], model["u"], model["p"]],
        [
            all_vars["kappa_fl"],
            all_vars["kappa_fr"],
            all_vars["kappa_rl"],
            all_vars["kappa_rr"],
        ],
    )

    Fx_val = np.array(Fx_fun(x_opt, u_opt, p_opt)).flatten()
    Tbrk_val = np.array(Tbrk_fun(x_opt, u_opt, p_opt)).flatten()
    kappa_val = np.array(kappa_fun(x_opt, u_opt, p_opt)).flatten()

    # -----------------------------------------
    # Axle forces
    # -----------------------------------------
    Fx_f = Fx_val[0] + Fx_val[1]
    Fx_r = Fx_val[2] + Fx_val[3]

    # -----------------------------------------
    # Wheel equilibrium residuals
    # R*Fx + T_brk ≈ 0  (no drive torque)
    # -----------------------------------------
    R_f = veh["tyres"]["front"]["roll_rad"]
    R_r = veh["tyres"]["rear"]["roll_rad"]

    res_fl = R_f * Fx_val[0] + Tbrk_val[0]
    res_fr = R_f * Fx_val[1] + Tbrk_val[1]
    res_rl = R_r * Fx_val[2] + Tbrk_val[2]
    res_rr = R_r * Fx_val[3] + Tbrk_val[3]

    # -----------------------------------------
    # PRINT
    # -----------------------------------------
    print("\nStraight-line maximum acceleration result")
    print("-----------------------------------------")
    print(f"v_ref     = {v_ref:.2f} m/s")
    print(f"ax        = {ax_max:.4f} m/s^2")
    print(f"r_pedal   = {z_opt[1]:.4f}")

    print("\nSlip ratios:")
    print(f"  front : {kappa_val[0]:+.4f}, {kappa_val[1]:+.4f}")
    print(f"  rear  : {kappa_val[2]:+.4f}, {kappa_val[3]:+.4f}")

    print("\nLongitudinal forces [N]:")
    print(f"  Fx_fl = {Fx_val[0]:+.1f}, Fx_fr = {Fx_val[1]:+.1f}")
    print(f"  Fx_rl = {Fx_val[2]:+.1f}, Fx_rr = {Fx_val[3]:+.1f}")
    print(f"  Fx_front axle = {Fx_f:+.1f}")
    print(f"  Fx_rear  axle = {Fx_r:+.1f}")

    print("\nWheel speed derivatives [rad/s^2] (should be ~0):")
    print(f"  w_fl_dot = {x_dot_val[4]:+.3e}")
    print(f"  w_fr_dot = {x_dot_val[5]:+.3e}")
    print(f"  w_rl_dot = {x_dot_val[6]:+.3e}")
    print(f"  w_rr_dot = {x_dot_val[7]:+.3e}")

    print("\nStates:")
    print(f"v        = {float(x_opt[1]):.2f} m/s")
    print(f"vy       = {float(x_opt[2]):.2f} m/s")
    print(f"r        = {float(x_opt[3]):.2f} rad/s^2")
    print(f"w_fl     = {float(x_opt[4]):.2f} rad/s^2")
    print(f"w_fr     = {float(x_opt[5]):.2f} rad/s^2")
    print(f"w_rl     = {float(x_opt[6]):.2f} rad/s^2")
    print(f"w_rr     = {float(x_opt[7]):.2f} rad/s^2")

    print("\nState Derivatives:")
    print(f"v_dot        = {x_dot_val[1]:.2f} m/s")
    print(f"vy_dot       = {x_dot_val[2]:.2f} m/s")
    print(f"r_dot        = {x_dot_val[3]:.2f} rad/s^2")
    print(f"w_fl_dot     = {x_dot_val[4]:.2f} rad/s^2")
    print(f"w_fr_dot     = {x_dot_val[5]:.2f} rad/s^2")
    print(f"w_rl_dot     = {x_dot_val[6]:.2f} rad/s^2")
    print(f"w_rr_dot     = {x_dot_val[7]:.2f} rad/s^2")


    print("\nInputs:")
    print(f"  delta    : {float(u_opt[0]):+.3f}")
    print(f"  r_pedal  : {float(u_opt[1]):+.3f}")




    
