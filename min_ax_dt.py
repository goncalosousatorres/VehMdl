import casadi as ca
import numpy as np

from core.parameters import load_vehicle_parameters, extract_param_vector
from core.load_settings import load_model_settings
from models.planar.doubletrack.planar_doubletrack import build_planar_doubletrack_model


def solve_min_ax(model, veh, settings, v_ref, driven="rear"):
    """
    Maximise (ax = v_dot) @ fixed v_ref, straight line (vy=0,r=0,delta=0),
    with quasi-static slip condition:
        -  kappa_dot = 0 (for driven wheels).
        -  kappa = 0 (for non-driven wheels)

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
    w_f = ca.MX.sym("w_f")        # Unknown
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

    u_expr = ca.vertcat(
        delta,          # delta
        r_pedal
    )

    # -----------------------
    # Decision variables
    # -----------------------
    z = ca.vertcat(w_f, w_r, r_pedal)

    # -----------------------
    # Objective Function: maximize ax
    # -----------------------
    ax = model["x_dot"][1]
    ax = ca.substitute(ax, x, x_expr)
    ax = ca.substitute(ax, u, u_expr)
    ax = ca.substitute(ax, p, p_vals)

    J = ax

    # Auxiliary variables
    # Create kappa variables
    all_vars = model['all_vars']
    kappa = ca.vertcat(all_vars["kappa_fl"], all_vars["kappa_fr"], all_vars["kappa_rl"], all_vars["kappa_rr"])
    kappa = ca.substitute(kappa, x, x_expr)
    kappa = ca.substitute(kappa, u, u_expr)
    kappa = ca.substitute(kappa, p, p_vals)

    # Create fx variables
    Fx_wheel = ca.vertcat(all_vars["Fx_fl"], all_vars["Fx_fr"], all_vars["Fx_rl"], all_vars["Fx_rr"])
    Fx_wheel = ca.substitute(Fx_wheel, x, x_expr)
    Fx_wheel = ca.substitute(Fx_wheel, u, u_expr)
    Fx_wheel = ca.substitute(Fx_wheel, p, p_vals)

    # Create braking torques
    T_brk = ca.vertcat(all_vars["T_brk_fl"], all_vars["T_brk_fr"], all_vars["T_brk_rl"], all_vars["T_brk_rr"])
    T_brk = ca.substitute(T_brk, x, x_expr)
    T_brk = ca.substitute(T_brk, u, u_expr)
    T_brk = ca.substitute(T_brk, p, p_vals)
  
    # Create kappa_dot function (chain rule: d_kappa/dt = d_kappa/dx * dx/dt)
    dkappa_dx = ca.jacobian(kappa, x)
    kappa_dot = dkappa_dx @ x_dot
    kappa_dot = ca.substitute(kappa_dot, x, x_expr)
    kappa_dot = ca.substitute(kappa_dot, u, u_expr)
    kappa_dot = ca.substitute(kappa_dot, p, p_vals)

    # -----------------------
    # Constraints
    # -----------------------
    # initialize
    g   = []
    lbg = []
    ubg = []

    # 1) Equality constraints -> zero slip derivative condition on driven wheels (d_kappa = 0)
    #g += [kappa_dot[0], kappa_dot[1], kappa_dot[2], kappa_dot[3]]
    #lbg += [0.0, 0.0, 0.0, 0.0]
    #ubg += [0.0, 0.0, 0.0, 0.0]

    # 2) Inequality constraints -> limit slip ratio range ( -kappa_max <= kappa <= kappa_max)
    kappa_max = float(settings.get("vehicle_dynamics", {}).get("kappa_max", 0.15))

    g += [kappa[0], kappa[1], kappa[2], kappa[3]]
    lbg += [-kappa_max, -kappa_max,-kappa_max, -kappa_max]
    ubg += [ kappa_max,  kappa_max, kappa_max, kappa_max]

    # 2) Equality constraints -> Braking distribution
    brake_bias = veh['brakes']['brake_bal']
    g += [T_brk[0] - brake_bias*(T_brk[0] + T_brk[2])]
    lbg += [0.0]
    ubg += [0.0]


    # 2) Equality constraints -> One of the axles is at peak slip
    w_dot = ca.vertcat(x_dot[4], x_dot[6])
    w_dot = ca.substitute(w_dot, x, x_expr)
    w_dot = ca.substitute(w_dot, u, u_expr)
    w_dot = ca.substitute(w_dot, p, p_vals)

    g += [w_dot[0], w_dot[1]]
    lbg += [0.0, 0.0]
    ubg += [0.0, 0.0]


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

    w0_f = v_ref / veh["tyres"]["front"]["roll_rad"]
    w0_r = v_ref / veh["tyres"]["rear"]["roll_rad"]

    # Lower bound for decision variables
    lbx = np.array([
        0.0, 0.0,
        -1.0
    ], dtype=float)

    # Upper bound for decision variables
    ubx = np.array([
        350, 350, 
        0.0
    ], dtype=float)

    # Initial Guess
    x0 = np.array([w0_f, w0_r, -1.0], dtype=float)

    sol = solver(x0=x0, lbx=lbx, ubx=ubx, lbg=lbg, ubg=ubg)

    z_opt = np.array(sol["x"].full()).flatten()
    ax_opt = float(sol["f"])

    # evaluate kappa at optimum (for reporting)
    x_opt = ca.DM([s, v_ref, vy, r, z_opt[0], z_opt[0], z_opt[1], z_opt[1]])
    u_opt = ca.DM([delta, z_opt[2]])

    return {
        "ax_min": ax_opt,
        "x_opt": x_opt,
        "u_opt": u_opt,
        "p": p_vals,
        "z_opt": z_opt,
    }


if __name__ == "__main__":
    settings = load_model_settings("data/settings/model_settings.yaml")
    veh = load_vehicle_parameters("data/vehicles/my_vehicle.yaml")
    model = build_planar_doubletrack_model(veh, settings)

    v_ref = 10
    res = solve_min_ax(model, veh, settings, v_ref, driven="rear")

    ax_max = res['ax_min']
    z_opt = res['z_opt']
    

    print(f"Straight-line min ax with kappa_dot=0 @ v={v_ref:.2f} m/s:")
    print(f"  ax_min   = {ax_max:.4f} m/s^2")
    print(f"  r_pedal  = {z_opt[2]:.4f}")

    # -----------------------------------------
    # Rebuild x,u at optimum
    # -----------------------------------------
    s = 0.0
    vy = 0.0
    r = 0.0
    delta = 0.0

    x_opt = ca.DM([
        s,
        v_ref,
        vy,
        r,
        z_opt[0], z_opt[0],   # w_fl, w_fr
        z_opt[1], z_opt[1],   # w_rl, w_rr
    ])

    u_opt = ca.DM([delta, z_opt[2]])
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
    print("\nStraight-line minimum acceleration result")
    print("-----------------------------------------")
    print(f"v_ref     = {v_ref:.2f} m/s")
    print(f"ax        = {ax_max:.4f} m/s^2")
    print(f"r_pedal   = {z_opt[2]:.4f}")

    print("\nSlip ratios:")
    print(f"  front : {kappa_val[0]:+.4f}, {kappa_val[1]:+.4f}")
    print(f"  rear  : {kappa_val[2]:+.4f}, {kappa_val[3]:+.4f}")

    print("\nLongitudinal forces [N]:")
    print(f"  Fx_fl = {Fx_val[0]:+.1f}, Fx_fr = {Fx_val[1]:+.1f}")
    print(f"  Fx_rl = {Fx_val[2]:+.1f}, Fx_rr = {Fx_val[3]:+.1f}")
    print(f"  Fx_front axle = {Fx_f:+.1f}")
    print(f"  Fx_rear  axle = {Fx_r:+.1f}")
    print(f"  Force ratio = {Fx_f/(Fx_f+Fx_r):+.3f}")

    print("\nBrake torques [Nm]:")
    print(f"  T_brk_fl = {Tbrk_val[0]:+.1f}, T_brk_fr = {Tbrk_val[1]:+.1f}")
    print(f"  T_brk_rl = {Tbrk_val[2]:+.1f}, T_brk_rr = {Tbrk_val[3]:+.1f}")
    print(f"  Brake torque ratio = {Tbrk_val[0]/(Tbrk_val[2]+Tbrk_val[0]):+.3f}")

    print("\nWheel speed derivatives [rad/s^2] (should be ~0):")
    print(f"  w_fl_dot = {x_dot_val[4]:+.3e}")
    print(f"  w_fr_dot = {x_dot_val[5]:+.3e}")
    print(f"  w_rl_dot = {x_dot_val[6]:+.3e}")
    print(f"  w_rr_dot = {x_dot_val[7]:+.3e}")

    print("\nWheel torque balance residuals R*Fx + T_brk [Nm] (should be ~0):")
    print(f"  FL = {res_fl:+.3e}")
    print(f"  FR = {res_fr:+.3e}")
    print(f"  RL = {res_rl:+.3e}")
    print(f"  RR = {res_rr:+.3e}")

    print("\nStates:")
    print(f"v        = {float(x_opt[1]):.2f} m/s^2")
    print(f"vy       = {float(x_opt[2]):.2f} m/s^2")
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



    
