import casadi as ca
import numpy as np

from core.parameters import load_vehicle_parameters, extract_param_vector
from core.load_settings import load_model_settings
from models.planar.doubletrack.planar_doubletrack import build_planar_doubletrack_model


def solve_max_rho(model, veh, settings, v_ref, ang_ref):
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

    ax = x_dot[1]
    ax = ca.substitute(ax, x, x_expr)
    ax = ca.substitute(ax, u, u_expr)
    ax = ca.substitute(ax, p, p_vals)

    ay = x_dot[3]*v_ref
    ay = ca.substitute(ay, x, x_expr)
    ay = ca.substitute(ay, u, u_expr)
    ay = ca.substitute(ay, p, p_vals)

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

    # Equality constraints -> vy derivative = 0
    g += [vy_dot]
    lbg += [0.0]
    ubg += [0.0]

    # Inequality constraints -> Beta
    beta_lim = np.deg2rad(20)
    g += [beta]
    lbg += [-beta_lim]
    ubg += [beta_lim]

    # Inequality constraints -> limit slip angle range ( -alpha_max <= alpha <= alpha_max)
    alpha_max = float(settings.get("vehicle_dynamics", {}).get("alpha_max", 20))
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

    # Initial Guess
    x0 = np.array([
        0.0,                            # vy
        0.0,                            # r must be positive
        w0_f, w0_f, w0_r, w0_r,         # wheel speeds must be positive
        0.0,                            # delta must be positive
        0.0                             
    ], dtype=float)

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
    settings = load_model_settings("data/settings/model_settings.yaml")
    veh = load_vehicle_parameters("data/vehicles/my_vehicle.yaml")
    model = build_planar_doubletrack_model(veh, settings)

    v_ref = 10
    ang_ref = np.deg2rad(0)
    res = solve_max_rho(model, veh, settings, v_ref, ang_ref)

    rho_max = res['rho_max']
    z_opt = res['z_opt']

    ax_fun = ca.Function("f_ax", [model["x"], model["u"], model["p"]], [model["all_vars"]["ax"]])
    ay_fun = ca.Function("f_ay", [model["x"], model["u"], model["p"]], [model["all_vars"]["ay"]])

        # -----------------------------------------
    # Rebuild x,u at optimum
    # -----------------------------------------
    x_opt = res['x_opt']
    u_opt = res['u_opt']
    p_opt = res["p"]

    print(u_opt)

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
# Evaluate forces & slip quantities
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

Fy_fun = ca.Function(
    "f_Fy",
    [model["x"], model["u"], model["p"]],
    [
        all_vars["Fy_fl"],
        all_vars["Fy_fr"],
        all_vars["Fy_rl"],
        all_vars["Fy_rr"],
    ],
)

alpha_fun = ca.Function(
    "f_alpha",
    [model["x"], model["u"], model["p"]],
    [
        all_vars["alpha_fl"],
        all_vars["alpha_fr"],
        all_vars["alpha_rl"],
        all_vars["alpha_rr"],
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

mz_fun = ca.Function(
    "f_mz",
    [model["x"], model["u"], model["p"]],
    [
        all_vars["Mz"],
    ],
)

Fx_val     = np.array(Fx_fun(x_opt, u_opt, p_opt)).flatten()
Fy_val     = np.array(Fy_fun(x_opt, u_opt, p_opt)).flatten()
alpha_val = np.array(alpha_fun(x_opt, u_opt, p_opt)).flatten()
kappa_val = np.array(kappa_fun(x_opt, u_opt, p_opt)).flatten()
mz_val = np.array(mz_fun(x_opt, u_opt, p_opt)).flatten()

# -----------------------------------------
# Axle forces
# -----------------------------------------
Fx_f = Fx_val[0] + Fx_val[1]
Fx_r = Fx_val[2] + Fx_val[3]

Fy_f = Fy_val[0] + Fy_val[1]
Fy_r = Fy_val[2] + Fy_val[3]


ax_val = float(ax_fun(x_opt, u_opt, p_opt))
ay_val = float(ay_fun(x_opt, u_opt, p_opt))

ax_val = float(x_dot_val[1])
ay_val = float(x_opt[1] * x_opt[3])



# -----------------------------------------
# PRINT
# -----------------------------------------
print("-----------------------------------------")
print(f"v_ref     = {v_ref:.2f} m/s")
print(f"ang_ref   = {np.rad2deg(ang_ref):.2f} deg")
print(f"rho_max   = {rho_max:.2f} m/s")
print(f"ay_max    = {ay_val:+.3f} m/s^2")
print(f"ax_max    = {ax_val:+.3f} m/s^2")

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

print("\nSlip ratios:")
print(f"  front : {kappa_val[0]:+.4f}, {kappa_val[1]:+.4f}")
print(f"  rear  : {kappa_val[2]:+.4f}, {kappa_val[3]:+.4f}")

print("\nSlip angles [rad]:")
print(f"  front : {alpha_val[0]:+.5f}, {alpha_val[1]:+.5f}")
print(f"  rear  : {alpha_val[2]:+.5f}, {alpha_val[3]:+.5f}")

print("\nLongitudinal forces [N]:")
print(f"  Fx_fl = {Fx_val[0]:+.1f}, Fx_fr = {Fx_val[1]:+.1f}")
print(f"  Fx_rl = {Fx_val[2]:+.1f}, Fx_rr = {Fx_val[3]:+.1f}")
print(f"  Fx_front axle = {Fx_f:+.1f}")
print(f"  Fx_rear  axle = {Fx_r:+.1f}")

print("\nVertical Moment Mz (Nm) (should be ~0 in steady-state):")
print(f"  Mz = {mz_val[0]:+.2e}")


print("\nLateral Forces (N):")
print(f"  Fy_fl = {Fy_val[0]:+.2e}, Fy_fr = {Fy_val[1]:+.2e}")
print(f"  Fy_rl = {Fy_val[2]:+.2e}, Fy_rr = {Fy_val[3]:+.2e}")
print(f"  Fy_front axle = {Fy_f:+.2e}")
print(f"  Fy_rear  axle = {Fy_r:+.2e}")

    


