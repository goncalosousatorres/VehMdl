import casadi as ca
from core.parameters import make_veh_sym
from core.outputs import resolve_output_selection

def build_planar_doubletrack_model(veh_num, settings):
    """
    Double-track 3DOF model with wheel rotational dynamics
    """
    # --------------------------
    # 1. Get symbolic parameters from settings file
    # --------------------------
    symbolic_keys = settings["symbolic_parameters"]

    veh, p, p_names = make_veh_sym(veh_num, symbolic_keys)

    # --------------------------
    # 2. States
    # --------------------------
    s   = ca.MX.sym('s')
    v   = ca.MX.sym('v')
    vy  = ca.MX.sym('vy')
    r   = ca.MX.sym('r')

    w_fl = ca.MX.sym("w_fl")
    w_fr = ca.MX.sym("w_fr")
    w_rl = ca.MX.sym("w_rl")
    w_rr = ca.MX.sym("w_rr")

    x = ca.vertcat(s, v, vy, r, w_fl, w_fr, w_rl, w_rr)

    # --------------------------
    # 3. Inputs
    # --------------------------
    delta   = ca.MX.sym('delta')
    r_pedal   = ca.MX.sym('r_pedal') # this doesn't allow power braking

    u = ca.vertcat(delta, r_pedal)

    # --------------------------
    # 3. Helper parameters and constants
    # --------------------------

    m = veh['mass']['m']
    Iz = veh['mass']['Iz']

    lf = veh['geometry']['xCG']
    lr = veh['geometry']['l'] - lf

    tf = veh['geometry']['tf']
    tr = veh['geometry']['tr']

    CxA = veh['aero']['CxA']
    CzAF = veh['aero']['CzAF']
    CzAR = veh['aero']['CzAR']

    # ===========================
    # POWERTRAIN PARAMETERS
    # ===========================
    pt = veh["powertrain"]

    # Scalar parameters
    final_drive = pt.get("final_drive", 3.0)
    gears = pt.get("gears", [3.5])     # default: single gear
    efficiency = pt.get("efficiency", 1.0)
    torque_split = pt.get("torque_split", 0.0)  # default: RWD

    current_gear_ratio = gears[0]      # For now: fixed gear

    # Torque maps
    rpm_drive  = pt["rpm_drive"]
    tq_drive   = pt["tq_drive"]

    rpm_brake  = pt["rpm_brake"]
    tq_brake   = pt["tq_brake"]

    # CasADi interpolants (1D linear)
    drive_map = ca.interpolant("drive_map", "linear", [rpm_drive], tq_drive)
    brake_map = ca.interpolant("brake_map", "linear", [rpm_brake], tq_brake)


    brake_bal = veh['brakes']['brake_bal']
    k_brake_f = veh['brakes']['k_brake_f']
    k_brake_r = veh['brakes']['k_brake_r']

    Iyy_whl_f = veh['tyres']['front']['wheel_inertia']
    roll_rad_f = veh['tyres']['front']['roll_rad']
    tir_f = veh['tyres']['front']['tir']

    Iyy_whl_r = veh['tyres']['rear']['wheel_inertia']
    roll_rad_r = veh['tyres']['rear']['roll_rad']
    tir_r = veh['tyres']['rear']['tir']

    rho = 1.225  # air density
    g_const = 9.81  # gravity

    all_vars = {}
    def out(expr, name):
        all_vars[name] = expr
        return expr

    # --------------------------
    # Regularize v
    # --------------------------
    v_safe = out(ca.sqrt(v*v + 1e-6), "v_safe")

    # Beta
    beta = out(ca.atan2(vy, v_safe), "beta")

    # --------------------------
    # Aerodynamics
    # --------------------------
    if settings["vehicle_dynamics"]["aero"]:
        F_drag = out(-0.5 * rho * CxA * v**2, 'F_drag')
        F_down_f = out(-0.5 * rho * CzAF * v**2, 'F_down_f')
        F_down_r = out(-0.5 * rho * CzAR * v**2, 'F_down_r')
    else:
        F_drag = out(0, 'F_drag')
        F_down_f = out(0, 'F_down_f')
        F_down_r = out(0, 'F_down_r')

    # --------------------------
    # Longitudinal dynamics
    # --------------------------
    r_throttle = out(ca.fmax(0.0, r_pedal),'r_throttle')  # convert r_pedal to throttle position
    r_brake = out(-ca.fmin(0.0, r_pedal),'r_brake' )  # convert r_pedal to brake position

    T_engine = 0

    T_drive_axle_f = out(T_engine * torque_split, 'T_drive_axle_f')
    T_drive_axle_r = out(T_engine * (1 - torque_split), 'T_drive_axle_r')

    T_wheel_axle_f = out(T_drive_axle_f * final_drive * current_gear_ratio * efficiency,
                        "T_wheel_axle_f")

    T_wheel_axle_r = out(T_drive_axle_r * final_drive * current_gear_ratio * efficiency,
                        "T_wheel_axle_r")
    
    
    T_brk_f = out(r_brake * brake_bal * k_brake_f, 'T_brk_f')
    T_brk_r = out(r_brake * (1 - brake_bal) * k_brake_r, 'T_brk_r')


    T_fl = out(T_drive_axle_f / 2 - T_brk_f / 2, "T_fl")
    T_fr = out(T_drive_axle_f / 2 - T_brk_f / 2, "T_fr")
    T_rl = out(T_drive_axle_r / 2 - T_brk_r / 2, "T_rl")
    T_rr = out(T_drive_axle_r / 2 - T_brk_r / 2, "T_rr")

    # --------------------------
    # Vertical loads (Static + Downforce)
    # --------------------------
    Fz_f  = out(m * g_const * lr / (lf + lr) + F_down_f, "Fz_f")
    Fz_r  = out(m * g_const * lf / (lf + lr) + F_down_r, "Fz_r")

    Fz_fl = out(Fz_f / 2, "Fz_fl")
    Fz_fr = out(Fz_f / 2, "Fz_fr")
    Fz_rl = out(Fz_r / 2, "Fz_rl")
    Fz_rr = out(Fz_r / 2, "Fz_rr")

    # --------------------------
    # Wheel positions
    # --------------------------
    x_fl, y_fl = lf,  tf/2
    x_fr, y_fr = lf, -tf/2
    x_rl, y_rl = -lr,  tr/2
    x_rr, y_rr = -lr, -tr/2

    def wheel_vel(x_i, y_i):
        vx_i = v   - r * y_i
        vy_i = vy  + r * x_i
        return vx_i, vy_i

    vx_fl, vy_fl = wheel_vel(x_fl, y_fl)
    vx_fr, vy_fr = wheel_vel(x_fr, y_fr)
    vx_rl, vy_rl = wheel_vel(x_rl, y_rl)
    vx_rr, vy_rr = wheel_vel(x_rr, y_rr)

    vx_fl = out(vx_fl, "vx_fl")
    vy_fl = out(vy_fl, "vy_fl")
    vx_fr = out(vx_fr, "vx_fr")
    vy_fr = out(vy_fr, "vy_fr")
    vx_rl = out(vx_rl, "vx_rl")
    vy_rl = out(vy_rl, "vy_rl")
    vx_rr = out(vx_rr, "vx_rr")
    vy_rr = out(vy_rr, "vy_rr")

    # --------------------------
    # Slip angles
    # --------------------------
    def slip_angle(vx_i, vy_i, delta_i):
        beta_i = ca.atan(vy_i/vx_i)
        return delta_i - beta_i

    alpha_fl = out(slip_angle(vx_fl, vy_fl, delta), "alpha_fl")
    alpha_fr = out(slip_angle(vx_fr, vy_fr, delta), "alpha_fr")
    alpha_rl = out(slip_angle(vx_rl, vy_rl, 0.0),  "alpha_rl")
    alpha_rr = out(slip_angle(vx_rr, vy_rr, 0.0),  "alpha_rr")

    # --------------------------
    # Slip ratios
    # --------------------------
    def slip_ratio(vx, w, R, eps=1e-6):
        vx_safe = ca.sqrt(vx*vx + eps)
        return (w*R - vx) / vx_safe

    kappa_fl = out(slip_ratio(vx_fl, w_fl, roll_rad_f), "kappa_fl")
    kappa_fr = out(slip_ratio(vx_fr, w_fr, roll_rad_f), "kappa_fr")
    kappa_rl = out(slip_ratio(vx_rl, w_rl, roll_rad_r), "kappa_rl")
    kappa_rr = out(slip_ratio(vx_rr, w_rr, roll_rad_r), "kappa_rr")

    if settings["tyre_model"]["model"] == "MF52":
        if settings["tyre_model"]["combined_slip"]:
            from models.tyres.mf52 import mf52_combined
            Fx_fl, Fy_fl = mf52_combined(tir_f, kappa_fl, alpha_fl, Fz_fl)
            Fx_fr, Fy_fr = mf52_combined(tir_f, kappa_fr, alpha_fr, Fz_fr)
            Fx_rl, Fy_rl = mf52_combined(tir_r, kappa_rl, alpha_rl, Fz_rl)
            Fx_rr, Fy_rr = mf52_combined(tir_r, kappa_rr, alpha_rr, Fz_rr)
        else:
            from models.tyres.mf52 import mf52_pure
            Fx_fl, Fy_fl = mf52_pure(tir_f, kappa_fl, -alpha_fl, Fz_fl)
            Fx_fr, Fy_fr = mf52_pure(tir_f, kappa_fr, -alpha_fr, Fz_fr)
            Fx_rl, Fy_rl = mf52_pure(tir_r, kappa_rl, -alpha_rl, Fz_rl)
            Fx_rr, Fy_rr = mf52_pure(tir_r, kappa_rr, -alpha_rr, Fz_rr)

    elif settings["tyre_model"]["model"] == "linear":
        from models.tyres.linear import linear_tyre_forces
        Kx_f = veh["tyres"]["front"]["K_x0"]
        Ky_f = veh["tyres"]["front"]["K_y0"]
        Kx_r = veh["tyres"]["rear"]["K_x0"]
        Ky_r = veh["tyres"]["rear"]["K_y0"]

        Fx_fl, Fy_fl = linear_tyre_forces(kappa_fl, alpha_fl, Fz_fl, Kx_f, Ky_f)
        Fx_fr, Fy_fr = linear_tyre_forces(kappa_fr, alpha_fr, Fz_fr, Kx_f, Ky_f)
        Fx_rl, Fy_rl = linear_tyre_forces(kappa_rl, alpha_rl, Fz_rl, Kx_r, Ky_r)
        Fx_rr, Fy_rr = linear_tyre_forces(kappa_rr, alpha_rr, Fz_rr, Kx_r, Ky_r)
    elif settings["tyre_model"]["model"] == "simple_pac":
        from models.tyres.simple_pac import simple_pacejka
        Fx_fl, Fy_fl = simple_pacejka( veh["tyres"]["front"],kappa_fl, alpha_fl, Fz_fl)
        Fx_fr, Fy_fr = simple_pacejka( veh["tyres"]["front"],kappa_fr, alpha_fr, Fz_fr)
        Fx_rl, Fy_rl = simple_pacejka( veh["tyres"]["rear"],kappa_rl, alpha_rl, Fz_rl)
        Fx_rr, Fy_rr = simple_pacejka( veh["tyres"]["rear"],kappa_rr, alpha_rr, Fz_rr)

    Fx_fl = out(Fx_fl, "Fx_fl")
    Fx_fr = out(Fx_fr, "Fx_fr")
    Fx_rl = out(Fx_rl, "Fx_rl")
    Fx_rr = out(Fx_rr, "Fx_rr")

    Fy_fl = out(Fy_fl, "Fy_fl")
    Fy_fr = out(Fy_fr, "Fy_fr")
    Fy_rl = out(Fy_rl, "Fy_rl")
    Fy_rr = out(Fy_rr, "Fy_rr")

    # ----------------------------------------------------
    # ROTATE TYRE FORCES INTO VEHICLE BODY FRAME
    # ----------------------------------------------------

    # Front wheels: steering = delta
    c = ca.cos(delta)
    s = ca.sin(delta)

    # Front-left
    Fx_fl_b = out(Fx_fl * c - Fy_fl * s, "Fx_fl_b")
    Fy_fl_b = out(Fx_fl * s + Fy_fl * c, "Fy_fl_b")

    # Front-right
    Fx_fr_b = out(Fx_fr * c - Fy_fr * s, "Fx_fr_b")
    Fy_fr_b = out(Fx_fr * s + Fy_fr * c, "Fy_fr_b")

    # Rear wheels: delta = 0
    Fx_rl_b = out(Fx_rl, "Fx_rl_b")
    Fy_rl_b = out(Fy_rl, "Fy_rl_b")

    Fx_rr_b = out(Fx_rr, "Fx_rr_b")
    Fy_rr_b = out(Fy_rr, "Fy_rr_b")

    # ----------------------------------------------------
    # AXLE FORCES IN BODY FRAME
    # ----------------------------------------------------
    Fxf_axle = out(Fx_fl_b + Fx_fr_b, "Fxf_axle")
    Fxr_axle = out(Fx_rl_b + Fx_rr_b, "Fxr_axle")

    Fyf_axle = out(Fy_fl_b + Fy_fr_b, "Fyf_axle")
    Fyr_axle = out(Fy_rl_b + Fy_rr_b, "Fyr_axle")

    # ----------------------------------------------------
    # VEHICLE DYNAMICS
    # ----------------------------------------------------
    Fx_total = out(Fxf_axle + Fxr_axle - F_drag, "Fx_total")
    Fy_total = out(Fyf_axle + Fyr_axle, "Fy_total")

    if settings["vehicle_dynamics"]["longitudinal_dynamics"]:
        v_dot = out(Fx_total/m + r*vy, "v_dot")
    else:
        v_dot = out(0.0, "v_dot")

    s_dot  = out(v, "s_dot")
    vy_dot = out(Fy_total/m - r*v, "vy_dot")

    Mz = out(Fyf_axle*lf - Fyr_axle*lr, "Mz")

    r_dot = out(Mz / Iz, "r_dot")

    w_fl_dot = out((T_fl - Fx_fl * roll_rad_f) / Iyy_whl_f, "w_fl_dot")
    w_fr_dot = out((T_fr - Fx_fr * roll_rad_f) / Iyy_whl_f, "w_fr_dot")
    w_rl_dot = out((T_rl - Fx_rl * roll_rad_r) / Iyy_whl_r, "w_rl_dot")
    w_rr_dot = out((T_rr - Fx_rr * roll_rad_r) / Iyy_whl_r, "w_rr_dot")


    # State derivative
    x_dot = ca.vertcat(
        s_dot, v_dot, vy_dot, r_dot,
        w_fl_dot, w_fr_dot, w_rl_dot, w_rr_dot
    )

    selected_vars = resolve_output_selection(settings)
    out = {var: all_vars[var] for var in selected_vars}

    return {"x": x, "u": u, "p": p,"p_names": p_names, "x_dot": x_dot,
            "out": out,  "out_names": selected_vars, "all_vars": all_vars}




