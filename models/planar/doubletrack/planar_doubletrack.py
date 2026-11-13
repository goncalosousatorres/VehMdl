import casadi as ca
from core.parameters import make_veh_sym
from core.outputs import resolve_output_selection
from models.planar.doubletrack.core import build_states, build_inputs, make_out_collector
from models.planar.doubletrack.kinematics import wheel_positions, wheel_velocities, slip_angles, slip_ratios
from models.planar.doubletrack.aero import compute_aero
from models.planar.doubletrack.vertical_loads import compute_vertical_loads
from models.planar.doubletrack.tyre_forces import compute_tyre_forces
from models.planar.doubletrack.powertrain import compute_powertrain
from models.planar.doubletrack.dynamics import compute_dynamics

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
    x = build_states(veh)

    # unpack for readability
    v, vy, r = x[1], x[2], x[3]

    # --------------------------
    # 3. Inputs
    # --------------------------
    u = build_inputs()
    delta, r_pedal = u[0], u[1]
    Fext_x, Fext_y, Mext_z = u[2], u[3], u[4]
    # --------------------------
    # 3. Helper parameters and constants
    # --------------------------

    # Helper function and variables collection
    out, all_vars = make_out_collector()

    # --------------------------
    # Regularize v
    # --------------------------
    v_safe = out(ca.sqrt(v*v + 1e-6), "v_safe") # assuming v always positive

    # Beta
    beta = out(ca.atan2(vy, v_safe), "beta")
    v_mag = out(ca.sqrt(v*v + vy*vy), "v_mag")

    # --------------------------
    # KINEMATICS
    # --------------------------
    positions = wheel_positions(veh)
    vx_i, vy_i = wheel_velocities(x, positions, out)
    alpha_i = slip_angles(vx_i, vy_i, delta, out)
    kappa_i = slip_ratios(x, vx_i, veh, settings, out)

    # --------------------------
    # AERODYNAMICS
    # --------------------------
    F_drag, F_down_f, F_down_r = compute_aero(x, veh, settings, out)

    # --------------------------
    # LATERAL ACCELERATION ESTIMATE (for weight transfer)
    # --------------------------
    # Approximate a_y in body frame as v * r (small sideslip assumption)
    ay = out(v * r, "ay_ss")

    # --------------------------
    # VERTICAL LOADS (Static + Downforce)
    # --------------------------
    Fz_dict = compute_vertical_loads(veh, F_down_f, F_down_r, ay, settings, out)

    # --------------------------
    # TYRE TANGENTIAL FORCES
    # --------------------------
    Fx_wheel, Fy_wheel, Fx_body, Fy_body = compute_tyre_forces(
        kappa_i,
        alpha_i,
        Fz_dict,
        veh,
        settings,
        delta,
        out
    )

    # --------------------------
    # POWERTRAIN
    # --------------------------
    pt = compute_powertrain(x, u, veh, settings, out)

    # --------------------------
    # DYNAMICS
    # --------------------------
    x_dot = compute_dynamics(
        x=x, veh=veh, settings=settings,
        Fx_wheel=Fx_wheel, Fy_wheel=Fy_wheel,
        Fx_body=Fx_body, Fy_body=Fy_body,
        F_drag=F_drag,
        T_drive_fl=pt["T_drive_fl"],
        T_drive_fr=pt["T_drive_fr"],
        T_drive_ax_r=pt["T_drive_ax_r"],
        T_brk_fl=pt["T_brk_fl"],
        T_brk_fr=pt["T_brk_fr"],
        T_brk_rl=pt["T_brk_rl"],
        T_brk_rr=pt["T_brk_rr"],
        out=out,
        Fext_x=Fext_x, Fext_y=Fext_y, Mext_z=Mext_z
    )

    selected_vars = resolve_output_selection(settings)
    out = {var: all_vars[var] for var in selected_vars}

    return {"x": x, "u": u, "p": p,"p_names": p_names, "x_dot": x_dot,
            "out": out,  "out_names": selected_vars, "all_vars": all_vars}




