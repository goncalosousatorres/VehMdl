import casadi as ca
from core.parameters import make_veh_sym
from core.outputs import resolve_output_selection

from models.planar.singletrack.core import (
    build_states,
    build_inputs,
    make_out_collector,
)
from models.planar.singletrack.kinematics import (
    wheel_positions,
    wheel_velocities,
    slip_angles,
    slip_ratios,
)
from models.planar.singletrack.aero import compute_aero
from models.planar.singletrack.vertical_loads import compute_vertical_loads
from models.planar.singletrack.tyre_forces import compute_tyre_forces
from models.planar.singletrack.powertrain import compute_powertrain
from models.planar.singletrack.dynamics import compute_dynamics


def build_planar_singletrack_model(veh_num, settings):
    """
    Planar single-track 3DOF model with wheel rotational dynamics.

    States:
        x = [s, v, vy, r, w_f, w_r]

    Inputs:
        u = [delta, r_pedal]
    """
    # --------------------------
    # 1. Parameters
    # --------------------------
    symbolic_keys = settings["symbolic_parameters"]
    veh, p, p_names = make_veh_sym(veh_num, symbolic_keys)

    # --------------------------
    # 2. States
    # --------------------------
    x = build_states()
    s, v, vy, r, w_f, w_r = (
        x[0],
        x[1],
        x[2],
        x[3],
        x[4],
        x[5],
    )

    # --------------------------
    # 3. Inputs
    # --------------------------
    u = build_inputs()
    delta, r_pedal = u[0], u[1]

    # --------------------------
    # 4. Collector
    # --------------------------
    out, all_vars = make_out_collector()

    # --------------------------
    # Basic kinematic quantities
    # --------------------------
    v_safe = out(ca.sqrt(v * v + 1e-6), "v_safe")
    beta   = out(ca.atan2(vy, v_safe), "beta")
    v_mag  = out(ca.sqrt(v * v + vy * vy), "v_mag")

    # --------------------------
    # KINEMATICS
    # --------------------------
    positions = wheel_positions(veh)
    vx_i, vy_i = wheel_velocities(x, positions, out)
    alpha_i = slip_angles(vx_i, vy_i, delta, out)               # keys: "f", "r"
    kappa_i = slip_ratios(x, vx_i, veh, settings, out)          # keys: "f", "r"

    # --------------------------
    # AERODYNAMICS
    # --------------------------
    F_drag, F_down_f, F_down_r = compute_aero(x, veh, settings, out)

    # --------------------------
    # LATERAL ACCELERATION ESTIMATE (for load transfer)
    # --------------------------
    ay = out(v * r, "ay_ss")  # small sideslip assumption

    # --------------------------
    # VERTICAL LOADS
    # --------------------------
    Fz_dict = compute_vertical_loads(
        veh, F_down_f, F_down_r, ay, settings, out
    )  # keys: "f", "r"

    # --------------------------
    # TYRE FORCES
    # --------------------------
    Fx_wheel, Fy_wheel, Fx_body, Fy_body = compute_tyre_forces(
        kappa_i,
        alpha_i,
        Fz_dict,
        veh,
        settings,
        delta,
        out,
    )  # keys: "f", "r"

    # --------------------------
    # POWERTRAIN
    # --------------------------
    pt = compute_powertrain(x, u, veh, settings, out, Fx_wheel)

    T_f = pt["T_f"]
    T_r = pt["T_r"]

    # --------------------------
    # DYNAMICS
    # --------------------------
    x_dot = compute_dynamics(
        x,
        veh,
        settings,
        Fx_wheel,
        Fy_wheel,   # wheel-frame
        Fx_body,
        Fy_body,    # body-frame
        F_drag,
        T_f,
        T_r,
        out,
    )

    # --------------------------
    # OUTPUT SELECTION
    # --------------------------
    #selected_vars = resolve_output_selection(settings)
    selected_vars = []
    out_selected = {var: all_vars[var] for var in selected_vars}

    return {
        "x": x,
        "u": u,
        "p": p,
        "p_names": p_names,
        "x_dot": x_dot,
        "out": out_selected,
        "out_names": selected_vars,
        "all_vars": all_vars,
    }
