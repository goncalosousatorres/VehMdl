import numpy as np
import matplotlib.pyplot as plt

from models.planar.doubletrack.planar_doubletrack import build_planar_doubletrack_model
from simulation.ODESimulator import ODESimulator

from utils.plot_utils import plot_states, plot_inputs
from core.parameters import load_vehicle_parameters, extract_param_vector
from core.load_settings import load_model_settings
from core.outputs import make_output_functions
from simulation.steady_state_solver import solve_steady_state

# -----------------------------
# Vehicle Parameters
veh = load_vehicle_parameters("data/vehicles/my_vehicle.yaml")

# -----------------------------
# Model Settings
settings = load_model_settings("data/settings/model_settings.yaml")

# -----------------------------
# Build Vehicle Model

model = build_planar_doubletrack_model(veh, settings)

p_vec = extract_param_vector(veh, model["p_names"])

v_ref = 20.0
R     = 100.0
roll_rad_f = veh['tyres']['front']['roll_rad']

ss = solve_steady_state(
    model=model,
    params=p_vec,

    # Fix arc length and speed only
    x_fixed={"s": 0.0, "v": v_ref, "r": v_ref/R},

    # Inputs are free
    u_fixed={},

    # Unknown states and inputs
    x_unknown=["vy", "w_fl", "w_fr", "w_rl", "w_rr"],
    u_unknown=["delta", "r_pedal"],

    # Steady-state dynamic conditions (one eq per state)
    zero_derivatives=["v", "vy", "r", "w_fl", "w_fr", "w_rl", "w_rr"],

    # Geometric steady-state condition: curvature constraint
    extra_constraints=[
    ],

    initial_guess = {
        "vy": 0.1,
        "w_fl": v_ref / roll_rad_f,
        "w_fr": v_ref / roll_rad_f,
        "w_rl": v_ref / roll_rad_f,
        "w_rr": v_ref / roll_rad_f,
        "delta": np.arctan(veh["geometry"]["l"]/R),
        "r_pedal": 0.2,
    }
)

print("Steady state solution:")
print("x =", ss["x"])
print("u =", ss["u"])
print(f"\nDesired yaw rate: {v_ref/R:.4f} rad/s")
print(f"Achieved yaw rate: {ss['x'][ss['x_names'].index('r')]:.4f} rad/s")
print(f"Steering angle: {ss['u'][ss['u_names'].index('delta')]:.4f} rad ({np.degrees(ss['u'][ss['u_names'].index('delta')]):.2f} deg)")