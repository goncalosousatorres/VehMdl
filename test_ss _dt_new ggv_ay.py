import numpy as np
import matplotlib.pyplot as plt

from models.planar.doubletrack.planar_doubletrack_new import build_planar_doubletrack_model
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

v_ref = 10

roll_rad_f = veh['tyres']['front']['roll_rad']
roll_rad_r = veh['tyres']['rear']['roll_rad']

ay_tgt = 9

ss = solve_steady_state(
                    model=model,
                    params=p_vec,

                    x_fixed={"s": 0.0,"v": v_ref, "r": ay_tgt/v_ref},
                    u_fixed={"r_pedal": 0},

                    x_unknown=["vy", "w_fl", "w_fr", "w_rl", "w_rr"],
                    u_unknown=["delta"],

                    zero_derivatives=["vy", "r", "w_fl", "w_fr", "w_rl", "w_rr"],

                    extra_constraints=[
                    ],

                    initial_guess={
                        "vy": 0.1,
                        "r": 0,
                        "w_fl": v_ref / roll_rad_f,
                        "w_fr": v_ref / roll_rad_f,
                        "w_rl": v_ref / roll_rad_r,
                        "w_rr": v_ref / roll_rad_r,
                        "delta": 0.01,
                    }
                )

print("Steady state solution:")
print("x =", ss["x"])
print("u =", ss["u"])
print(f"\nDesired yaw rate: {ay_tgt/v_ref:.4f} rad/s")
print(f"Achieved yaw rate: {ss['x'][ss['x_names'].index('r')]:.4f} rad/s")
print(f"Steering angle: {ss['u'][ss['u_names'].index('delta')]:.4f} rad ({np.degrees(ss['u'][ss['u_names'].index('delta')]):.2f} deg)")
