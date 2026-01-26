from simulation.optimizer import maximize_ay_at_speed

import numpy as np
from models.planar.doubletrack.planar_doubletrack_new import build_planar_doubletrack_model
from core.parameters import load_vehicle_parameters, extract_param_vector
from core.load_settings import load_model_settings

print("=== Loading model settings ===")
settings = load_model_settings("data/settings/model_settings.yaml")

print("=== Loading vehicle parameters ===")
veh = load_vehicle_parameters("data/vehicles/my_vehicle.yaml")

print("=== Building vehicle model ===")
model = build_planar_doubletrack_model(veh, settings)

p_vec = extract_param_vector(veh, model["p_names"])

v_ref = 30.0  # m/s

ss = maximize_ay_at_speed(model, p_vec, v_ref)

print("Max ay at", v_ref, "m/s:", ss["ay_max"], "m/s^2")
print("Steady state solution:")
print("x =", ss["x"])
print("u =", ss["u"])



