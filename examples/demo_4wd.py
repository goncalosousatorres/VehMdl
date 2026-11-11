"""
Placeholder 4WD vehicle + settings for the slip-ratio double-track model.

NOT a real car: round numbers chosen only so the model builds and solves
without the (gitignored) data/ folder. Replace with your own YAML for results.
"""

DEMO_VEHICLE = {
    "name": "demo_4wd",
    "mass": {"m": 1800.0, "Iz": 3000.0},
    "geometry": {"xCG": 1.40, "l": 2.90, "tf": 1.60, "tr": 1.60, "hCG": 0.50},
    "suspension": {"k_roll_f": 60000.0, "k_roll_r": 50000.0},
    # Sign convention required by models/planar/doubletrack/aero.py:
    # F_drag = -0.5 rho CxA v^2 is SUBTRACTED from Fx, and
    # F_down = -0.5 rho CzA v^2 is ADDED to Fz  -> both coefficients negative.
    "aero": {"CxA": -0.70, "CzAF": -0.10, "CzAR": -0.10},
    "tyres": {
        "front": {"roll_rad": 0.33, "mu_x": 1.10, "mu_y": 1.05,
                  "K_x0": 90000.0, "C_x": 1.6, "E_x": 0.0,
                  "K_y0": 70000.0, "C_y": 1.3, "E_y": 0.0},
        "rear":  {"roll_rad": 0.33, "mu_x": 1.10, "mu_y": 1.05,
                  "K_x0": 90000.0, "C_x": 1.6, "E_x": 0.0,
                  "K_y0": 80000.0, "C_y": 1.3, "E_y": 0.0},
    },
}

DEMO_SETTINGS = {
    "symbolic_parameters": [],
    "vehicle_dynamics": {
        "aero": True,
        "weight_transfer": True,
        "long_weight_transfer": True,
    },
    # Pure slip + friction-ellipse constraint in the optimiser (smooth equivalent
    # of simple_pac combined clipping), see acc_envelope_dt_kappa.py.
    "tyre_model": {"model": "simple_pac", "combined_slip": False},
    "numerics": {"Fz_smooth_eps": 50.0},
}

# Per-wheel actuator limits (in-wheel motor + friction brake), per axle.
DEMO_WHEEL_LIMITS = {
    "front": {"T_drive_max": 1200.0, "T_brake_max": 3000.0, "P_drive_max": 150e3},
    "rear":  {"T_drive_max": 1200.0, "T_brake_max": 2500.0, "P_drive_max": 150e3},
}
