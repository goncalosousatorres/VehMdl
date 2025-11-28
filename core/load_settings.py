import os
import yaml


DEFAULTS = {
    "vehicle_dynamics": {
        "weight_transfer": True,
        "roll": False,
        "pitch": False,
        "aero": True,
    },
    "tyre_model": {
        "model": "MF52",
        "pure_slip": False,
        "combined_slip": True,
        "camber_effect": True,
    },
    "simulation": {
        "integrator": "RK4",
        "dt": 0.001,
        "output_every": 1,
    },
    "numerics": {
        "jacobian": "auto",
        "regularization": 1e-8,
        "enforce_bounds": False,
    }
}


def deep_update(base, updates):
    """Recursively update nested dicts."""
    for k, v in updates.items():
        if isinstance(v, dict) and isinstance(base.get(k), dict):
            deep_update(base[k], v)
        else:
            base[k] = v
    return base


def load_model_settings(yaml_path: str):
    """
    Load model settings from YAML with default fallbacks.

    Returns structure:
    {
        "vehicle_dynamics": {...},
        "tyre_model": {...},
        "simulation": {...},
        "numerics": {...}
    }
    """

    if not os.path.isfile(yaml_path):
        raise FileNotFoundError(f"Settings YAML not found: {yaml_path}")

    with open(yaml_path, "r") as f:
        data = yaml.safe_load(f)

    # Start from defaults
    settings = DEFAULTS.copy()
    # Recursive update with user file
    settings = deep_update(settings, data)

    return settings
