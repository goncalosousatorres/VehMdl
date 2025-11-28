import yaml
from pathlib import Path
import casadi as ca

def load_output_groups(path=None):
    if path is None:
        path = Path(__file__).resolve().parent.parent / "data" / "settings" / "output_groups.yaml"

    with open(path, "r") as f:
        return yaml.safe_load(f)

def resolve_output_selection(settings):
    output_groups = load_output_groups()
    selected = set()

    groups = settings["outputs"].get("groups", {})
    vars_explicit = settings["outputs"].get("vars", [])

    # 1. Add whole groups
    for group_name, enabled in groups.items():
        if enabled:
            if group_name not in output_groups:
                raise KeyError(f"Output group '{group_name}' not in output_groups.yaml")
            for var in output_groups[group_name]:
                selected.add(var)

    # 2. Add explicit variables (even if group disabled)
    for var in vars_explicit:
        selected.add(var)

    return sorted(selected)

def make_output_functions(model):
    x = model["x"]
    u = model["u"]
    p = model["p"]

    outputs = model["out"]          # dict: name -> expression
    out_names = model["out_names"]   # list of names in correct order

    out_functions = {}

    for name in out_names:
        expr = outputs[name]
        func = ca.Function(
            f"out_{name}",
            [x, u, p],
            [expr]
        )
        out_functions[name] = func

    return out_functions