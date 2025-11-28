import os
import yaml
from pathlib import Path
import os
from typing import Any, Dict
import casadi as ca
import numpy as np

BASE_DIR = Path(__file__).resolve().parent.parent

def make_veh_sym(veh_num, sym_keys):
    """
    Build a unified vehicle dictionary with symbolic and numeric parameters.

    veh_params: dict
        Loaded YAML parameters (nested).
    symbolic_keys: list of str
        e.g. ["brakes.bbal", "powertrain.max_torque"]

    Returns:
    --------
    veh_all : dict
        Same structure as veh_params, but symbolic keys replaced with MX symbols.

    p : MX vector
        CasADi vector of all symbolic parameters.
    p_names : list
        Names in same order as p.
    """

    veh_all = {}
    p_syms = []
    p_names = []

    def recurse(node, prefix=""):
        out = {}

        for key, value in node.items():
            full_key = f"{prefix}.{key}" if prefix else key

            # nested dict
            if isinstance(value, dict):
                out[key] = recurse(value, full_key)
                continue

            # symbolic parameter
            if full_key in sym_keys:
                sym = ca.MX.sym(full_key.replace(".", "_"))
                out[key] = sym
                p_syms.append(sym)
                p_names.append(full_key)
            else:
                out[key] = value

        return out

    veh_all = recurse(veh_num)
    p = ca.vertcat(*p_syms) if p_syms else ca.MX()

    return veh_all, p, p_names

def load_vehicle_parameters(yaml_path: str):
    """
    Modular loader for vehicle YAML files.
    Automatically handles any new categories added to the YAML.
    Only special-cases: tyres, aero fallbacks, file path resolution.
    """

    if not os.path.isfile(yaml_path):
        raise FileNotFoundError(f"Vehicle YAML not found: {yaml_path}")

    with open(yaml_path, "r") as f:
        data = yaml.safe_load(f)

    veh = {}

    # Copy top-level simple fields automatically
    for key in ["name", "type"]:
        if key in data:
            veh[key] = data[key]

    # ----------------------------------------------------------------------
    # 1. TYRES → special handling because we load .tir files and resolve path
    # ----------------------------------------------------------------------
    tyres = {}
    tyre_dir = BASE_DIR / "data" / "tyres"

    for axle in ["front", "rear"]:
        tnode = data["tyres"][axle]

        # Extract the TIR file path (required)
        tir_filename = tnode["tir_file"]
        tir_path = tyre_dir / tir_filename

        # Load .tir file
        tir_data = load_tir(tir_path)

        # Start tyre dictionary with TIR content
        tyre_dict = {"tir": tir_data, "tir_file": tir_filename}

        # Add all other parameters in YAML automatically
        for key, value in tnode.items():
            if key == "tir_file":
                continue  # skip, already handled
            tyre_dict[key] = value

        tyres[axle] = tyre_dict

        veh["tyres"] = tyres

    # ----------------------------------------------------------------------
    # 2. AERO → allow CzA shorthand fallback
    # ----------------------------------------------------------------------
    if "aero" in data:
        aero_data = data["aero"]
        aero = {}

        # regular fields
        for k, v in aero_data.items():
            if k not in ["CzA"]:  # CzA needs special fallback
                aero[k] = float(v)

        # fallback: if CzAF/CzAR missing, use CzA for both
        if "CzAF" not in aero:
            aero["CzAF"] = float(aero_data.get("CzA", 0.0))/2
        if "CzAR" not in aero:
            aero["CzAR"] = float(aero_data.get("CzA", 0.0))/2

        veh["aero"] = aero

    # ----------------------------------------------------------------------
    # 3. OTHER CATEGORIES → loaded WITHOUT modification
    # ----------------------------------------------------------------------
    special_keys = {"tyres", "aero", "name", "type"}

    for key, value in data.items():
        if key in special_keys:
            continue  # already handled

        # anything else is copied verbatim
        veh[key] = value

    return veh

def extract_param_vector(veh, p_names):
    """
    Given:
        veh      : nested vehicle dictionary (with both numeric + symbolic entries)
        p_names  : list of parameter names like "brakes.bbal"

    Returns:
        p_vec (np.ndarray): numerical values for symbolic parameters in correct order.
    """

    def get_nested_value(d, key_path):
        """Traverse nested dict using dot-key path."""
        keys = key_path.split(".")
        value = d
        for k in keys:
            if k not in value:
                raise KeyError(f"Parameter '{key_path}' not found in vehicle data.")
            value = value[k]
        return value

    p_values = []
    for name in p_names:
        val = get_nested_value(veh, name)

        # Make sure it's numeric
        if isinstance(val, (float, int, np.ndarray)):
            p_values.append(val)
        else:
            raise TypeError(
                f"Parameter '{name}' has non-numeric value {val}. "
                "Something is wrong with symbolic parameter injection."
            )

    return np.array(p_values, dtype=float)

def _parse_value(raw: str) -> Any:
    """
    Parse a single value from a .tir file:
    - Strip whitespace
    - Try to convert to float
    - If quoted string, strip outer quotes
    - Otherwise return as string
    """
    s = raw.strip()
    if not s:
        return ""

    # Remove trailing commas if any (defensive)
    if s.endswith(","):
        s = s[:-1].strip()

    # Quoted string (single or double)
    if (s.startswith("'") and s.endswith("'")) or (s.startswith('"') and s.endswith('"')):
        return s[1:-1]

    # Try numeric
    try:
        return float(s)
    except ValueError:
        return s

def load_tir(path: str) -> Dict[str, Dict[str, Any]]:
    """
    Load a .tir (Pacejka / MF5.2 / PAC2002) tyre property file into a nested dict.

    Structure of the returned dict:
        {
            "MDI_HEADER": { ... },
            "UNITS": { ... },
            "MODEL": { ... },
            "DIMENSION": { ... },
            ...
        }

    - Keys within each section are parameter names (e.g. PCX1, PDX1, ...).
    - Lines without '=' in a section (e.g. SHAPE numeric tables) are stored
      under section_dict["_data"] as a list of rows (each row is a list of parsed values).
    - Comment-only lines and '$' comments are ignored.
    """
    if not os.path.isfile(path):
        raise FileNotFoundError(f"TIR file not found: {path}")

    sections: Dict[str, Dict[str, Any]] = {}
    current_section = None

    with open(path, "r", encoding="utf-8", errors="ignore") as f:
        for raw_line in f:
            line = raw_line.strip()

            # Skip empty lines
            if not line:
                continue

            # Skip full-line comments starting with '$'
            if line.startswith("$"):
                continue

            # Section header [SECTION_NAME]
            if line.startswith("[") and "]" in line:
                sec_name = line[1: line.index("]")].strip()
                current_section = sec_name
                if sec_name not in sections:
                    sections[sec_name] = {}
                # Ensure _data exists for possible table rows
                if "_data" not in sections[sec_name]:
                    sections[sec_name]["_data"] = []
                continue

            # If no current section, ignore (shouldn't happen in valid .tir)
            if current_section is None:
                continue

            # Handle brace-style comment tags {something}
            if line.startswith("{") and line.endswith("}"):
                # Store as meta info if you want; for now, keep under "_meta"
                sec = sections[current_section]
                meta = sec.get("_meta", [])
                meta.append(line[1:-1].strip())
                sec["_meta"] = meta
                continue

            # Remove inline comments starting with '$'
            if "$" in line:
                line, _ = line.split("$", 1)
                line = line.rstrip()
                if not line:
                    continue

            # If line contains '=', it's a key-value pair
            if "=" in line:
                key_part, val_part = line.split("=", 1)
                key = key_part.strip()
                val_str = val_part.strip()

                # Some lines like "(COMMENTS)" have parentheses; we ignore them here
                if not key:
                    continue

                value = _parse_value(val_str)

                sec = sections[current_section]
                sec[key] = value
            else:
                # Otherwise, treat it as a data row (e.g. [SHAPE] numeric table)
                tokens = line.split()
                row: list[Any] = []
                for tok in tokens:
                    row.append(_parse_value(tok))

                if row:
                    sections[current_section]["_data"].append(row)

    # Clean up: if a section has no data rows, remove the empty "_data" list
    for sec_name, sec in sections.items():
        if "_data" in sec and not sec["_data"]:
            del sec["_data"]

    return sections
