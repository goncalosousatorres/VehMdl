import casadi as ca

G = 9.81


def _cg_height(geom):
    for key in ("hCG", "h_cg"):
        if key in geom:
            return geom[key]
    raise KeyError("geometry.hCG (or geometry.h_cg) is required for load transfer.")


def smooth_pos(x, eps):
    """Smooth max(x, 0): ~x for x >> eps, ~eps/2 at x = 0, -> 0 for x << 0."""
    return 0.5 * (x + ca.sqrt(x * x + eps * eps))


def compute_vertical_loads(veh, F_down_f, F_down_r, ax, ay, settings, out):
    """
    Static + aero + quasi-static longitudinal and lateral load transfer.

    ax, ay : CG accelerations in the body frame [m/s^2] (ax > 0 forward,
             ay > 0 to the left). In the GGV/acceleration-envelope scripts these
             are decision variables tied to the resulting accelerations by an
             equality constraint (no algebraic loop inside the model).

    Lateral transfer is split front/rear by roll stiffness (suspension.k_roll_f /
    k_roll_r) if given, otherwise by static+aero axle load share (same fallback
    as models/planar/doubletrack). No roll-centre / unsprung-mass terms.

    Returns raw wheel loads (can go negative = wheel lift) and smoothed,
    strictly positive loads for the tyre model. Constrain the raw loads to be
    >= 0 in the optimisation if wheel lift must be excluded.
    """
    vd = settings["vehicle_dynamics"]
    m = veh["mass"]["m"]
    geom = veh["geometry"]
    lf = geom["xCG"]
    l = geom["l"]
    lr = l - lf
    tf, tr = geom["tf"], geom["tr"]

    # Static + aero axle loads (aero sign convention: see doubletrack/aero.py)
    Fz_f = m * G * lr / l + F_down_f
    Fz_r = m * G * lf / l + F_down_r

    # Longitudinal load transfer
    if vd.get("long_weight_transfer", True):
        h = _cg_height(geom)
        dFz_long = out(m * ax * h / l, "dFz_long")
        Fz_f = Fz_f - dFz_long
        Fz_r = Fz_r + dFz_long

    Fz_f = out(Fz_f, "Fz_f_axle")
    Fz_r = out(Fz_r, "Fz_r_axle")

    # Lateral load transfer: ay > 0 (left) loads the right-hand wheels
    if vd.get("weight_transfer", True):
        h = _cg_height(geom)
        M_roll = m * ay * h
        susp = veh.get("suspension", {})
        if "k_roll_f" in susp and "k_roll_r" in susp:
            share_f = susp["k_roll_f"] / (susp["k_roll_f"] + susp["k_roll_r"])
        else:
            share_f = Fz_f / (Fz_f + Fz_r)
        dFz_f = out(M_roll * share_f / tf, "dFz_lat_f")
        dFz_r = out(M_roll * (1.0 - share_f) / tr, "dFz_lat_r")
    else:
        dFz_f = 0.0
        dFz_r = 0.0

    raw = {
        "fl": out(Fz_f / 2 - dFz_f / 2, "Fz_raw_fl"),
        "fr": out(Fz_f / 2 + dFz_f / 2, "Fz_raw_fr"),
        "rl": out(Fz_r / 2 - dFz_r / 2, "Fz_raw_rl"),
        "rr": out(Fz_r / 2 + dFz_r / 2, "Fz_raw_rr"),
    }

    eps = float(settings.get("numerics", {}).get("Fz_smooth_eps", 50.0))
    tyre = {n: out(smooth_pos(raw[n], eps), f"Fz_{n}") for n in raw}

    return raw, tyre
