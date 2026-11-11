import casadi as ca

from models.planar.doubletrack_kappa.kinematics import WHEELS

AXLE = {"fl": "front", "fr": "front", "rl": "rear", "rr": "rear"}


def _tyre_forces_wheel_frame(tyre_params, kappa, alpha, Fz, settings):
    model = settings["tyre_model"]["model"]
    combined = settings["tyre_model"].get("combined_slip", False)

    if model == "MF52":
        from models.tyres.mf52 import mf52_combined, mf52_pure
        f = mf52_combined if combined else mf52_pure
        return f(tyre_params["tir"], kappa, alpha, Fz)
    if model == "simple_pac":
        from models.tyres.simple_pac import simple_pacejka
        return simple_pacejka(tyre_params, kappa, alpha, Fz, combined)
    if model == "linear":
        from models.tyres.linear import linear_tyre_forces
        return linear_tyre_forces(kappa, alpha, Fz, tyre_params["K_x0"], tyre_params["K_y0"])

    raise ValueError(f"Unknown tyre model '{model}'")


def compute_tyre_forces(kappa, alpha, Fz, steer, veh, settings, out):
    """
    Tyre forces in each wheel frame, then rotated into the body frame by that
    wheel's steer angle (front and rear steering).
    """
    Fx_w, Fy_w, Fx_b, Fy_b = {}, {}, {}, {}

    for n in WHEELS:
        Fx, Fy = _tyre_forces_wheel_frame(veh["tyres"][AXLE[n]], kappa[n], alpha[n], Fz[n], settings)
        Fx_w[n] = out(Fx, f"Fx_{n}")
        Fy_w[n] = out(Fy, f"Fy_{n}")

        c, s = ca.cos(steer[n]), ca.sin(steer[n])
        Fx_b[n] = out(Fx * c - Fy * s, f"Fx_b_{n}")
        Fy_b[n] = out(Fx * s + Fy * c, f"Fy_b_{n}")

    return Fx_w, Fy_w, Fx_b, Fy_b
