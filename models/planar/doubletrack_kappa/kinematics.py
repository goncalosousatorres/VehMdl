import casadi as ca

WHEELS = ("fl", "fr", "rl", "rr")


def wheel_positions(veh):
    """Contact-point positions (x forward, y left) relative to the CG."""
    lf = veh["geometry"]["xCG"]
    lr = veh["geometry"]["l"] - lf
    tf = veh["geometry"]["tf"]
    tr = veh["geometry"]["tr"]

    return {
        "fl": ( lf,  tf / 2),
        "fr": ( lf, -tf / 2),
        "rl": (-lr,  tr / 2),
        "rr": (-lr, -tr / 2),
    }


def wheel_steer_angles(delta_f, delta_r):
    """Per-wheel steer angle. Parallel steer per axle (no Ackermann, no toe)."""
    return {"fl": delta_f, "fr": delta_f, "rl": delta_r, "rr": delta_r}


def wheel_frame_velocities(x, positions, steer, out):
    """
    Contact-point velocity, first in the body frame, then rotated into each
    wheel's own frame (x along the wheel heading).

        vx_b = vx - r*y_i          vy_b = vy + r*x_i
        vx_w =  vx_b cos(d) + vy_b sin(d)
        vy_w = -vx_b sin(d) + vy_b cos(d)
    """
    vx, vy, r = x[1], x[2], x[3]

    vx_w, vy_w = {}, {}
    for name in WHEELS:
        xi, yi = positions[name]
        d = steer[name]

        vx_b = out(vx - r * yi, f"vx_b_{name}")
        vy_b = out(vy + r * xi, f"vy_b_{name}")

        vx_w[name] = out( vx_b * ca.cos(d) + vy_b * ca.sin(d), f"vx_w_{name}")
        vy_w[name] = out(-vx_b * ca.sin(d) + vy_b * ca.cos(d), f"vy_w_{name}")

    return vx_w, vy_w


def slip_angles(vx_w, vy_w, out):
    """
    alpha = -atan2(vy_w, vx_w)

    Same convention as models/planar/doubletrack (alpha = delta - atan2(vy, vx)):
    positive alpha -> positive Fy for the tyre models in models/tyres.
    Assumes forward rolling (vx_w > 0).
    """
    return {n: out(-ca.atan2(vy_w[n], vx_w[n]), f"alpha_{n}") for n in WHEELS}


def wheel_speeds(kappa, vx_w, veh, out):
    """
    Wheel angular speed implied by the commanded slip ratio:
        kappa = (w R - vx_w) / vx_w   ->   w = vx_w (1 + kappa) / R
    Used for reporting and for motor speed/power limits.
    """
    R = {"fl": veh["tyres"]["front"]["roll_rad"], "fr": veh["tyres"]["front"]["roll_rad"],
         "rl": veh["tyres"]["rear"]["roll_rad"],  "rr": veh["tyres"]["rear"]["roll_rad"]}
    return {n: out(vx_w[n] * (1.0 + kappa[n]) / R[n], f"w_{n}") for n in WHEELS}
