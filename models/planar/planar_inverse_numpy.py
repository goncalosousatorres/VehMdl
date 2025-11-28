# ============================================================
#   PLANAR INVERSE DYNAMICS (NUMPY VERSION)
#
#   This module computes:
#       - Slip angles (kinematics)
#       - Fx_total (inverse longitudinal force)
#       - Fyf_inv, Fyr_inv (inverse lateral forces)
#
#   Inputs:
#       v, vy, r          : body-frame velocities and yaw rate
#       v_dot, vy_dot     : measured longitudinal and lateral acc
#       r_dot             : measured yaw acceleration
#       delta             : steering angle
#       params            : dict with m, Iz, lf, lr, CdA, rho
#
#   Perfect for telemetry post-processing.
# ============================================================

import numpy as np


# ------------------------------------------------------------
# Slip Angles (scalar or array)
# ------------------------------------------------------------
def compute_slip_angles_numpy(v, vy, r, delta, lf, lr):
    """
    Returns:
        alpha_f, alpha_r

    Works for scalars or numpy arrays.
    """
    v_safe = np.sqrt(v*v + 1e-6)

    alpha_f = -delta + np.arctan((vy + lf * r) / v_safe)
    alpha_r = np.arctan((vy - lr * r) / v_safe)

    return alpha_f, alpha_r


# ------------------------------------------------------------
# Inverse Dynamics Forces (scalar or array)
# ------------------------------------------------------------
def compute_inverse_forces_numpy(v, vy, r,
                                 v_dot, vy_dot, r_dot,
                                 delta, params):
    """
    Compute inverse tyre forces from Newton–Euler equations.

    Inputs:
        v, vy, r       : states
        v_dot          : longitudinal acceleration [m/s^2]
        vy_dot         : lateral acceleration [m/s^2]
        r_dot          : yaw acceleration [rad/s^2]
        delta          : steering angle
        params         : dict with:
                           m, Iz, lf, lr, CxA, rho

    Outputs:
        Fx_total, Fyf_inv, Fyr_inv, alpha_f, alpha_r
    """

    m   = params['m']
    Iz  = params['Iz']
    lf  = params['lf']
    lr  = params['lr']
    CdA = params['CxA']
    rho = params['rho']

    # ----------------------------------------
    # Slip angles (kinematic)
    # ----------------------------------------
    alpha_f, alpha_r = compute_slip_angles_numpy(v, vy, r, delta, lf, lr)

    # ----------------------------------------
    # Longitudinal inverse dynamics
    # Fx_total = m * v_dot + F_drag
    # ----------------------------------------
    F_drag = 0.5 * rho * CdA * (v * v)
    Fx_total = m * v_dot + F_drag

    # ----------------------------------------
    # Lateral inverse dynamics (2×2 system)
    # ----------------------------------------
    # LHS:
    #   Fyf*cos(delta) + Fyr = m*(vy_dot + r*v)
    #   lf*Fyf - lr*Fyr = Iz*r_dot
    #
    # Solve for Fyf, Fyr
    # ----------------------------------------
    A = m * (vy_dot + r * v)   # total lateral force required
    den = lf + lr * np.cos(delta)

    # Avoid division by zero if steering = ±90°
    den = np.where(np.abs(den) < 1e-6, 1e-6, den)

    Fyf_inv = (A * lr + Iz * r_dot) / den
    Fyr_inv = (A * lf - Iz * r_dot * np.cos(delta)) / den

    return Fx_total, Fyf_inv, Fyr_inv, alpha_f, alpha_r
