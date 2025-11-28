import casadi as ca

def linear_tyre_forces(kappa, alpha, Fz, Cx, Cy):
    """
    Simple linear tyre model:
        Fx = Cx * kappa
        Fy = Cy * alpha

    Inputs:
        kappa  : slip ratio (MX / float)
        alpha  : slip angle (rad)
        Fz     : vertical load (not used here but kept for compatibility)
        Cx, Cy : stiffness values (numeric or symbolic)

    Returns:
        Fx, Fy
    """
    Fx = 0 # Cx * kappa
    Fy = Cy * alpha
    return Fx, Fy
