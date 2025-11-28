import casadi as ca

def simple_pacejka_longitudinal(params, kappa, Fz):
    """
    kappa: longitudinal slip [-]
    Fz:    normal load [N]
    params: dict with keys:
        'mu_x'   : peak longitudinal friction coefficient
        'K_x0'   : small-slip longitudinal stiffness [N]
        'C_x'    : shape factor (e.g. 1.6–1.8)
        'E_x'    : curvature factor (can be 0.0 to start)
    """
    mu_x = params['mu_x']
    Kx0  = params['K_x0']
    Cx   = params.get('C_x', 1.7)
    Ex   = params.get('E_x', 0.0)

    D = mu_x * Fz
    D_safe = D + (ca.fabs(D) < 1e-6) * 1e-6

    B = Kx0 / (Cx * D_safe)

    Fx = pacejka_BCDE(kappa, B, Cx, D, Ex)
    return Fx

def simple_pacejka_lateral(params, alpha, Fz, side_sign=1.0):
    """
    alpha: slip angle [rad]
    Fz:    normal load [N]
    params: dict with keys:
        'mu_y'   : peak lateral friction coefficient
        'K_y0'   : small-angle cornering stiffness [N/rad]
        'C_y'    : shape factor (e.g. 1.3–1.5)
        'E_y'    : curvature factor (can be 0.0 to start)
    side_sign: +1 for left wheel, -1 for right wheel (vehicle coords)
    """
    mu_y = params['mu_y']
    Ky0  = params['K_y0']
    Cy   = params.get('C_y', 1.3)
    Ey   = params.get('E_y', 0.0)

    D = mu_y * Fz
    # Avoid division by ~0 if Fz ~ 0
    D_safe = D + (ca.fabs(D) < 1e-6) * 1e-6

    B = Ky0 / (Cy * D_safe)

    Fy = pacejka_BCDE(alpha, B, Cy, D, Ey)
    return side_sign * Fy



def simple_pacejka(tyre_params, kappa, alpha, Fz):
    """
    Simple Pacejka tyre model for longitudinal and lateral forces.

    tyre_params: dict with keys for longitudinal and lateral params:
        'mu_x', 'K_x0', 'C_x', 'E_x'  for longitudinal
        'mu_y', 'K_y0', 'C_y', 'E_y'  for lateral
    kappa: longitudinal slip [-]
    alpha: slip angle [rad]
    Fz: normal load [N]
    side_sign: +1 for left wheel, -1 for right wheel (vehicle coords)

    Returns:
        Fx, Fy
    """
    Fx = simple_pacejka_longitudinal(tyre_params, kappa, Fz)
    Fy = simple_pacejka_lateral(tyre_params, alpha, Fz)
    return Fx, Fy

def pacejka_BCDE(slip, B, C, D, E=0.0):
    """
    Simplified Pacejka formula:
        F = D * sin( C * atan( B*s - E*(B*s - atan(B*s)) ) )
    slip:  kappa or alpha [rad]
    """
    s = slip
    Bs = B * s
    inner = Bs - E * (Bs - ca.atan(Bs))
    return D * ca.sin(C * ca.atan(inner))


