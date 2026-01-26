import casadi as ca

def pacejka_BCDE(slip, B, C, D, E=0.0):
    s = slip
    Bs = B * s
    inner = Bs - E * (Bs - ca.atan(Bs))
    return D * ca.sin(C * ca.atan(inner))

def simple_pacejka_longitudinal(params, kappa, Fz):
    mu_x = params['mu_x']
    Kx0  = params['K_x0']
    Cx   = params['C_x']
    Ex   = params['E_x']

    D = mu_x * Fz
    D_safe = D + (ca.fabs(D) < 1e-6) * 1e-6

    B = Kx0 / (Cx * D_safe)

    Fx = pacejka_BCDE(kappa, B, Cx, D, Ex)
    return Fx


def simple_pacejka_lateral(params, alpha, Fz, side_sign=1.0):
    mu_y = params['mu_y']
    Ky0  = params['K_y0']
    Cy   = params.get('C_y', 1.3)
    Ey   = params.get('E_y', 0.0)

    D = mu_y * Fz
    D_safe = D + (ca.fabs(D) < 1e-6) * 1e-6

    B = Ky0 / (Cy * D_safe)

    Fy = pacejka_BCDE(alpha, B, Cy, D, Ey)
    
    return side_sign * Fy

def apply_combined_slip_scaling(Fx, Fy, mu_x, mu_y, Fz):

    # Avoid divisions by zero
    norm_Fx = Fx / (mu_x * Fz + 1e-6)
    norm_Fy = Fy / (mu_y * Fz + 1e-6)

    r = ca.sqrt(norm_Fx**2 + norm_Fy**2)

    # Scaling factor λ = min(1, 1/r)
    scale = ca.if_else(r <= 1.0, 1.0, 1.0 / r)

    Fx_comb = Fx * scale
    Fy_comb = Fy * scale
    return Fx_comb, Fy_comb


def simple_pacejka(tyre_params, kappa, alpha, Fz, combined):

    # Base pure-slip forces
    Fx = simple_pacejka_longitudinal(tyre_params, kappa, Fz)
    Fy = simple_pacejka_lateral(tyre_params, alpha, Fz)

    if combined:

        Fx_c, Fy_c = apply_combined_slip_scaling(
            Fx, Fy,
            tyre_params['mu_x'],
            tyre_params['mu_y'],
            Fz
        )
    else:
        Fx_c, Fy_c = Fx, Fy

    return Fx_c, Fy_c
