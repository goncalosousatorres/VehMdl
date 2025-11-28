import casadi as ca

def magic_formula_lateral(alpha, Fz, B, C, D, E=0.0):
    """Pure lateral MF (Pacejka 96 style)."""
    D_i = D * Fz
    return D_i * ca.sin(C * ca.atan(B*alpha - E*(B*alpha - ca.atan(B*alpha))))


def magic_formula_longitudinal(kappa, Fz, Bx, Cx, Dx, Ex=0.0):
    """Pure longitudinal MF."""
    D_i = Dx * Fz
    return D_i * ca.sin(Cx * ca.atan(Bx*kappa - Ex*(Bx*kappa - ca.atan(Bx*kappa))))


def combined_slip(Bx, By, Cx, Cy, Dx, Dy, Ex, Ey, kappa, alpha, Fz):
    """
    Simple combined-slip MF:
        Fx = Fx0 * cos( C * atan( t * tan(alpha) ) )
        Fy = Fy0 * cos( C * atan( g * kappa ) )

    where Fx0, Fy0 are the pure-slip forces.
    """

    Fx0 = magic_formula_longitudinal(kappa, Fz, Bx, Cx, Dx, Ex)
    Fy0 = magic_formula_lateral(alpha, Fz, By, Cy, Dy, Ey)

    # weighting factors t(alpha), g(kappa)
    # This simple form is used in MF5.2 and MF6 families (not exact MF96)
    t = 1.0   # you can add formulas later
    g = 1.0

    Fx = Fx0 * ca.cos(Cy * ca.atan(t * ca.tan(alpha)))
    Fy = Fy0 * ca.cos(Cx * ca.atan(g * kappa))

    return Fx, Fy
