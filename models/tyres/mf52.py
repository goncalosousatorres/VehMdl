import casadi as ca


# ============================================================
# Helper: smooth abs, smooth sign (for differentiability)
# ============================================================
def smooth_abs(x, eps=1e-6):
    """Smooth approximation of |x|."""
    return ca.sqrt(x * x + eps)


def smooth_sign(x, k=100.0):
    """Smooth approximation of sign(x) using tanh."""
    return ca.tanh(k * x)


# ============================================================
# Helpers to access parameters from .tir dictionary
# ============================================================
def _sec(tyre, name):
    """Convenience: get section dict, raise if missing."""
    if name not in tyre:
        raise KeyError(f"Section [{name}] not found in tyre data.")
    return tyre[name]


def _p(tyre, section, key, default=None):
    """Get parameter from section, with optional default."""
    s = _sec(tyre, section)
    if key in s:
        return float(s[key])
    if default is not None:
        return default
    raise KeyError(f"Parameter {key} not found in section [{section}].")


def _FZ0(tyre):
    """Nominal load FZ0 = FNOMIN * LFZO."""
    FNOMIN = _p(tyre, "VERTICAL", "FNOMIN")
    LFZO   = _p(tyre, "SCALING_COEFFICIENTS", "LFZO", 1.0)
    return FNOMIN * LFZO


# ============================================================
#  MF5.2 LONGITUDINAL (pure slip)
# ============================================================
def mf52_Fx_pure(tyre, kappa, Fz, gamma=0.0):
    """
    Pure longitudinal MF5.2 force Fx0(kappa, Fz, gamma).

    kappa:  longitudinal slip (CasADi MX/SX or float)
    Fz:     vertical load [N]
    gamma:  camber angle [rad]
    tyre:   dict with TIR data (as from load_tir)
    """
    # Scaling & nominal load
    FZ0 = _FZ0(tyre)
    dfz = (Fz - FZ0) / FZ0

    LCX = _p(tyre, "SCALING_COEFFICIENTS", "LCX", 1.0)
    LMUX = _p(tyre, "SCALING_COEFFICIENTS", "LMUX", 1.0)
    LEX = _p(tyre, "SCALING_COEFFICIENTS", "LEX", 1.0)
    LKX = _p(tyre, "SCALING_COEFFICIENTS", "LKX", 1.0)
    LHX = _p(tyre, "SCALING_COEFFICIENTS", "LHX", 1.0)
    LVX = _p(tyre, "SCALING_COEFFICIENTS", "LVX", 1.0)

    PCX1 = _p(tyre, "LONGITUDINAL_COEFFICIENTS", "PCX1")
    PDX1 = _p(tyre, "LONGITUDINAL_COEFFICIENTS", "PDX1")
    PDX2 = _p(tyre, "LONGITUDINAL_COEFFICIENTS", "PDX2")
    PDX3 = _p(tyre, "LONGITUDINAL_COEFFICIENTS", "PDX3")
    PEX1 = _p(tyre, "LONGITUDINAL_COEFFICIENTS", "PEX1")
    PEX2 = _p(tyre, "LONGITUDINAL_COEFFICIENTS", "PEX2")
    PEX3 = _p(tyre, "LONGITUDINAL_COEFFICIENTS", "PEX3")
    PEX4 = _p(tyre, "LONGITUDINAL_COEFFICIENTS", "PEX4")
    PKX1 = _p(tyre, "LONGITUDINAL_COEFFICIENTS", "PKX1")
    PKX2 = _p(tyre, "LONGITUDINAL_COEFFICIENTS", "PKX2")
    PKX3 = _p(tyre, "LONGITUDINAL_COEFFICIENTS", "PKX3")
    PHX1 = _p(tyre, "LONGITUDINAL_COEFFICIENTS", "PHX1")
    PHX2 = _p(tyre, "LONGITUDINAL_COEFFICIENTS", "PHX2")
    PVX1 = _p(tyre, "LONGITUDINAL_COEFFICIENTS", "PVX1")
    PVX2 = _p(tyre, "LONGITUDINAL_COEFFICIENTS", "PVX2")

    # Shape factor
    Cx = PCX1 * LCX

    # Friction coefficient
    mux = (PDX1 + PDX2 * dfz) * (1.0 - PDX3 * gamma * gamma) * LMUX

    # Peak
    Dx = mux * Fz

    # Longitudinal stiffness
    Kxk = Fz * (PKX1 + PKX2 * dfz) * ca.exp(PKX3 * dfz) * LKX

    # Avoid division by zero
    eps = 1e-12
    Bx = Kxk / (Cx * Dx + eps)

    # Shifts
    SHx = (PHX1 + PHX2 * dfz) * LHX
    kappa_x = kappa + SHx

    # Curvature; note use of smooth_sign
    Ex_base = PEX1 + PEX2 * dfz + PEX3 * dfz * dfz
    Ex = Ex_base * (1.0 - PEX4 * smooth_sign(kappa_x)) * LEX

    # Vertical shift
    SVx = Fz * (PVX1 + PVX2 * dfz) * LVX

    # Magic Formula
    phi_x = Bx * kappa_x
    Fx0 = Dx * ca.sin(Cx * ca.atan(phi_x - Ex * (phi_x - ca.atan(phi_x)))) + SVx

    return Fx0


# ============================================================
#  MF5.2 LATERAL (pure slip)
# ============================================================
def mf52_Fy_pure(tyre, alpha, Fz, gamma=0.0):
    """
    Pure lateral MF5.2 force Fy0(alpha, Fz, gamma).
    """
    FZ0 = _FZ0(tyre)
    dfz = (Fz - FZ0) / FZ0

    LCY = _p(tyre, "SCALING_COEFFICIENTS", "LCY", 1.0)
    LMUY = _p(tyre, "SCALING_COEFFICIENTS", "LMUY", 1.0)
    LEY = _p(tyre, "SCALING_COEFFICIENTS", "LEY", 1.0)
    LKY = _p(tyre, "SCALING_COEFFICIENTS", "LKY", 1.0)
    LHY = _p(tyre, "SCALING_COEFFICIENTS", "LHY", 1.0)
    LVY = _p(tyre, "SCALING_COEFFICIENTS", "LVY", 1.0)

    PCY1 = _p(tyre, "LATERAL_COEFFICIENTS", "PCY1")
    PDY1 = _p(tyre, "LATERAL_COEFFICIENTS", "PDY1")
    PDY2 = _p(tyre, "LATERAL_COEFFICIENTS", "PDY2")
    PDY3 = _p(tyre, "LATERAL_COEFFICIENTS", "PDY3")
    PEY1 = _p(tyre, "LATERAL_COEFFICIENTS", "PEY1")
    PEY2 = _p(tyre, "LATERAL_COEFFICIENTS", "PEY2")
    PEY3 = _p(tyre, "LATERAL_COEFFICIENTS", "PEY3")
    PEY4 = _p(tyre, "LATERAL_COEFFICIENTS", "PEY4")
    PKY1 = _p(tyre, "LATERAL_COEFFICIENTS", "PKY1")
    PKY2 = _p(tyre, "LATERAL_COEFFICIENTS", "PKY2")
    PKY3 = _p(tyre, "LATERAL_COEFFICIENTS", "PKY3")
    PHY1 = _p(tyre, "LATERAL_COEFFICIENTS", "PHY1")
    PHY2 = _p(tyre, "LATERAL_COEFFICIENTS", "PHY2")
    PHY3 = _p(tyre, "LATERAL_COEFFICIENTS", "PHY3")
    PVY1 = _p(tyre, "LATERAL_COEFFICIENTS", "PVY1")
    PVY2 = _p(tyre, "LATERAL_COEFFICIENTS", "PVY2")
    PVY3 = _p(tyre, "LATERAL_COEFFICIENTS", "PVY3")
    PVY4 = _p(tyre, "LATERAL_COEFFICIENTS", "PVY4")

    # Shape factor
    Cy = PCY1 * LCY

    # Friction coefficient
    muy = (PDY1 + PDY2 * dfz) * (1.0 - PDY3 * gamma * gamma) * LMUY

    # Peak
    Dy = muy * Fz

    # Cornering stiffness Ky_alpha (one common MF5.2 formulation)
    # Using smooth_abs(gamma) to avoid non-differentiable abs
    Ky0 = Fz * (PKY1 * ca.sin(PKY2 * ca.atan(Fz / FZ0)))
    Ky  = Ky0 * (1.0 - PKY3 * smooth_abs(gamma)) * LKY

    eps = 1e-12
    By = Ky / (Cy * Dy + eps)

    # Shifts
    SHy = (PHY1 + PHY2 * dfz + PHY3 * gamma) * LHY
    alpha_y = alpha + SHy

    # Curvature, with smooth_sign on alpha_y
    Ey_base = PEY1 + PEY2 * dfz
    Ey = (Ey_base * (1.0 - (PEY3 + PEY4 * gamma) * smooth_sign(alpha_y))) * LEY

    # Vertical shift
    SVy = Fz * ((PVY1 + PVY2 * dfz) + (PVY3 + PVY4 * dfz) * gamma) * LVY

    phi_y = By * alpha_y
    Fy0 = Dy * ca.sin(Cy * ca.atan(phi_y - Ey * (phi_y - ca.atan(phi_y)))) + SVy

    return Fy0

# ============================================================
#  MF5.2 Pure (pure slip) - helper function
# ============================================================
def mf52_pure(tyre, kappa, alpha, Fz, gamma=0.0):
    """
    MF5.2 pure slip longitudinal and lateral forces Fx0, Fy0.

    Returns:
        Fx0, Fy0
    """
    Fx = mf52_Fx_pure(tyre, kappa, Fz, gamma)
    Fy = mf52_Fy_pure(tyre, alpha, Fz, gamma)
    return Fx, Fy

# ============================================================
#  MF5.2 COMBINED SLIP (Fx, Fy)
# ============================================================
def mf52_combined(tyre, kappa, alpha, Fz, gamma=0.0):
    """
    MF5.2 combined-slip longitudinal and lateral forces Fx, Fy.

    Returns:
        Fx, Fy
    """
    # --- Pure forces ---
    Fx0 = mf52_Fx_pure(tyre, kappa, Fz, gamma)
    Fy0 = mf52_Fy_pure(tyre, alpha, Fz, gamma)

    FZ0 = _FZ0(tyre)
    dfz = (Fz - FZ0) / FZ0

    # Scaling coeffs
    LVYKA = _p(tyre, "SCALING_COEFFICIENTS", "LVYKA", 1.0)

    # Longitudinal combined-slip parameters (Gx)
    RBX1 = _p(tyre, "LONGITUDINAL_COEFFICIENTS", "RBX1")
    RBX2 = _p(tyre, "LONGITUDINAL_COEFFICIENTS", "RBX2")
    RCX1 = _p(tyre, "LONGITUDINAL_COEFFICIENTS", "RCX1")
    REX1 = _p(tyre, "LONGITUDINAL_COEFFICIENTS", "REX1")
    REX2 = _p(tyre, "LONGITUDINAL_COEFFICIENTS", "REX2")
    RHX1 = _p(tyre, "LONGITUDINAL_COEFFICIENTS", "RHX1")

    # Lateral combined-slip parameters (Gy)
    RBY1 = _p(tyre, "LATERAL_COEFFICIENTS", "RBY1")
    RBY2 = _p(tyre, "LATERAL_COEFFICIENTS", "RBY2")
    RBY3 = _p(tyre, "LATERAL_COEFFICIENTS", "RBY3")
    RCY1 = _p(tyre, "LATERAL_COEFFICIENTS", "RCY1")
    REY1 = _p(tyre, "LATERAL_COEFFICIENTS", "REY1")
    REY2 = _p(tyre, "LATERAL_COEFFICIENTS", "REY2")
    RHY1 = _p(tyre, "LATERAL_COEFFICIENTS", "RHY1")
    RHY2 = _p(tyre, "LATERAL_COEFFICIENTS", "RHY2")

    RVY1 = _p(tyre, "LATERAL_COEFFICIENTS", "RVY1")
    RVY2 = _p(tyre, "LATERAL_COEFFICIENTS", "RVY2")
    RVY3 = _p(tyre, "LATERAL_COEFFICIENTS", "RVY3")
    RVY4 = _p(tyre, "LATERAL_COEFFICIENTS", "RVY4")
    RVY5 = _p(tyre, "LATERAL_COEFFICIENTS", "RVY5")
    RVY6 = _p(tyre, "LATERAL_COEFFICIENTS", "RVY6")

    # ------------------------------
    # Gx(alpha): reduction of Fx with alpha
    # ------------------------------
    Bxa = RBX1 * ca.cos(ca.atan(RBX2 * alpha))
    Cxa = RCX1
    Exa = REX1 + REX2 * dfz
    SHxa = RHX1
    alpha_s = alpha + SHxa

    denom_Gx = ca.cos(Cxa * ca.atan(Bxa * SHxa))
    # Avoid division by zero
    denom_Gx = denom_Gx + (ca.fabs(denom_Gx) < 1e-8) * 1e-8

    Gx = ca.cos(Cxa * ca.atan(Bxa * alpha_s)) / denom_Gx

    Fx = Fx0 * Gx

    # ------------------------------
    # Gy(kappa): reduction of Fy with kappa
    # ------------------------------
    Byk = RBY1 * ca.cos(ca.atan(RBY2 * (alpha - RBY3)))
    Cyk = RCY1
    Eyk = REY1 + REY2 * dfz
    SHyk = RHY1 + RHY2 * dfz
    kappa_s = kappa + SHyk

    denom_Gy = ca.cos(Cyk * ca.atan(Byk * SHyk))
    denom_Gy = denom_Gy + (ca.fabs(denom_Gy) < 1e-8) * 1e-8

    Gy = ca.cos(Cyk * ca.atan(Byk * kappa_s)) / denom_Gy

    # Svyk: kappa-induced lateral shift
    # Use atan(RVY4 * alpha) as in standard MF5.2
    alpha_term = ca.atan(RVY4 * alpha)
    Svyk = Fz * (
        (RVY1 + RVY2 * dfz + RVY3 * gamma) * ca.cos(alpha_term)
        + (RVY5 + RVY6 * dfz) * ca.sin(alpha_term)
    ) * LVYKA

    Fy = Fy0 * Gy + Svyk

    return Fx, Fy
