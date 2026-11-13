### script to test lookup table interpolation with CasADi

import casadi as ca
import numpy as np

def interp1(x, xp, fp):
    """
    Linear interpolation with CasADi.
    xp, fp are numpy arrays.
    """
    x_sym = x
    y = 0

    for i in range(len(xp) - 1):
        x0, x1 = xp[i], xp[i+1]
        f0, f1 = fp[i], fp[i+1]

        # Linear interpolation inside interval
        t = (x_sym - x0) / (x1 - x0)
        y_i = f0 + t * (f1 - f0)

        # CasADi logical operators
        cond_left  = (x_sym >= x0)
        cond_right = (x_sym <= x1)
        cond = ca.logic_and(cond_left, cond_right)

        # Select y_i if inside interval, else 0
        y = y + ca.if_else(cond, y_i, 0)

    return y

# Lookup table breakpoints
v_bp = np.array([0, 20, 40, 60, 80])
cd_bp = np.array([1.20, 1.22, 1.25, 1.30, 1.40])

# Define model variables
v = ca.MX.sym('v')
u = ca.MX.sym('u')   # drive force

# Parameters
m = 800.0
rho = 1.225

# Lookup CdA from table
CdA = interp1(v, v_bp, cd_bp)

# ODE
vdot = (u - 0.5 * rho * CdA * v**2) / m

f = ca.Function('f', [v, u], [vdot])

jac = ca.jacobian(vdot, v)
fjac = ca.Function('fjac', [v, u], [jac])

print(fjac(30, 1000))  # evaluate Jacobian at v=30 m/s

dae = {'x': v, 'p': u, 'ode': vdot}
opts = {'tf': 0.1}
solver = ca.integrator('solver', 'rk', dae, opts)

v0 = 0
u_val = 2000.0

res = solver(x0=v0, p=u_val)
print(float(res['xf']))



