import casadi as ca
import numpy as np


def solve_steady_state(
    model,
    params,
    x_fixed=None,
    u_fixed=None,
    x_unknown=None,
    u_unknown=None,
    zero_derivatives=None,
    extra_constraints=None,
    initial_guess=None,
    verbose=False,
):
    """
    Generic steady-state solver for ANY CasADi model of the form:
        x_dot = f(x, u, p)

    Arguments
    ---------
    model: dict from your build_*_model function with:
        model["x"]      symbolic state vector (MX)
        model["u"]      symbolic input vector (MX)
        model["p"]      symbolic parameters vector (MX)
        model["x_dot"]  symbolic time derivatives f(x,u,p)

    params: numpy array of parameter values (must match model["p"])

    x_fixed: dict  -> {"name": value}
        States that are fixed to known values (e.g. v = 30)
    u_fixed: dict  -> {"name": value}
        Inputs that are fixed (e.g. throttle = 0, brake = 0)

    x_unknown: list of state names to solve for
    u_unknown: list of input names to solve for

    zero_derivatives: list of state names whose derivatives must be zero
                      (steady-state constraints)

    extra_constraints: list of tuples like:
        [("r", "==", value),
         ("ay", "==", something),
         ...]

    Returns
    -------
    dict with steady-state values for:
        x_ss, u_ss, x_dot_ss, full solution vector

    """

    x_sym = model["x"]
    u_sym = model["u"]
    p_sym = model["p"]
    xdot_sym = model["x_dot"]

    n_x = x_sym.shape[0]
    n_u = u_sym.shape[0]

    # ------------------------------------------------------------------
    # Convert symbolic names to indices
    # ------------------------------------------------------------------
    # Example: x_sym = [s, v, vy, r]
    x_names = [str(x_sym[i]) for i in range(n_x)]
    u_names = [str(u_sym[i]) for i in range(n_u)]

    # Create lookup: name -> index
    x_index = {name: i for i, name in enumerate(x_names)}
    u_index = {name: i for i, name in enumerate(u_names)}

    # ------------------------------------------------------------------
    # Build decision variables (unknown states + unknown inputs)
    # ------------------------------------------------------------------
    z = []
    z_names = []

    for name in x_unknown:
        z.append(ca.MX.sym(f"z_{name}"))
        z_names.append(("x", name))

    for name in u_unknown:
        z.append(ca.MX.sym(f"z_{name}"))
        z_names.append(("u", name))

    z = ca.vertcat(*z)
    nz = z.shape[0]

    # ------------------------------------------------------------------
    # Build full x and u as symbolic expressions
    # ------------------------------------------------------------------
    # Start with fixed values
    x_full = np.zeros(n_x, dtype=object)
    u_full = np.zeros(n_u, dtype=object)

    for name, val in x_fixed.items():
        x_full[x_index[name]] = val

    for name, val in u_fixed.items():
        u_full[u_index[name]] = val

    # Fill unknowns symbolically
    z_counter = 0
    for kind, name in z_names:
        if kind == "x":
            idx = x_index[name]
            x_full[idx] = z[z_counter]
        else:
            idx = u_index[name]
            u_full[idx] = z[z_counter]
        z_counter += 1

    x_full = ca.vertcat(*x_full)
    u_full = ca.vertcat(*u_full)

    # ------------------------------------------------------------------
    # Compute derivatives
    # ------------------------------------------------------------------
    f_dyn = ca.Function("f_dyn", [x_sym, u_sym, p_sym], [xdot_sym])
    x_dot_full = f_dyn(x_full, u_full, params)

    # ------------------------------------------------------------------
    # Build equations (steady-state)
    # ------------------------------------------------------------------
    eqs = []

    # 1) zero derivatives
    for name in zero_derivatives:
        eqs.append(x_dot_full[x_index[name]])

    # 2) handle extra constraints
    if extra_constraints:
        for (name, op, value) in extra_constraints:
            idx = x_index[name]
            if op == "==":
                eqs.append(x_full[idx] - value)
            else:
                raise NotImplementedError("Only == supported.")

    g = ca.vertcat(*eqs)

    # ------------------------------------------------------------------
    # Create rootfinder
    # ------------------------------------------------------------------
    F = ca.Function("F", [z], [g])
    #solver = ca.rootfinder("solver", "newton", F)
    solver = ca.rootfinder(
    "solver",
    "newton",
    F,
    {
        "abstol": 1e-3,
        "max_iter": 20000,
    },
)

    # ------------------------------------------------------------------
    # Initial guess for unknowns
    # ------------------------------------------------------------------
    z0 = np.zeros(nz)

    if initial_guess is not None:
        # Fill z0 using name lookup
        for i, (kind, name) in enumerate(z_names):
            if name in initial_guess:
                z0[i] = initial_guess[name]


    sol = solver(z0)


    # Substitute solution back into x and u
    z_sol = np.array(sol).flatten()

    # Build numeric x_sol and u_sol
    x_sol = np.zeros(n_x, dtype=float)
    u_sol = np.zeros(n_u, dtype=float)

    # Fill fixed values first
    for name, val in x_fixed.items():
        x_sol[x_index[name]] = float(val)
    for name, val in u_fixed.items():
        u_sol[u_index[name]] = float(val)

    # Fill solved unknowns
    z_counter = 0
    for kind, name in z_names:
        if kind == "x":
            x_sol[x_index[name]] = float(z_sol[z_counter])
        else:
            u_sol[u_index[name]] = float(z_sol[z_counter])
        z_counter += 1


    # evaluate dynamics
    xdot_sol = np.array(f_dyn(x_sol, u_sol, params)).flatten()

    return {
        "x": np.array(x_sol, dtype=float),
        "u": np.array(u_sol, dtype=float),
        "x_dot": xdot_sol,
        "unknown_solution": z_sol,
        "x_names": x_names,
        "u_names": u_names,
    }
