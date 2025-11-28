import numpy as np
import matplotlib.pyplot as plt
import casadi as ca


# ------------------------------------------------------------
# PARAMETER SWEEP (optimal version)
# ------------------------------------------------------------
def run_param_sweep(model, simulator, p0, param_name, values, x0, u_traj):
    """
    Sweep a single parameter, reusing the same simulator instance.

    Parameters
    ----------
    model : dict
        CasADi vehicle model
    simulator : ODESimulator instance (already built)
    p0 : ndarray
        Base parameter vector
    param_name : str
        Name of symbolic parameter to vary
    values : list or 1D array
        Values to sweep
    x0 : array
        Initial state
    u_traj : ndarray (N × nu)
        Input trajectory

    Returns
    -------
    list of dicts:
        Each dict contains {"param_value": v, "X": X, "t": t}
    """

    # -------------------------------
    # Identify parameter index
    # -------------------------------
    p_syms = ca.vertsplit(model["p"])
    p_names = [sym.name() for sym in p_syms]

    if param_name not in p_names:
        raise ValueError(f"Parameter '{param_name}' not found. Available: {p_names}")

    idx = p_names.index(param_name)

    # -------------------------------
    # Sweep results
    # -------------------------------
    results = []

    for v in values:
        p_vec = p0.copy()
        p_vec[idx] = v
        simulator.p = p_vec  # <-- reuse same simulator, update only params

        X, t_hist = simulator.simulate(x0, u_traj)

        results.append({
            "param_value": v,
            "X": X,
            "t": t_hist
        })

    return results


# ------------------------------------------------------------
# PLOT OVERLAID STATE TRAJECTORIES
# ------------------------------------------------------------
def plot_param_sweep_states(model, sweep_results):
    x_syms = ca.vertsplit(model["x"])
    x_names = [s.name() for s in x_syms]
    nx = len(x_names)

    fig, axs = plt.subplots(nx, 1, figsize=(7, 2.8*nx), sharex=True)

    for res in sweep_results:
        v = res["param_value"]
        X = res["X"]
        t = res["t"]

        for i in range(nx):
            axs[i].plot(t, X[:, i], label=f"{v}")

    for i in range(nx):
        axs[i].set_ylabel(x_names[i])
        axs[i].grid(True)

    axs[0].legend(title="Parameter")
    axs[-1].set_xlabel("time [s]")
    fig.suptitle("Parameter Sweep — States")
    fig.tight_layout()
    return fig
