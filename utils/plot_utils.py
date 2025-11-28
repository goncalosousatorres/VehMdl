import matplotlib.pyplot as plt
import numpy as np
import casadi as ca


# ----------------------------------------------------------
#  Generic state plotting
# ----------------------------------------------------------
def plot_states(model, t, X, fig=None):
    """
    Plots all states in 'model["x"]' against time.
    X must be shape (N, nx).
    """
    x_syms = model["x"]
    x_list = ca.vertsplit(x_syms)   # list of scalar MX symbols
    x_names = [s.name() for s in x_list]


    nx = X.shape[1]

    if fig is None:
        fig, axs = plt.subplots(nx, 1, figsize=(7, 2.8*nx), sharex=True)
    else:
        axs = fig.subplots(nx, 1, sharex=True)

    for i in range(nx):
        axs[i].plot(t, X[:, i])
        axs[i].set_ylabel(x_names[i])
        axs[i].grid(True)

    axs[-1].set_xlabel("Time [s]")
    fig.suptitle("States")
    fig.tight_layout()
    return fig


# ----------------------------------------------------------
#  Generic input plotting
# ----------------------------------------------------------
def plot_inputs(model, t, U, fig=None):
    """
    Plots inputs in 'model["u"]' vs time.
    U must be shape (N, nu).
    """
    u_syms = model["u"]
    u_list = ca.vertsplit(u_syms)   # list of scalar MX symbols
    u_names = [s.name() for s in u_list]

    nu = U.shape[1]

    if fig is None:
        fig, axs = plt.subplots(nu, 1, figsize=(7, 2.8*nu), sharex=True)
    else:
        axs = fig.subplots(nu, 1, sharex=True)

    for i in range(nu):
        axs[i].plot(t[:-1], U[:, i])
        axs[i].set_ylabel(u_names[i])
        axs[i].grid(True)

    axs[-1].set_xlabel("Time [s]")
    fig.suptitle("Inputs")
    fig.tight_layout()
    return fig


# ----------------------------------------------------------
#  Plot arbitrary CasADi output dictionaries (slips, forces…)
# ----------------------------------------------------------
def plot_extra(t, data_dict, title="Extra Outputs"):
    """
    data_dict = {"alpha_f": array(N), "alpha_r": array(N), "Fyf": array(N), ...}
    """
    keys = list(data_dict.keys())
    nk = len(keys)

    fig, axs = plt.subplots(nk, 1, figsize=(7, 2.8*nk), sharex=True)

    for i, k in enumerate(keys):
        axs[i].plot(t, data_dict[k])
        axs[i].set_ylabel(k)
        axs[i].grid(True)

    axs[-1].set_xlabel("Time [s]")
    fig.suptitle(title)
    fig.tight_layout()
    return fig
