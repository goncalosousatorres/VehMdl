import numpy as np
from matplotlib import animation
from matplotlib.patches import Rectangle
import matplotlib.pyplot as plt

def anim_veh(t_hist, X, veh):
    
    # -----------------------------------------------------------
    # Reconstruct global position and heading
    # -----------------------------------------------------------
    psi = np.zeros(len(t_hist))   # yaw angle [rad]
    Xg  = np.zeros(len(t_hist))   # global X
    Yg  = np.zeros(len(t_hist))   # global Y

    for i in range(1, len(t_hist)):
        dt_i = t_hist[i] - t_hist[i-1]

        v  = X[i,1]
        vy = X[i,2]
        r  = X[i,3]

        psi[i] = psi[i-1] + r * dt_i

        # body → world velocities
        vx_w =  v * np.cos(psi[i]) - vy * np.sin(psi[i])
        vy_w =  v * np.sin(psi[i]) + vy * np.cos(psi[i])

        Xg[i] = Xg[i-1] + vx_w * dt_i
        Yg[i] = Yg[i-1] + vy_w * dt_i

    # -----------------------------------------------------------
    # Vehicle geometry for animation
    # -----------------------------------------------------------
    lf = veh["geometry"]["xCG"]
    lr = veh["geometry"]["l"] - lf
    width = max(veh["geometry"]["tf"], veh["geometry"]["tr"])

    L = lf + lr   # total length
    W = width


    # -----------------------------------------------------------
    # Animation
    # -----------------------------------------------------------

    fig_anim, ax_anim = plt.subplots(figsize=(8, 8))
    ax_anim.set_aspect("equal")
    ax_anim.grid(True)
    ax_anim.set_title("Vehicle Top View")

    # plot limits (based on trajectory)
    margin = 10.0
    ax_anim.set_xlim(Xg.min() - margin, Xg.max() + margin)
    ax_anim.set_ylim(Yg.min() - margin, Yg.max() + margin)

    # vehicle rectangle (centered at CG)
    car = Rectangle(
        (-lf, -W/2), L, W,
        edgecolor="black", facecolor="lightblue", alpha=0.8
    )
    ax_anim.add_patch(car)

    # trajectory trace
    traj, = ax_anim.plot([], [], "r--", lw=1)

    def init():
        car.set_xy((-lf, -W/2))
        traj.set_data([], [])
        return car, traj

    def update(i):
        # rotation
        cos_psi = np.cos(psi[i])
        sin_psi = np.sin(psi[i])

        # rectangle corner (CG reference)
        x0 = Xg[i] - lf * cos_psi + (W/2) * sin_psi
        y0 = Yg[i] - lf * sin_psi - (W/2) * cos_psi

        car.set_xy((x0, y0))
        car.angle = np.degrees(psi[i])

        traj.set_data(Xg[:i], Yg[:i])

        return car, traj

    ani = animation.FuncAnimation(
        fig_anim,
        update,
        frames=len(t_hist),
        init_func=init,
        interval=5,
        blit=True
    )

    plt.show()


