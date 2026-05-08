import numpy as np
from scipy.integrate import solve_ivp
import matplotlib.pyplot as plt
from matplotlib.animation import FuncAnimation

# constants
# G_e is G*M_e and G_s is G*M_s and G_j is G*M_j
G_e = 3.983457e14
G_s = 7.052191e14
G_j = 7.8e13
t_span = (0,3e4)
t_eval = np.linspace(*t_span, 3000)

state0 = [6e6,-2e7,-5e6,3e6,2e6,5e6,1e8,-4e6,2e7,8e2,4e3,0,1e3,0,4e3,0,0,3e3]

def derivatives(t, state):
    [x_e, y_e, z_e, x_s, y_s, z_s, x_j, y_j, z_j, v_xe, v_ye, v_ze, v_xs, v_ys, v_zs, v_xj, v_yj, v_zj] = state

    r_xse = (x_s - x_e)
    r_yse = (y_s - y_e)
    r_zse = (z_s - z_e)
    r_se = np.sqrt((r_xse)**2 + (r_yse)**2 + (r_zse)**2)

    r_xje = (x_j - x_e)
    r_yje = (y_j - y_e)
    r_zje = (z_j - z_e)
    r_je = np.sqrt((r_xje)**2 + (r_yje)**2 + (r_zje)**2)

    r_xsj = (x_s - x_j)
    r_ysj = (y_s - y_j)
    r_zsj = (z_s - z_j)
    r_sj = np.sqrt((r_xsj)**2 + (r_ysj)**2 + (r_zsj)**2)

    a_xe = G_s*(r_xse)/(r_se)**3 + G_j*(r_xje)/(r_je)**3
    a_ye = G_s*(r_yse)/(r_se)**3 + G_j*(r_yje)/(r_je)**3
    a_ze = G_s*(r_zse)/(r_se)**3 + G_j*(r_zje)/(r_je)**3
    a_xs = -G_e*(r_xse)/(r_se)**3 - G_j*(r_xsj)/(r_sj)**3
    a_ys = -G_e*(r_yse)/(r_se)**3 - G_j*(r_ysj)/(r_sj)**3
    a_zs = -G_e*(r_zse)/(r_se)**3 - G_j*(r_zsj)/(r_sj)**3
    a_xj = G_s*(r_xsj)/(r_se)**3 - G_e*(r_xje)/(r_je)**3
    a_yj = G_s*(r_ysj)/(r_se)**3 - G_e*(r_yje)/(r_je)**3
    a_zj = G_s*(r_zsj)/(r_se)**3 - G_e*(r_zje)/(r_je)**3

    return [v_xe, v_ye, v_ze, v_xs, v_ys, v_zs, v_xj, v_yj, v_zj, a_xe, a_ye, a_ze, a_xs, a_ys, a_zs, a_xj, a_yj, a_zj]

solution = solve_ivp(derivatives, t_span, state0, method="RK45", t_eval=t_eval, rtol=1e-9)

print(solution)

x_e = solution.y[0]
y_e = solution.y[1]
z_e = solution.y[2]
x_s = solution.y[3]
y_s = solution.y[4]
z_s = solution.y[5]
x_j = solution.y[6]
y_j = solution.y[7]
z_j = solution.y[8]

fig = plt.figure()
ax = fig.add_subplot(projection='3d')
ax.plot(x_e, y_e, z_e, lw=1.5, label='Earth')
ax.plot(x_s, y_s, z_s, lw=1.5, label='Saturn')
ax.plot(x_j, y_j, z_j, lw=1.5, label='Jupiter')
ax.set_xlabel("X Position")
ax.set_ylabel("Y Position")
ax.set_title("3D Orbit")

planet_E, = ax.plot([],[], 'o', color="green", markersize="5")
planet_S, = ax.plot([],[], 'o', color="blue", markersize="5")
planet_J, = ax.plot([],[], 'o', color="blue", markersize="5")

# time_text = ax.text(
#     0.02, 0.95, 0.95,          # position in axes coordinates (0-1)
#     '',                  # starts empty
#     transform=ax.transAxes,
#     color='white',
#     fontsize=12
# )

def update(frame):
    planet_E.set_data([x_e[frame]], [y_e[frame]])
    planet_E.set_3d_properties([z_e[frame]])

    planet_S.set_data([x_s[frame]], [y_s[frame]])
    planet_S.set_3d_properties([z_s[frame]])

    planet_J.set_data([x_j[frame]], [y_j[frame]])
    planet_J.set_3d_properties([z_j[frame]])

    # years = t_eval[frame] / (365.25 * 24 * 3600)
    # time_text.set_text(f'T = {years:.2f} years')

    return planet_E, planet_S, planet_J

ani = FuncAnimation(fig, update, frames=len(t_eval), interval=20)

ax.set_title("Planetary Revolution")

plt.show()
