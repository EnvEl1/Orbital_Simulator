import numpy as np
from scipy.integrate import solve_ivp
import matplotlib.pyplot as plt
from matplotlib.animation import FuncAnimation

#constants & initial values
G = 6.673e-11
M_E = 5.9722e24
M_S = 1.0573e25
T_span = (0,1.00e6)
t_eval = np.linspace(*T_span,5000)

state0=[0,0,3e6,7e6,0,4e3,1e4,0]

def derivatives(t, state):
    [x_E, y_E, x_S, y_S, v_xE, v_yE, v_xS, v_yS] = state

    r = np.sqrt((x_S-x_E)**2 + (y_S-y_E)**2)

    a_xE = G*M_S*(x_S-x_E)/r**3
    a_yE = G*M_S*(y_S-y_E)/r**3
    a_xS = -G*M_E*(x_S-x_E)/r**3
    a_yS = -G*M_E*(y_S-y_E)/r**3

    return [v_xE, v_yE, v_xS, v_yS, a_xE, a_yE, a_xS, a_yS]

#numerical integrater
solution = solve_ivp(derivatives, T_span, state0, method="RK45", rtol=1e-9)

print(solution)

x_E = solution.y[0]
y_E = solution.y[1]
x_S = solution.y[2]
y_S = solution.y[3]

#animate it
fig, ax = plt.subplots(figsize=(8,8))
ax.set_xlim(-3e8, 3e8)
ax.set_ylim(-3e8, 3e8)
ax.set_aspect('equal')
ax.set_facecolor('black')
planet_E, = ax.plot([],[], 'o', color="green", markersize="5")
planet_S, = ax.plot([],[], 'o', color="blue", markersize="5")

time_text = ax.text(
    0.02, 0.95,          # position in axes coordinates (0-1)
    '',                  # starts empty
    transform=ax.transAxes,
    color='white',
    fontsize=12
)

def update(frame):
    planet_E.set_data([x_E[frame]], [y_E[frame]])
    planet_S.set_data([x_S[frame]], [y_S[frame]])

    years = t_eval[frame] / (365.25 * 24 * 3600)
    time_text.set_text(f'T = {years:.2f} years')


    return planet_E, planet_S, time_text

ani = FuncAnimation(fig, update, frames=len(t_eval), interval=30)

ax.set_title("Planetary Revolution")
plt.show()
