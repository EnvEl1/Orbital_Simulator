import numpy as np
from scipy.integrate import solve_ivp
import matplotlib.pyplot as plt

#constants & initial conditions
GM = 3.983457e14
m = 500
x0 = 0
y0 = 26378000
v_x0 = -3886.057
v_y0 = 0
T_orbit = 2*np.pi*y0/-v_x0
T_span = (0,T_orbit)
T_eval = np.linspace(*T_span, 10000)

state0 = [x0, y0, v_x0, v_y0]

#function
def derivatives(t, state):
    x, y, v_x, v_y = state

    r = np.sqrt(x**2 + y**2)

    a_x = -GM * x / r**3
    a_y = -GM * y / r**3

    return [v_x, v_y, a_x, a_y]

solution = solve_ivp(derivatives, T_span, state0, method="RK45", t_eval = T_eval, rtol = 1e-9)

print(solution)

x = solution.y[0]
y = solution.y[1]
# v_x = solution.y[2]
# v_y = solution.y[3]


fig, ax = plt.subplots(figsize=(6,6))
plt.plot(x, y, lw = 1.5)
plt.plot(0,0, 'yo', ms = 15, label='Earth')
ax.set_aspect("equal")
ax.set_xlabel("Position (meters)")
ax.set_ylabel("Position (meters)")
ax.set_title("Orbital Simulator")
ax.legend()
plt.show()