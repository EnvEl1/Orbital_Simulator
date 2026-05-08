import numpy as np
from scipy.integrate import solve_ivp
import matplotlib.pyplot as plt

#constants & initial values
G = 6.673e-11
M_E = 5.9722e24
M_S = 1.0573e25
T_span = (0,1.00e3)

state0=[0,0,3e6,2e6,0,4e3,1e4,0]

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

#plot it
fig, ax = plt.subplots(figsize=(6,6))
plt.plot(x_E, y_E, lw=1.5, label="E")
plt.plot(x_S, y_S, lw= 1.5, label="S")
ax.set_xlabel("Position (meters)")
ax.set_ylabel("Position (meters)")
ax.set_title("Planetary Revolution")
ax.legend()
plt.show()