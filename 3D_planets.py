import numpy as np
from scipy.integrate import solve_ivp
import matplotlib.pyplot as plt

# constants
# G_e is G*M_e and G_s is G*M_s
G_e = 3.983457e14
G_s = 7.052191e14
t_span = (0,1e4)
t_eval = np.linspace(*t_span, 3000)

state0 = (0,0,0,3e6,2e6,5e6,0,4e3,0,1e3,0,0)

def derivatives(t, state):
    [x_e, y_e, z_e, x_s, y_s, z_s, v_xe, v_ye, v_ze, v_xs, v_ys, v_zs] = state

    r_x = (x_s - x_e)
    r_y = (y_s - y_e)
    r_z = (z_s - z_e)
    r = np.sqrt((r_x)**2 + (r_y)**2 + (r_z)**2)

    a_xe = G_s*(r_x)/(r)**3
    a_ye = G_s*(r_y)/(r)**3
    a_ze = G_s*(r_z)/(r)**3
    a_xs = -G_e*(r_x)/(r)**3
    a_ys = -G_e*(r_y)/(r)**3
    a_zs = -G_e*(r_z)/(r)**3

    return [v_xe, v_ye, v_ze, v_xs, v_ys, v_zs, a_xe, a_ye, a_ze, a_xs, a_ys, a_zs]

solution = solve_ivp(derivatives, t_span, state0, method="RK45", t_eval=t_eval, rtol=1e-9)

print(solution)

x_e = solution.y[0]
y_e = solution.y[1]
z_e = solution.y[2]
x_s = solution.y[3]
y_s = solution.y[4]
z_s = solution.y[5]

ax = plt.figure(figsize=(10,10)).add_subplot(projection='3d')
ax.plot(x_e, y_e, z_e, lw=1.5, label='Earth')
ax.plot(x_s, y_s, z_s, lw=1.5, label='Other Planet')
ax.set_xlabel("X Position")
ax.set_ylabel("Y Position")
ax.set_title("3D Orbit")
ax.legend()

plt.show()