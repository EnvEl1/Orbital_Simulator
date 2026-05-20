import numpy as np
from scipy.integrate import solve_ivp
import matplotlib.pyplot as plt
from matplotlib.animation import FuncAnimation

# constants
T_span = (0, 365 * 24 * 3600 * 4)
T_eval = np.linspace(*T_span, 3000)

BODIES = [
    {
        "name": "Earth",
        "mu": 3.98345e14,
        "position": [2e11, 0, 4e9],
        "velocity": [0, 2.97e4, 0],
        "color": "green"
    },
    {
        "name": "Jupiter",
        "mu": 1.26605e17,
        "position": [-2e11, 0, -4e9],
        "velocity": [0, 1.3e4, 3e3],
        "color": "red"
    },
    {
        "name": "Sun",
        "mu": 1.32673e20,
        "position": [0, 0, 0],
        "velocity": [0, 0, 0],
        "color": "yellow"
    },
    {
        "name": "Mercury",
        "mu": 1.32673e11,
        "position": [3e10, 0, 0],
        "velocity": [0, 0, 3e4],
        "color": "brown"
    }
]

def initial_state(bodies):
    positions = [body["position"] for body in bodies]
    velocity = [body["velocity"] for body in bodies]
    return np.concatenate((positions, velocity), axis=None)

def split_state(state, body_count):
    values = np.asarray(state).reshape(2, body_count, 3)
    positions = values[0]
    velocities = values[1]
    return positions, velocities

def derivatives(t, state, mus):
    body_count = len(mus)
    positions, velocities = split_state(state, body_count)
    accelerations = np.zeros_like(positions)

    for i in range(body_count):
        displacement = positions - positions[i]
        distance = np.linalg.norm(displacement, axis=1)
        mask = distance > 0
        accelerations[i] = np.sum(mus[mask, None] * displacement[mask] / distance[mask, None] ** 3, axis = 0)

    return np.concatenate([velocities.ravel(), accelerations.ravel()])

def solve_system(bodies):
    mus = np.array([body["mu"] for body in bodies], dtype=float)
    return solve_ivp(
        derivatives,
        T_span,
        initial_state(bodies),
        method="RK45",
        t_eval=T_eval,
        args=(mus,),
        rtol = 1e-9,
    )

def trajectories_from_solution(solution, body_count):
    states_over_time = solution.y.T.reshape(-1, 2, body_count, 3)
    positions = states_over_time[:, 0]
    return positions

solution = solve_system(BODIES)
print(solution)

trajectories = trajectories_from_solution(solution, len(BODIES))

fig = plt.figure()
ax = fig.add_subplot(projection="3d")

planet_markers = []
for index, body in enumerate(BODIES):
    path = trajectories[:, index, :]
    ax.plot(
        path[:, 0],
        path[:, 1],
        path[:, 2],
        lw = 1.5,
        label = body["name"],
        color = body["color"]
    )
    marker, = ax.plot(
        [],
        [],
        [],
        "o",
        color = body["color"],
        markersize = 5
    )
    planet_markers.append(marker)


ax.set_xlabel("X Position")
ax.set_ylabel("Y Position")
ax.set_title("3D Orbit")
ax.legend()

def update(frame):
    for index, marker in enumerate(planet_markers):
        x, y, z = trajectories[frame, index]
        marker.set_data([x], [y])
        marker.set_3d_properties([z])

    return planet_markers
    
ani = FuncAnimation(fig, update, frames=len(T_eval), interval=20)

plt.show()