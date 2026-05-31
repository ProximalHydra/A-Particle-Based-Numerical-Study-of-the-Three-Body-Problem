import numpy as np
import matplotlib.pyplot as plt
import scipy.integrate as integrate
import matplotlib.animation as animation
from mpl_toolkits.mplot3d import Axes3D



# INPUT HELPERS


def get_int_input(prompt, default):
    value = input(f"{prompt} [default={default}]: ")
    if value.strip() == "":
        return default
    return int(value)


def get_float_input(prompt, default):
    value = input(f"{prompt} [default={default}]: ")
    if value.strip() == "":
        return default
    return float(value)


def get_string_input(prompt, default):
    value = input(f"{prompt} [default={default}]: ")
    if value.strip() == "":
        return default
    return value



# RANDOM CASE GENERATOR


def generate_random_equal_mass_case(seed=42):
    """
    Random equal-mass three-body case.
    Three particles start from random positions.
    All masses are equal.
    Small random velocities are assigned.
    """

    rng = np.random.default_rng(seed)

    G = 1.0
    m1 = 1.0
    m2 = 1.0
    m3 = 1.0

    min_distance = 0.8

    while True:
        positions = rng.uniform(-1.0, 1.0, size=(3, 3))

        d12 = np.linalg.norm(positions[1] - positions[0])
        d13 = np.linalg.norm(positions[2] - positions[0])
        d23 = np.linalg.norm(positions[2] - positions[1])

        if d12 > min_distance and d13 > min_distance and d23 > min_distance:
            break

    velocities = rng.uniform(-0.05, 0.05, size=(3, 3))

    state0 = [
        positions[0, 0], velocities[0, 0],
        positions[0, 1], velocities[0, 1],
        positions[0, 2], velocities[0, 2],

        positions[1, 0], velocities[1, 0],
        positions[1, 1], velocities[1, 1],
        positions[1, 2], velocities[1, 2],

        positions[2, 0], velocities[2, 0],
        positions[2, 1], velocities[2, 1],
        positions[2, 2], velocities[2, 2],
    ]

    tf = 30
    bounds = (-3, 3)

    return G, m1, m2, m3, state0, tf, bounds



# CASE SELECTION


print("\nChoose simulation case:")
print("1 - Earth-Moon-Sun System")
print("2 - Lemniscate Orbit")
print("3 - Burrau's Chaotic Solution")
print("4 - Random Equal-Mass Three-Particle System")

case = get_int_input("Enter case number", 1)

if case == 1:
    G = 6.67 * 10**(-11)
    m1 = 1.989 * 10**30
    m2 = 5.972 * 10**24
    m3 = 7.348 * 10**22

    tf = 60000000
    bounds = (-13 * 10**10, 13 * 10**10)

    state0 = [
        0, 0, 0, 0, 0, 0,
        149.6 * 10**9, 0, 0, 30000, 0, 0,
        1.49984 * 10**11, 0, 0, 33000, 0, 0
    ]

    default_epsilon = 10.0
    default_perturb_index = 9

elif case == 2:
    G = 1.0
    m1 = 1.0
    m2 = 1.0
    m3 = 1.0

    tf = 30
    bounds = (-2, 2)

    state0 = [
        0.97000436, 0.4662036850,
        -0.24308753, 0.4323657300,
        0, 0,

        0, -0.93240737,
        0, -0.86473146,
        0, 0,

        -0.97000436, 0.4662036850,
        0.24308753, 0.4323657300,
        0, 0
    ]

    default_epsilon = 1e-3
    default_perturb_index = 1

elif case == 3:
    G = 1.0
    m1 = 3.0
    m2 = 4.0
    m3 = 5.0

    tf = 20
    bounds = (-5, 5)

    state0 = [
        1.0, 0.0,
        3.0, 0.0,
        0.0, 0.0,

        -2.0, 0.0,
        -1.0, 0.0,
        0.0, 0.0,

        1.0, 0.0,
        -1.0, 0.0,
        0.0, 0.0
    ]

    default_epsilon = 1e-4
    default_perturb_index = 1

elif case == 4:
    seed = get_int_input("Random seed", 42)
    G, m1, m2, m3, state0, tf, bounds = generate_random_equal_mass_case(seed)

    default_epsilon = 1e-4
    default_perturb_index = 1

else:
    raise ValueError("Invalid case number.")


masses = np.array([m1, m2, m3])

print("\nSelected parameters:")
print("G =", G)
print("m1 =", m1)
print("m2 =", m2)
print("m3 =", m3)
print("tf =", tf)
print("Initial state =", state0)



# USER SETTINGS


n = get_int_input("Number of evaluation points", 1000)
solver_method = get_string_input("Solver method RK45 / LSODA", "RK45")
energy_tolerance = get_float_input("Energy conservation tolerance", 1e-4)
perturb_index = get_int_input("Perturbation index", default_perturb_index)
perturb_epsilon = get_float_input("Perturbation epsilon", default_epsilon)

dt = tf / n
T = np.linspace(0.0, tf, n + 1)



# ORIGINAL DERIVATIVE FUNCTION


def der_state(t, state):

    r1 = np.array([state[0], state[2], state[4]])
    r2 = np.array([state[6], state[8], state[10]])
    r3 = np.array([state[12], state[14], state[16]])

    r21 = r2 - r1
    r31 = r3 - r1
    r12 = r1 - r2
    r32 = r3 - r2
    r13 = r1 - r3
    r23 = r2 - r3

    R21 = np.linalg.norm(r21)
    R31 = np.linalg.norm(r31)
    R12 = np.linalg.norm(r12)
    R32 = np.linalg.norm(r32)
    R13 = np.linalg.norm(r13)
    R23 = np.linalg.norm(r23)

    eps = 1e-12
    R21 = max(R21, eps)
    R31 = max(R31, eps)
    R12 = max(R12, eps)
    R32 = max(R32, eps)
    R13 = max(R13, eps)
    R23 = max(R23, eps)

    der = np.zeros_like(state)

    der[0] = state[1]
    der[2] = state[3]
    der[4] = state[5]

    der[6] = state[7]
    der[8] = state[9]
    der[10] = state[11]

    der[12] = state[13]
    der[14] = state[15]
    der[16] = state[17]

    # Mass 1
    der[1] = G * (
        (m2 * (state[6] - state[0]) / R21**3)
        + (m3 * (state[12] - state[0]) / R31**3)
    )

    der[3] = G * (
        (m2 * (state[8] - state[2]) / R21**3)
        + (m3 * (state[14] - state[2]) / R31**3)
    )

    der[5] = G * (
        (m2 * (state[10] - state[4]) / R21**3)
        + (m3 * (state[16] - state[4]) / R31**3)
    )

    # Mass 2
    der[7] = G * (
        (m1 * (state[0] - state[6]) / R12**3)
        + (m3 * (state[12] - state[6]) / R32**3)
    )

    der[9] = G * (
        (m1 * (state[2] - state[8]) / R12**3)
        + (m3 * (state[14] - state[8]) / R32**3)
    )

    der[11] = G * (
        (m1 * (state[4] - state[10]) / R12**3)
        + (m3 * (state[16] - state[10]) / R32**3)
    )

    # Mass 3
    der[13] = G * (
        (m1 * (state[0] - state[12]) / R13**3)
        + (m2 * (state[6] - state[12]) / R23**3)
    )

    der[15] = G * (
        (m1 * (state[2] - state[14]) / R13**3)
        + (m2 * (state[8] - state[14]) / R23**3)
    )

    der[17] = G * (
        (m1 * (state[4] - state[16]) / R13**3)
        + (m2 * (state[10] - state[16]) / R23**3)
    )

    return der



# ENERGY FUNCTIONS


def extract_positions_velocities(state):
    r1 = np.array([state[0], state[2], state[4]])
    v1 = np.array([state[1], state[3], state[5]])

    r2 = np.array([state[6], state[8], state[10]])
    v2 = np.array([state[7], state[9], state[11]])

    r3 = np.array([state[12], state[14], state[16]])
    v3 = np.array([state[13], state[15], state[17]])

    positions = np.array([r1, r2, r3])
    velocities = np.array([v1, v2, v3])

    return positions, velocities


def compute_total_energy(state):
    positions, velocities = extract_positions_velocities(state)

    kinetic_energy = 0.0
    for i in range(3):
        kinetic_energy += 0.5 * masses[i] * np.linalg.norm(velocities[i])**2

    potential_energy = 0.0
    eps = 1e-12

    for i in range(3):
        for j in range(i + 1, 3):
            rij = np.linalg.norm(positions[j] - positions[i])
            rij = max(rij, eps)
            potential_energy += -G * masses[i] * masses[j] / rij

    total_energy = kinetic_energy + potential_energy

    return total_energy, kinetic_energy, potential_energy


def compute_energy_history(solution):
    total_energy = []
    kinetic_energy = []
    potential_energy = []

    for i in range(solution.y.shape[1]):
        state = solution.y[:, i]
        E, K, U = compute_total_energy(state)

        total_energy.append(E)
        kinetic_energy.append(K)
        potential_energy.append(U)

    total_energy = np.array(total_energy)
    kinetic_energy = np.array(kinetic_energy)
    potential_energy = np.array(potential_energy)

    E0 = total_energy[0]

    if abs(E0) < 1e-14:
        relative_energy_drift = np.abs(total_energy - E0)
    else:
        relative_energy_drift = np.abs((total_energy - E0) / E0)

    return total_energy, kinetic_energy, potential_energy, relative_energy_drift



# ENERGY CONSERVATION CONTROL


def rescale_velocities_to_conserve_energy(state, target_energy):
    current_total, current_kinetic, current_potential = compute_total_energy(state)

    target_kinetic = target_energy - current_potential

    if current_kinetic <= 0 or target_kinetic <= 0:
        return state

    scale_factor = np.sqrt(target_kinetic / current_kinetic)

    corrected_state = state.copy()

    corrected_state[1] *= scale_factor
    corrected_state[3] *= scale_factor
    corrected_state[5] *= scale_factor

    corrected_state[7] *= scale_factor
    corrected_state[9] *= scale_factor
    corrected_state[11] *= scale_factor

    corrected_state[13] *= scale_factor
    corrected_state[15] *= scale_factor
    corrected_state[17] *= scale_factor

    return corrected_state


def simulate_with_energy_control(state0, T, tolerance=1e-4):
    states = [np.array(state0, dtype=float)]
    correction_flags = []

    E0, _, _ = compute_total_energy(states[0])

    for i in range(len(T) - 1):
        t_start = T[i]
        t_end = T[i + 1]

        current_state = states[-1]

        step_solution = integrate.solve_ivp(
            der_state,
            (t_start, t_end),
            current_state,
            t_eval=[t_end],
            method=solver_method,
            rtol=1e-9,
            atol=1e-9
        )

        if not step_solution.success:
            print("\nWARNING: Energy-controlled solver stopped early.")
            print("Message:", step_solution.message)
            break

        next_state = step_solution.y[:, -1]

        E_next, _, _ = compute_total_energy(next_state)

        if abs(E0) < 1e-14:
            relative_error = abs(E_next - E0)
        else:
            relative_error = abs((E_next - E0) / E0)

        if relative_error > tolerance:
            next_state = rescale_velocities_to_conserve_energy(next_state, E0)
            correction_flags.append(1)
        else:
            correction_flags.append(0)

        states.append(next_state)

    states = np.array(states).T
    correction_flags = np.array(correction_flags)

    return states, correction_flags



# SMALL PERTURBATION ANALYSIS


def create_perturbed_state(state0, index=1, epsilon=1e-5):
    perturbed_state = np.array(state0, dtype=float).copy()
    perturbed_state[index] += epsilon
    return perturbed_state


def compute_trajectory_divergence(sol_original, sol_perturbed):
    divergence = []

    min_len = min(sol_original.y.shape[1], sol_perturbed.y.shape[1])

    for i in range(min_len):
        original_state = sol_original.y[:, i]
        perturbed_state = sol_perturbed.y[:, i]

        original_positions, _ = extract_positions_velocities(original_state)
        perturbed_positions, _ = extract_positions_velocities(perturbed_state)

        diff = original_positions - perturbed_positions
        D = np.sqrt(np.sum(diff**2))

        divergence.append(D)

    return np.array(divergence)



# EXTRA: QIFENG HE BOUND STATE CHECK


def check_bound_state(state):
    total_energy, kinetic_energy, potential_energy = compute_total_energy(state)

    if total_energy < 0:
        return "Bound state", total_energy, kinetic_energy, potential_energy
    else:
        return "Unbound state", total_energy, kinetic_energy, potential_energy



# ORIGINAL SIMULATION


sol = integrate.solve_ivp(
    der_state,
    (0, tf),
    state0,
    t_eval=T,
    method=solver_method,
    rtol=1e-9,
    atol=1e-9
)

if not sol.success:
    print("\nWARNING: Original solver did not finish successfully.")
    print("Solver message:", sol.message)

time_original = sol.t

aX = sol.y[0]
ay = sol.y[2]
az = sol.y[4]

bx = sol.y[6]
by = sol.y[8]
bz = sol.y[10]

cx = sol.y[12]
cy = sol.y[14]
cz = sol.y[16]



# ENERGY DRIFT RESULTS


total_energy, kinetic_energy, potential_energy, energy_drift = compute_energy_history(sol)

bound_result, E_final, K_final, U_final = check_bound_state(sol.y[:, -1])

print("\n===== ORIGINAL SIMULATION RESULTS =====")
print("Final bound-state result:", bound_result)
print("Final total energy:", E_final)
print("Final kinetic energy:", K_final)
print("Final potential energy:", U_final)
print("Maximum relative energy drift:", np.max(energy_drift))



# ENERGY CONTROL SIMULATION


controlled_states, correction_flags = simulate_with_energy_control(
    state0,
    T,
    tolerance=energy_tolerance
)

controlled_total_energy = []

for i in range(controlled_states.shape[1]):
    E, _, _ = compute_total_energy(controlled_states[:, i])
    controlled_total_energy.append(E)

controlled_total_energy = np.array(controlled_total_energy)

if abs(controlled_total_energy[0]) < 1e-14:
    controlled_energy_drift = np.abs(controlled_total_energy - controlled_total_energy[0])
else:
    controlled_energy_drift = np.abs(
        (controlled_total_energy - controlled_total_energy[0])
        / controlled_total_energy[0]
    )

controlled_time = T[:len(controlled_energy_drift)]

print("\n===== ENERGY CONTROL RESULTS =====")
print("Number of energy corrections applied:", np.sum(correction_flags))
print("Maximum controlled relative energy drift:", np.max(controlled_energy_drift))



# SMALL PERTURBATION SIMULATION


perturbed_state0 = create_perturbed_state(
    state0,
    index=perturb_index,
    epsilon=perturb_epsilon
)

sol_perturbed = integrate.solve_ivp(
    der_state,
    (0, tf),
    perturbed_state0,
    t_eval=T,
    method=solver_method,
    rtol=1e-9,
    atol=1e-9
)

if not sol_perturbed.success:
    print("\nWARNING: Perturbed solver did not finish successfully.")
    print("Solver message:", sol_perturbed.message)

trajectory_divergence = compute_trajectory_divergence(sol, sol_perturbed)

divergence_time = time_original[:len(trajectory_divergence)]

print("\n===== PERTURBATION RESULTS =====")
print("Perturbation index:", perturb_index)
print("Perturbation epsilon:", perturb_epsilon)
print("Maximum trajectory divergence:", np.max(trajectory_divergence))



# PLOTS


plt.figure()
plt.plot(time_original, total_energy, label="Original Total Energy")
plt.xlabel("Time")
plt.ylabel("Total Energy")
plt.title("Total Mechanical Energy Over Time")
plt.legend()
plt.grid()
plt.show()

plt.figure()
plt.plot(time_original, energy_drift, label="Original Energy Drift")
plt.xlabel("Time")
plt.ylabel("Relative Energy Drift")
plt.title("Relative Energy Drift Over Time")
plt.legend()
plt.grid()
plt.show()

plt.figure()
plt.plot(time_original, energy_drift, label="Original")
plt.plot(controlled_time, controlled_energy_drift, label="Energy Conservation Control")
plt.xlabel("Time")
plt.ylabel("Relative Energy Drift")
plt.title("Original vs Energy-Controlled Drift")
plt.legend()
plt.grid()
plt.show()

plt.figure()
plt.plot(divergence_time, trajectory_divergence, label="Trajectory Divergence")
plt.xlabel("Time")
plt.ylabel("Divergence")
plt.title("Small Perturbation Analysis")
plt.legend()
plt.grid()
plt.show()



# 3D TRAJECTORY PLOT


fig = plt.figure()
ax = fig.add_subplot(
    111,
    projection="3d",
    autoscale_on=False,
    xlim=bounds,
    ylim=bounds,
    zlim=bounds
)

ax.plot(aX, ay, az, label="Body 1")
ax.plot(bx, by, bz, label="Body 2")
ax.plot(cx, cy, cz, label="Body 3")

ax.set_xlabel("x")
ax.set_ylabel("y")
ax.set_zlabel("z")
ax.set_title("Three-Body Trajectories")
ax.legend()
ax.grid()

plt.show()



# OPTIONAL ANIMATION


make_animation = get_string_input("Create animation? yes/no", "no")

if make_animation.lower() == "yes":
    fig = plt.figure()

    ax = fig.add_subplot(
        111,
        projection="3d",
        autoscale_on=False,
        xlim=bounds,
        ylim=bounds,
        zlim=bounds
    )

    ax.grid()

    mass1, = ax.plot([], [], [], "yo", markersize=12)
    mass2, = ax.plot([], [], [], "bo", markersize=8)
    mass3, = ax.plot([], [], [], "ro", markersize=8)

    time_template = "time = "
    time_text = ax.text2D(0.05, 0.90, "", transform=ax.transAxes)

    def animate(i):
        if i >= len(aX):
            i = len(aX) - 1

        mass1.set_data([aX[i]], [ay[i]])
        mass1.set_3d_properties([az[i]])

        ax.plot(
            [aX[i - 1], aX[i]],
            [ay[i - 1], ay[i]],
            [az[i - 1], az[i]],
            "r"
        )

        mass2.set_data([bx[i]], [by[i]])
        mass2.set_3d_properties([bz[i]])

        ax.plot(
            [bx[i - 1], bx[i]],
            [by[i - 1], by[i]],
            [bz[i - 1], bz[i]],
            "g"
        )

        mass3.set_data([cx[i]], [cy[i]])
        mass3.set_3d_properties([cz[i]])

        ax.plot(
            [cx[i - 1], cx[i]],
            [cy[i - 1], cy[i]],
            [cz[i - 1], cz[i]],
            "b"
        )

        time_text.set_text(time_template + "{:4.1f}".format(time_original[i]) + " s")

        return mass1, mass2, mass3, time_text

    ani = animation.FuncAnimation(
        fig,
        animate,
        frames=np.arange(1, len(time_original)),
        interval=1,
        blit=False
    )

    plt.show()
