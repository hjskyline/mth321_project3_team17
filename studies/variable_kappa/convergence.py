import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from pathlib import Path
from scipy.sparse.linalg import expm_multiply

from heat_solver import (
    build_operator,
    solve_ftcs,
    solve_cn,
    get_time_steps
)

from reference import (
    initial_condition,
    exact_manufactured,
    manufactured_source
)

from metrics import (
    l2_error,
    linf_error,
    convergence_order
)


# ========================================
# Experiment 4A: Spatial convergence
# ========================================

# Step 1: Set the experiment parameters
alpha = 1
T_space = 0.01

N_values = [19, 39, 79, 159]

# Create the output folder
output_dir = Path(__file__).resolve().parent / "results"
output_dir.mkdir(exist_ok=True)


# Define the source term for the manufactured solution
def source(x, t):
    return manufactured_source(x, t, alpha)


# Store the spatial convergence results
spatial_results = []

# Store the previous errors for each method
previous_spatial = {}


# Step 2: Solve the equation on different spatial grids
for N in N_values:

    h = 1.0 / (N + 1)

    # Choose a small time step to reduce temporal error
    requested_dt = 0.1 * h**3

    # Get the actual time step used by the solvers
    _, dt = get_time_steps(T_space, requested_dt)

    print(f"Spatial convergence: N = {N}")

    # Solve using FTCS
    x, U_ftcs = solve_ftcs(
        N,
        alpha,
        T_space,
        requested_dt,
        initial_condition,
        source=source
    )

    # Solve using Crank-Nicolson
    x, U_cn = solve_cn(
        N,
        alpha,
        T_space,
        requested_dt,
        initial_condition,
        source=source
    )

    # Calculate the manufactured solution
    U_exact = exact_manufactured(x, T_space)

    # Store the solutions for both methods
    solutions = {
        "FTCS": U_ftcs,
        "CN": U_cn
    }

    # Calculate the errors for each method
    for method, U in solutions.items():

        error_l2 = l2_error(U, U_exact, h)
        error_linf = linf_error(U, U_exact)

        # No convergence order is available on the first grid
        order_l2 = np.nan
        order_linf = np.nan

        # Compare with the previous spatial grid
        if method in previous_spatial:

            old = previous_spatial[method]

            order_l2 = convergence_order(
                old["L2 Error"],
                error_l2,
                old["h"],
                h
            )

            order_linf = convergence_order(
                old["Linf Error"],
                error_linf,
                old["h"],
                h
            )

        # Save the results
        spatial_results.append({
            "Method": method,
            "Alpha": alpha,
            "N": N,
            "h": h,
            "dt": dt,
            "T": T_space,
            "L2 Error": error_l2,
            "Linf Error": error_linf,
            "L2 Order": order_l2,
            "Linf Order": order_linf
        })

        # Keep the current results for the next grid
        previous_spatial[method] = {
            "h": h,
            "L2 Error": error_l2,
            "Linf Error": error_linf
        }


# Step 3: Save the spatial convergence results
spatial_df = pd.DataFrame(spatial_results)

spatial_df.to_csv(
    output_dir / "spatial_convergence.csv",
    index=False,
    float_format="%.8e"
)

print("\nSpatial convergence results:")
print(spatial_df.to_string(index=False))


# Step 4: Check the remaining temporal error
# Repeat the finest-grid calculation with half the time step

N_check = N_values[-1]
h_check = 1.0 / (N_check + 1)

dt_check = 0.1 * h_check**3

refinement_results = []

for method, solver in [
    ("FTCS", solve_ftcs),
    ("CN", solve_cn)
]:

    # Calculate the solution with the original time step
    x, U_original = solver(
        N_check,
        alpha,
        T_space,
        dt_check,
        initial_condition,
        source=source
    )

    # Repeat with a smaller time step
    x, U_refined = solver(
        N_check,
        alpha,
        T_space,
        dt_check / 2,
        initial_condition,
        source=source
    )

    U_exact = exact_manufactured(x, T_space)

    # Compare the two numerical solutions
    time_difference = l2_error(
        U_original,
        U_refined,
        h_check
    )

    total_error = l2_error(
        U_original,
        U_exact,
        h_check
    )

    ratio = time_difference / total_error

    refinement_results.append({
        "Method": method,
        "N": N_check,
        "L2 Difference": time_difference,
        "Total L2 Error": total_error,
        "Difference / Total Error": ratio
    })


refinement_df = pd.DataFrame(refinement_results)

refinement_df.to_csv(
    output_dir / "spatial_time_check.csv",
    index=False,
    float_format="%.8e"
)

print("\nTemporal error check for spatial convergence:")
print(refinement_df.to_string(index=False))


# ========================================
# Experiment 4B: Temporal convergence
# ========================================

# Step 5: Set the temporal convergence parameters
N_time = 19
T_time = 0.05

dt_values = [
    0.0005,
    0.00025,
    0.000125,
    0.0000625
]

# Keep the spatial grid unchanged
x, h, L = build_operator(N_time, alpha)

# Calculate the initial values at the interior nodes
U0 = initial_condition(x[1:-1])


# Step 6: Calculate the semidiscrete exact solution
# This reference does not contain time discretisation error
U_exact_interior = expm_multiply(
    T_time * L,
    U0
)

# Add the zero boundary values
U_exact_time = np.zeros(N_time + 2)
U_exact_time[1:-1] = U_exact_interior


# Store the temporal convergence results
temporal_results = []

previous_temporal = {}


# Step 7: Solve using different time steps
for requested_dt in dt_values:

    # Get the actual time step used by the solvers
    n_steps, dt = get_time_steps(
        T_time,
        requested_dt
    )

    print(f"Temporal convergence: dt = {dt}")

    # Solve using FTCS
    x, U_ftcs = solve_ftcs(
        N_time,
        alpha,
        T_time,
        requested_dt,
        initial_condition
    )

    # Solve using Crank-Nicolson
    x, U_cn = solve_cn(
        N_time,
        alpha,
        T_time,
        requested_dt,
        initial_condition
    )

    solutions = {
        "FTCS": U_ftcs,
        "CN": U_cn
    }

    # Calculate the temporal errors
    for method, U in solutions.items():

        error_l2 = l2_error(
            U,
            U_exact_time,
            h
        )

        error_linf = linf_error(
            U,
            U_exact_time
        )

        order_l2 = np.nan
        order_linf = np.nan

        # Compare with the previous time step
        if method in previous_temporal:

            old = previous_temporal[method]

            order_l2 = convergence_order(
                old["L2 Error"],
                error_l2,
                old["dt"],
                dt
            )

            order_linf = convergence_order(
                old["Linf Error"],
                error_linf,
                old["dt"],
                dt
            )

        # Save the results
        temporal_results.append({
            "Method": method,
            "Alpha": alpha,
            "N": N_time,
            "h": h,
            "dt": dt,
            "Time Steps": n_steps,
            "T": T_time,
            "L2 Error": error_l2,
            "Linf Error": error_linf,
            "L2 Order": order_l2,
            "Linf Order": order_linf
        })

        # Keep the current results for the next comparison
        previous_temporal[method] = {
            "dt": dt,
            "L2 Error": error_l2,
            "Linf Error": error_linf
        }


# Step 8: Save the temporal convergence results
temporal_df = pd.DataFrame(temporal_results)

temporal_df.to_csv(
    output_dir / "temporal_convergence.csv",
    index=False,
    float_format="%.8e"
)

print("\nTemporal convergence results:")
print(temporal_df.to_string(index=False))


# ========================================
# Step 9: Plot the convergence results
# ========================================

fig, axes = plt.subplots(
    1, 2,
    figsize=(11, 4.5)
)


# Plot the spatial convergence
for method in ["FTCS", "CN"]:

    data = spatial_df[
        spatial_df["Method"] == method
    ]

    axes[0].loglog(
        data["h"],
        data["L2 Error"],
        "o-",
        label=method
    )


# Add a second-order reference line
h_ref = np.array([
    1.0 / (N + 1) for N in N_values
])

space_base = spatial_df[
    spatial_df["Method"] == "CN"
]["L2 Error"].iloc[0]

axes[0].loglog(
    h_ref,
    space_base * (h_ref / h_ref[0])**2,
    "k--",
    label=r"$O(h^2)$"
)

axes[0].set_title("Spatial convergence")
axes[0].set_xlabel("Spatial step h")
axes[0].set_ylabel("L2 error")


# Plot the temporal convergence
for method in ["FTCS", "CN"]:

    data = temporal_df[
        temporal_df["Method"] == method
    ]

    axes[1].loglog(
        data["dt"],
        data["L2 Error"],
        "o-",
        label=method
    )


# Add theoretical reference lines
dt_ref = np.array(dt_values)

ftcs_base = temporal_df[
    temporal_df["Method"] == "FTCS"
]["L2 Error"].iloc[0]

cn_base = temporal_df[
    temporal_df["Method"] == "CN"
]["L2 Error"].iloc[0]

# First-order reference line
axes[1].loglog(
    dt_ref,
    ftcs_base * (dt_ref / dt_ref[0]),
    "k--",
    label=r"$O(\Delta t)$"
)

# Second-order reference line
axes[1].loglog(
    dt_ref,
    cn_base * (dt_ref / dt_ref[0])**2,
    "k:",
    label=r"$O(\Delta t^2)$"
)

axes[1].set_title("Temporal convergence")
axes[1].set_xlabel("Time step")
axes[1].set_ylabel("L2 error")


# Improve the appearance of the figures
for ax in axes:

    ax.legend()
    ax.grid(
        True,
        which="both",
        alpha=0.2
    )

plt.tight_layout()

plt.savefig(
    output_dir / "convergence.png",
    dpi=300,
    bbox_inches="tight"
)


# ========================================
# Step 10: Summarise the convergence orders
# ========================================

summary = []

for method in ["FTCS", "CN"]:

    spatial_data = spatial_df[
        spatial_df["Method"] == method
    ]

    temporal_data = temporal_df[
        temporal_df["Method"] == method
    ]

    # Use the convergence order from the last refinement
    summary.append({
        "Method": method,

        "Expected Spatial Order": 2,

        "Observed Spatial Order":
            spatial_data["L2 Order"].iloc[-1],

        "Expected Temporal Order":
            1 if method == "FTCS" else 2,

        "Observed Temporal Order":
            temporal_data["L2 Order"].iloc[-1]
    })


summary_df = pd.DataFrame(summary)

summary_df.to_csv(
    output_dir / "convergence_summary.csv",
    index=False,
    float_format="%.8e"
)

print("\nConvergence summary:")
print(summary_df.to_string(index=False))

plt.show()
