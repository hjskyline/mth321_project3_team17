import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from pathlib import Path
from time import perf_counter
from scipy.sparse.linalg import expm_multiply

from heat_solver import (
    build_operator,
    solve_ftcs,
    solve_cn,
    get_time_steps
)

from reference import initial_condition
from metrics import l2_error


# ========================================
# Step 1: Set the experiment parameters
# ========================================

N = 99
T = 0.1
h = 1.0 / (N + 1)

alpha_values = [0, 1, 2, 4]

repeats = 5

target_error = 1e-5

solvers = {
    "FTCS": solve_ftcs,
    "CN": solve_cn
}


# Create the output folder
output_dir = Path(__file__).resolve().parent / "results"
output_dir.mkdir(exist_ok=True)


# ========================================
# Step 2: Define a runtime measurement function
# ========================================

def measure_runtime(solver, N, alpha, T, dt):

    runtimes = []

    # Run once before measuring the runtime
    solver(N, alpha, T, dt, initial_condition)

    # Repeat the calculation several times
    for i in range(repeats):

        start = perf_counter()

        x, U = solver(
            N,
            alpha,
            T,
            dt,
            initial_condition
        )

        end = perf_counter()

        runtimes.append(end - start)

    # Use the median to reduce timing fluctuations
    median_runtime = np.median(runtimes)

    return x, U, median_runtime


# ========================================
# Step 3: Calculate the reference solutions
# ========================================

references = {}

for alpha in alpha_values:

    # Build the spatial operator
    x, h, L = build_operator(N, alpha)

    # Set the initial values
    U0 = initial_condition(x[1:-1])

    # Calculate the semidiscrete exact solution
    U_ref_interior = expm_multiply(T * L, U0)

    # Add the zero boundary values
    U_ref = np.zeros(N + 2)
    U_ref[1:-1] = U_ref_interior

    references[alpha] = U_ref


# ========================================
# Experiment 5A: Same time step
# ========================================

same_step_results = []

for alpha in alpha_values:

    print(f"\nSame time step: alpha = {alpha}")

    # Calculate the sufficient stability limit
    k_max = 1.0 + alpha

    dt_limit = h**2 / (2 * k_max)

    # Choose a stable time step for both methods
    requested_dt = 0.9 * dt_limit

    n_steps, dt = get_time_steps(
        T, requested_dt
    )

    for method, solver in solvers.items():

        # Measure the runtime
        x, U, runtime = measure_runtime(
            solver,
            N,
            alpha,
            T,
            dt
        )

        # Calculate the temporal error
        error = l2_error(
            U,
            references[alpha],
            h
        )

        # Calculate the average cost per time step
        cost_per_step = runtime / n_steps

        same_step_results.append({
            "Alpha": alpha,
            "Method": method,
            "N": N,
            "T": T,
            "dt": dt,
            "Time Steps": n_steps,
            "Runtime (s)": runtime,
            "Cost per Step (s)": cost_per_step,
            "L2 Error": error
        })


# Save the results
same_step_df = pd.DataFrame(same_step_results)

same_step_df.to_csv(
    output_dir / "cost_same_step.csv",
    index=False,
    float_format="%.8e"
)

print("\nSame time step results:")
print(same_step_df.to_string(index=False))


# ========================================
# Experiment 5B: Same error target
# ========================================

same_error_results = []

# Test different numbers of time steps
candidate_steps = [
    10, 20, 40, 80, 160,
    320, 640, 1280, 2560,
    5120, 10240, 20480,
    40960, 81920
]


for alpha in alpha_values:

    print(f"\nSame error target: alpha = {alpha}")

    # Calculate the FTCS stability limit
    dt_limit = h**2 / (2 * (1 + alpha))

    U_ref = references[alpha]

    for method, solver in solvers.items():

        best_steps = None
        best_dt = None

        # Search for a time step that meets the error target
        for n_steps in candidate_steps:

            dt = T / n_steps

            # Skip unstable time steps for FTCS
            if method == "FTCS" and dt > dt_limit:
                continue

            # Calculate the numerical solution
            x, U = solver(
                N,
                alpha,
                T,
                dt,
                initial_condition
            )

            # Calculate the temporal error
            error = l2_error(U, U_ref, h)

            # Stop at the first acceptable time step
            if error <= target_error:

                best_steps = n_steps
                best_dt = dt

                break

        # Report if the target was not reached
        if best_steps is None:

            print(
                f"{method}: error target not reached"
            )

            same_error_results.append({
                "Alpha": alpha,
                "Method": method,
                "Target Error": target_error,
                "Time Steps": np.nan,
                "dt": np.nan,
                "L2 Error": np.nan,
                "Runtime (s)": np.nan,
                "Target Met": False
            })

            continue

        # Measure runtime only after selecting the time step
        x, U, runtime = measure_runtime(
            solver,
            N,
            alpha,
            T,
            best_dt
        )

        final_error = l2_error(
            U,
            U_ref,
            h
        )

        same_error_results.append({
            "Alpha": alpha,
            "Method": method,
            "Target Error": target_error,
            "Time Steps": best_steps,
            "dt": best_dt,
            "L2 Error": final_error,
            "Runtime (s)": runtime,
            "Target Met": final_error <= target_error
        })


# Save the results
same_error_df = pd.DataFrame(same_error_results)

same_error_df.to_csv(
    output_dir / "cost_same_error.csv",
    index=False,
    float_format="%.8e"
)

print("\nSame error target results:")
print(same_error_df.to_string(index=False))


# ========================================
# Step 4: Plot the computational cost
# ========================================

fig, axes = plt.subplots(
    2, 2,
    figsize=(11, 8)
)


for method in ["FTCS", "CN"]:

    # Results using the same time step
    data1 = same_step_df[
        same_step_df["Method"] == method
    ]

    # Results using the same error target
    data2 = same_error_df[
        (same_error_df["Method"] == method)
        & (same_error_df["Target Met"])
    ]

    # Runtime with the same time step
    axes[0, 0].plot(
        data1["Alpha"],
        data1["Runtime (s)"],
        "o-",
        label=method
    )

    # Average cost per time step
    axes[0, 1].plot(
        data1["Alpha"],
        data1["Cost per Step (s)"] * 1e6,
        "o-",
        label=method
    )

    # Number of time steps for the same error target
    axes[1, 0].semilogy(
        data2["Alpha"],
        data2["Time Steps"],
        "o-",
        label=method
    )

    # Runtime for the same error target
    axes[1, 1].semilogy(
        data2["Alpha"],
        data2["Runtime (s)"],
        "o-",
        label=method
    )


axes[0, 0].set_title("Runtime: same time step")
axes[0, 0].set_ylabel("Runtime (s)")

axes[0, 1].set_title("Average cost per step")
axes[0, 1].set_ylabel("Cost per step (microseconds)")

axes[1, 0].set_title("Time steps: same error target")
axes[1, 0].set_ylabel("Number of time steps")

axes[1, 1].set_title("Runtime: same error target")
axes[1, 1].set_ylabel("Runtime (s)")


for ax in axes.flat:

    ax.set_xlabel(r"Diffusivity parameter $\alpha$")

    ax.set_xticks(alpha_values)

    ax.legend()

    ax.grid(alpha=0.2)


plt.tight_layout()

plt.savefig(
    output_dir / "computational_cost.png",
    dpi=300,
    bbox_inches="tight"
)


# ========================================
# Step 5: Calculate the speedup
# ========================================

summary = []

for alpha in alpha_values:

    ftcs = same_error_df[
        (same_error_df["Alpha"] == alpha)
        & (same_error_df["Method"] == "FTCS")
    ].iloc[0]

    cn = same_error_df[
        (same_error_df["Alpha"] == alpha)
        & (same_error_df["Method"] == "CN")
    ].iloc[0]

    # Only compare cases that meet the error target
    if not ftcs["Target Met"] or not cn["Target Met"]:
        continue

    # Compare the runtime of the two methods
    speedup = (
        ftcs["Runtime (s)"]
        / cn["Runtime (s)"]
    )

    step_ratio = (
        ftcs["Time Steps"]
        / cn["Time Steps"]
    )

    summary.append({
        "Alpha": alpha,
        "Target Error": target_error,
        "FTCS Error": ftcs["L2 Error"],
        "CN Error": cn["L2 Error"],
        "FTCS Steps": ftcs["Time Steps"],
        "CN Steps": cn["Time Steps"],
        "FTCS Runtime (s)": ftcs["Runtime (s)"],
        "CN Runtime (s)": cn["Runtime (s)"],
        "Step Ratio": step_ratio,
        "CN Speedup": speedup
    })


summary_df = pd.DataFrame(summary)

summary_df.to_csv(
    output_dir / "cost_summary.csv",
    index=False,
    float_format="%.8e"
)

print("\nComputational cost summary:")
print(summary_df.to_string(index=False))

plt.show()
