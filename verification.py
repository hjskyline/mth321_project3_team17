import numpy as np
import matplotlib.pyplot as plt
from pathlib import Path
import pandas as pd

from heat_solver import solve_ftcs, solve_cn

from reference import (
    initial_condition,
    exact_constant,
    exact_manufactured,
    manufactured_source
)

from metrics import l2_error, linf_error


# Step 1: Set the experiment parameters
N = 99
T = 0.1
dt = 0.00002

h = 1.0 / (N + 1)


# Step 2: Create a folder to save the results
output_dir = Path(__file__).resolve().parent / "results"
output_dir.mkdir(exist_ok=True)


# ----------------------------------------
# Experiment 1A: Constant-coefficient case
# ----------------------------------------

alpha = 0

# Solve the equation using FTCS
x, U_ftcs = solve_ftcs(
    N, alpha, T, dt, initial_condition
)

# Solve the equation using Crank-Nicolson
x, U_cn = solve_cn(
    N, alpha, T, dt, initial_condition
)

# Calculate the exact solution
U_exact = exact_constant(x, T)

# Calculate the numerical errors
print("Experiment 1A: Constant coefficient")

print("FTCS L2 error:", l2_error(U_ftcs, U_exact, h))
print("FTCS Linf error:", linf_error(U_ftcs, U_exact))

print("CN L2 error:", l2_error(U_cn, U_exact, h))
print("CN Linf error:", linf_error(U_cn, U_exact))


# ----------------------------------------
# Experiment 1B: Variable-coefficient case
# ----------------------------------------

alpha = 1

# Define the source term for alpha = 1
def source(x, t):
    return manufactured_source(x, t, alpha)


# Solve the equation with the source term
x, U_ftcs_var = solve_ftcs(
    N, alpha, T, dt,
    initial_condition, source=source
)

x, U_cn_var = solve_cn(
    N, alpha, T, dt,
    initial_condition, source=source
)

# Calculate the manufactured solution
U_exact_var = exact_manufactured(x, T)

# Calculate the numerical errors
print("\nExperiment 1B: Variable coefficient")

print("FTCS L2 error:",
      l2_error(U_ftcs_var, U_exact_var, h))

print("FTCS Linf error:",
      linf_error(U_ftcs_var, U_exact_var))

print("CN L2 error:",
      l2_error(U_cn_var, U_exact_var, h))

print("CN Linf error:",
      linf_error(U_cn_var, U_exact_var))




# Save the error results in a table
error_results = pd.DataFrame({
    "Case": [
        "Constant coefficient",
        "Constant coefficient",
        "Variable coefficient",
        "Variable coefficient"
    ],

    "Alpha": [0, 0, 1, 1],

    "Method": ["FTCS", "CN", "FTCS", "CN"],

    "N": [N, N, N, N],

    "dt": [dt, dt, dt, dt],

    "T": [T, T, T, T],

    "L2 Error": [
        l2_error(U_ftcs, U_exact, h),
        l2_error(U_cn, U_exact, h),
        l2_error(U_ftcs_var, U_exact_var, h),
        l2_error(U_cn_var, U_exact_var, h)
    ],

    "Linf Error": [
        linf_error(U_ftcs, U_exact),
        linf_error(U_cn, U_exact),
        linf_error(U_ftcs_var, U_exact_var),
        linf_error(U_cn_var, U_exact_var)
    ]
})

# Save the table as a CSV file
error_results.to_csv(
    output_dir / "verification_errors.csv",
    index=False,
    float_format="%.8e"
)

# Display the error table in the terminal
print("\nVerification Error Table:")
print(error_results.to_string(index=False))





# ----------------------------------------
# Step 3: Plot the numerical solutions
# ----------------------------------------

fig, axes = plt.subplots(1, 2, figsize=(11, 4.5))

# Plot the constant-coefficient results
axes[0].plot(x, U_exact, "k-",
             label="Exact", linewidth=2)

axes[0].plot(x, U_ftcs, "--",
             label="FTCS")

axes[0].plot(x, U_cn, ":",
             label="CN", linewidth=2)

axes[0].set_title("Constant coefficient")
axes[0].set_xlabel("Position x")
axes[0].set_ylabel("Temperature")
axes[0].legend()
axes[0].grid(alpha=0.2)


# Plot the variable-coefficient results
axes[1].plot(x, U_exact_var, "k-",
             label="Manufactured solution", linewidth=2)

axes[1].plot(x, U_ftcs_var, "--",
             label="FTCS")

axes[1].plot(x, U_cn_var, ":",
             label="CN", linewidth=2)

axes[1].set_title("Variable coefficient")
axes[1].set_xlabel("Position x")
axes[1].set_ylabel("Temperature")
axes[1].legend()
axes[1].grid(alpha=0.2)

plt.tight_layout()

plt.savefig(
    output_dir / "verification.png",
    dpi=300,
    bbox_inches="tight"
)

plt.show()


# ----------------------------------------
# Step 4: Plot the absolute errors
# ----------------------------------------

fig, axes = plt.subplots(1, 2, figsize=(11, 4.5))

# Constant-coefficient errors
axes[0].plot(
    x, np.abs(U_ftcs - U_exact), label="FTCS"
)

axes[0].plot(
    x, np.abs(U_cn - U_exact), label="CN"
)

axes[0].set_title("Constant coefficient")
axes[0].set_xlabel("Position x")
axes[0].set_ylabel("Absolute error")
axes[0].legend()
axes[0].grid(alpha=0.2)


# Variable-coefficient errors
axes[1].plot(
    x, np.abs(U_ftcs_var - U_exact_var),
    label="FTCS"
)

axes[1].plot(
    x, np.abs(U_cn_var - U_exact_var),
    label="CN"
)

axes[1].set_title("Variable coefficient")
axes[1].set_xlabel("Position x")
axes[1].set_ylabel("Absolute error")
axes[1].legend()
axes[1].grid(alpha=0.2)

plt.tight_layout()

plt.savefig(
    output_dir / "verification_errors.png",
    dpi=300,
    bbox_inches="tight"
)

plt.show()
