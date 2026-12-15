import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from pathlib import Path
from scipy.linalg import eigh_tridiagonal

from heat_solver import build_operator
from heat_solver import solve_ftcs, solve_cn

from heat_solver import get_time_steps
# ========================================
# Experiment 3A: Stability limits
# ========================================

# Step 1: Set the experiment parameters
N = 99
alpha_values = [0, 1, 2, 4]

h = 1.0 / (N + 1)


# Step 2: Create the output folder
output_dir = Path(__file__).resolve().parent / "results"
output_dir.mkdir(exist_ok=True)


# Step 3: Store the stability results
stability_results = []


# Step 4: Calculate the stability limit for each alpha
for alpha in alpha_values:

    # Build the spatial operator
    x, h, L = build_operator(N, alpha)

    # Extract the diagonals of the matrix
    main_diag = L.diagonal()
    off_diag = L.diagonal(1)

    # Calculate the eigenvalues
    eigenvalues = eigh_tridiagonal(
        main_diag,
        off_diag,
        eigvals_only=True
    )

    # Find the most negative eigenvalue
    lambda_min = eigenvalues[0]

    # Check that all eigenvalues are negative
    assert np.all(eigenvalues < 0)

    # Calculate the exact finite-grid stability limit
    dt_critical = 2.0 / abs(lambda_min)

    # Calculate the sufficient stability limit
    k_max = 1.0 + alpha
    dt_sufficient = h**2 / (2 * k_max)

    # Compare the two stability limits
    ratio = dt_critical / dt_sufficient

    # Save the results
    stability_results.append({
        "Alpha": alpha,
        "N": N,
        "h": h,
        "Minimum Eigenvalue": lambda_min,
        "Sufficient dt": dt_sufficient,
        "Critical dt": dt_critical,
        "Critical / Sufficient": ratio
    })


# Step 5: Save the stability limits as a CSV file
stability_df = pd.DataFrame(stability_results)

stability_df.to_csv(
    output_dir / "stability_limits.csv",
    index=False,
    float_format="%.8e"
)

print("Stability limits:")
print(stability_df.to_string(index=False))


# Step 6: Plot the stability limits
plt.figure(figsize=(7, 5))

plt.plot(
    stability_df["Alpha"],
    stability_df["Critical dt"],
    "o-",
    label="Spectral stability limit"
)

plt.plot(
    stability_df["Alpha"],
    stability_df["Sufficient dt"],
    "s--",
    label="Sufficient stability limit"
)

plt.xlabel(r"Diffusivity parameter $\alpha$")
plt.ylabel("Maximum time step")
plt.title("FTCS stability limits")

plt.xticks(alpha_values)
plt.legend()
plt.grid(alpha=0.2)

plt.tight_layout()

plt.savefig(
    output_dir / "stability_limits.png",
    dpi=300,
    bbox_inches="tight"
)


# ========================================
# Experiment 3B and 3C:
# Test the predicted stability boundary
# ========================================

# Use two representative variable coefficients
test_alphas = [1, 4]

# Time steps below, at and above the stability limit
step_factors = [0.9, 1.0, 1.1]

n_steps = 20

modal_results = []


# Step 7: Test the stability boundary
for alpha in test_alphas:

    # Build the spatial operator
    x, h, L = build_operator(N, alpha)

    # Calculate the eigenvalues and eigenvectors
    eigenvalues, eigenvectors = eigh_tridiagonal(
        L.diagonal(),
        L.diagonal(1)
    )

    # Select the most negative eigenvalue
    lambda_min = eigenvalues[0]

    # Select its corresponding eigenvector
    v = eigenvectors[:, 0].copy()

    # Normalise the initial mode
    v = v / np.max(np.abs(v))

    # Calculate the critical time step
    dt_critical = 2.0 / abs(lambda_min)

    # Use the eigenvector as the initial condition
    def high_mode(x):
        return v.copy()

    for factor in step_factors:

        # Choose the time step for this test
        dt_test = factor * dt_critical

        # Calculate the theoretical amplification factors
        G_ftcs = 1.0 + dt_test * lambda_min

        G_cn = (
            (1.0 + dt_test * lambda_min / 2)
            / (1.0 - dt_test * lambda_min / 2)
        )

        print(
            f"\nAlpha = {alpha}, "
            f"Step factor = {factor}"
        )

        print("FTCS amplification factor:", G_ftcs)
        print("CN amplification factor:", G_cn)

        # Calculate the solution at each time step
        for n in range(n_steps + 1):

            t = n * dt_test

            # Use the initial condition at t = 0
            if n == 0:

                U_ftcs = v.copy()
                U_cn = v.copy()

            else:

                # Allow unstable time steps for this test
                _, U_ftcs_full = solve_ftcs(
                    N,
                    alpha,
                    T=t,
                    dt=dt_test,
                    u0=high_mode,
                    allow_unstable=True
                )

                # Solve using Crank-Nicolson
                _, U_cn_full = solve_cn(
                    N,
                    alpha,
                    T=t,
                    dt=dt_test,
                    u0=high_mode
                )

                # Only use the interior nodes
                U_ftcs = U_ftcs_full[1:-1]
                U_cn = U_cn_full[1:-1]

            # Project the numerical solutions onto
            # the original eigenvector
            amplitude_ftcs = (
                np.dot(U_ftcs, v) / np.dot(v, v)
            )

            amplitude_cn = (
                np.dot(U_cn, v) / np.dot(v, v)
            )

            # Calculate the number of actual time steps
            # using the same rule as heat_solver.py



            if n == 0:

                actual_steps = 0
                actual_dt = dt_test

            else:

                ratio = t / dt_test

                if np.isclose(
                    ratio,
                    round(ratio),
                    rtol=1e-12,
                    atol=1e-12
                ):
                    actual_steps = max(
                        1, int(round(ratio))
                    )
                else:
                    actual_steps = int(np.ceil(ratio))

                actual_dt = t / actual_steps

            # Check that no extra time step is introduced
            assert actual_steps == n

            # Calculate the amplification factors
            # using the actual time step
            actual_G_ftcs = (
                1.0 + actual_dt * lambda_min
            )

            actual_G_cn = (
                (1.0 + actual_dt * lambda_min / 2)
                / (1.0 - actual_dt * lambda_min / 2)
            )

            # Calculate the theoretical modal amplitudes
            theoretical_ftcs = (
                actual_G_ftcs**actual_steps
            )

            theoretical_cn = (
                actual_G_cn**actual_steps
            )

            # Save the FTCS results
            modal_results.append({
                "Alpha": alpha,
                "Method": "FTCS",
                "Step Factor": factor,
                "Step": n,
                "Actual Steps": actual_steps,
                "Time": t,
                "Requested dt": dt_test,
                "Actual dt": actual_dt,
                "Amplification Factor": actual_G_ftcs,
                "Numerical Amplitude": amplitude_ftcs,
                "Theoretical Amplitude": theoretical_ftcs,
                "Absolute Amplitude": abs(amplitude_ftcs),
                "Modal Error": abs(
                    amplitude_ftcs - theoretical_ftcs
                )
            })

            # Save the CN results
            modal_results.append({
                "Alpha": alpha,
                "Method": "CN",
                "Step Factor": factor,
                "Step": n,
                "Actual Steps": actual_steps,
                "Time": t,
                "Requested dt": dt_test,
                "Actual dt": actual_dt,
                "Amplification Factor": actual_G_cn,
                "Numerical Amplitude": amplitude_cn,
                "Theoretical Amplitude": theoretical_cn,
                "Absolute Amplitude": abs(amplitude_cn),
                "Modal Error": abs(
                    amplitude_cn - theoretical_cn
                )
            })


# Step 8: Save the modal results as a CSV file
modal_df = pd.DataFrame(modal_results)

modal_df.to_csv(
    output_dir / "stability_modes.csv",
    index=False,
    float_format="%.8e"
)


# Compare the numerical and theoretical amplitudes
max_modal_error = modal_df["Modal Error"].max()

print("\nMaximum modal prediction error:")
print(max_modal_error)

# Check that the results agree with the theory
assert max_modal_error < 1e-8

print("Modal stability test passed.")


# Step 9: Plot the modal amplitudes
fig, axes = plt.subplots(
    2, 2,
    figsize=(11, 8)
)

for i, alpha in enumerate(test_alphas):

    for j, method in enumerate(["FTCS", "CN"]):

        ax = axes[i, j]

        for factor in step_factors:

            # Select the results for the current case
            data = modal_df[
                (modal_df["Alpha"] == alpha)
                & (modal_df["Method"] == method)
                & (modal_df["Step Factor"] == factor)
            ]

            # Plot the absolute modal amplitude
            # A small lower limit is used for the log scale
            ax.semilogy(
                data["Step"],
                np.maximum(
                    data["Absolute Amplitude"],
                    1e-16
                ),
                "o-",
                markersize=3,
                label=fr"$s={factor}$"
            )

        ax.set_title(
            fr"{method}, $\alpha={alpha}$"
        )

        ax.set_xlabel("Time step")
        ax.set_ylabel("Absolute modal amplitude")

        ax.legend()
        ax.grid(alpha=0.2)

plt.tight_layout()

plt.savefig(
    output_dir / "stability_modes.png",
    dpi=300,
    bbox_inches="tight"
)


# Step 10: Summarise the final modal amplitudes
summary_df = modal_df[
    modal_df["Step"] == n_steps
][[
    "Alpha",
    "Method",
    "Step Factor",
    "Amplification Factor",
    "Numerical Amplitude",
    "Theoretical Amplitude",
    "Absolute Amplitude",
    "Modal Error"
]].copy()

# Save the summary table
summary_df.to_csv(
    output_dir / "stability_summary.csv",
    index=False,
    float_format="%.8e"
)

print("\nFinal modal amplitudes:")
print(summary_df.to_string(index=False))

# Display all figures
plt.show()

