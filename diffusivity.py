import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from pathlib import Path

from heat_solver import solve_cn
from reference import initial_condition


# Step 1: Set the experiment parameters
N = 199
h = 1.0 / (N + 1)

dt = 0.0001
T = 0.2

alpha_values = [0, 1, 2, 4]

# Time points used to plot the temperature profiles
snapshot_times = [0.01, 0.05, 0.1, 0.2]

# Time points used to study temperature decay
times = np.linspace(0, T, 41)


# Step 2: Create the output folder
output_dir = Path(__file__).resolve().parent / "results"

output_dir.mkdir(exist_ok=True)


# Step 3: Store the numerical results
results = []

# Store temperature profiles for plotting
profiles = {}


# Step 4: Solve the heat equation for each alpha
for alpha in alpha_values:

    print(f"Running alpha = {alpha}")

    profiles[alpha] = []

    for t in times:

        # Use the initial condition at t = 0
        if t == 0:

            x = np.linspace(0, 1, N + 2)

            U = initial_condition(x)

            U[0] = 0
            U[-1] = 0

        # Solve the equation without a source term
        else:

            x, U = solve_cn(
                N,
                alpha,
                t,
                dt,
                initial_condition
            )

        # Calculate the maximum temperature
        max_temp = np.max(U)

        # Find the position of the maximum temperature
        peak_position = x[np.argmax(U)]

        # Calculate the L2 norm of the temperature
        l2_norm = np.sqrt(
            h * np.sum(U[1:-1]**2)
        )

        # Measure the difference between the left and right sides
        asymmetry = np.max(
            np.abs(U - U[::-1])
        )

        # Save the temperature profile
        profiles[alpha].append(U.copy())

        # Store the calculated values
        results.append({
            "Alpha": alpha,
            "Time": t,
            "Maximum Temperature": max_temp,
            "Peak Position": peak_position,
            "L2 Norm": l2_norm,
            "Asymmetry": asymmetry
        })


# Step 5: Save the results as a CSV file
df = pd.DataFrame(results)

df.to_csv(
    output_dir / "diffusivity_results.csv",
    index=False,
    float_format="%.8e"
)

print("\nFinal-time results:")

print(
    df[np.isclose(df["Time"], T)]
    .to_string(index=False)
)


# Step 6: Plot the temperature profiles
fig, axes = plt.subplots(
    2, 2,
    figsize=(11, 8),
    sharex=True,
    sharey=True
)

for ax, t in zip(axes.flat, snapshot_times):

    # Find the corresponding time index
    index = np.argmin(np.abs(times - t))

    # Compare different diffusion coefficients
    for alpha in alpha_values:

        ax.plot(
            x,
            profiles[alpha][index],
            label=fr"$\alpha={alpha}$",
            linewidth=2
        )

    ax.set_title(f"t = {t}")

    ax.set_xlabel("Position x")
    ax.set_ylabel("Temperature")

    ax.legend()
    ax.grid(alpha=0.2)

plt.tight_layout()

plt.savefig(
    output_dir / "diffusivity_profiles.png",
    dpi=300,
    bbox_inches="tight"
)

plt.show()


# Step 7: Plot the temperature decay
fig, axes = plt.subplots(1, 2, figsize=(11, 4.5))

for alpha in alpha_values:

    data = df[df["Alpha"] == alpha]

    # Maximum temperature over time
    axes[0].plot(
        data["Time"],
        data["Maximum Temperature"],
        label=fr"$\alpha={alpha}$"
    )

    # L2 norm over time
    axes[1].plot(
        data["Time"],
        data["L2 Norm"],
        label=fr"$\alpha={alpha}$"
    )

axes[0].set_title("Maximum temperature")
axes[0].set_xlabel("Time")
axes[0].set_ylabel("Maximum temperature")

axes[1].set_title("Temperature decay")
axes[1].set_xlabel("Time")
axes[1].set_ylabel("L2 norm")

for ax in axes:

    ax.legend()
    ax.grid(alpha=0.2)

plt.tight_layout()

plt.savefig(
    output_dir / "temperature_decay.png",
    dpi=300,
    bbox_inches="tight"
)

plt.show()


# Step 8: Plot the peak position and asymmetry
fig, axes = plt.subplots(1, 2, figsize=(11, 4.5))

for alpha in alpha_values:

    data = df[df["Alpha"] == alpha]

    # Position of the maximum temperature
    axes[0].plot(
        data["Time"],
        data["Peak Position"],
        label=fr"$\alpha={alpha}$"
    )

    # Asymmetry of the temperature profile
    axes[1].plot(
        data["Time"],
        data["Asymmetry"],
        label=fr"$\alpha={alpha}$"
    )

axes[0].set_title("Peak position")
axes[0].set_xlabel("Time")
axes[0].set_ylabel("Position x")

axes[1].set_title("Temperature asymmetry")
axes[1].set_xlabel("Time")
axes[1].set_ylabel("Asymmetry")

for ax in axes:

    ax.legend()
    ax.grid(alpha=0.2)

plt.tight_layout()

plt.savefig(
    output_dir / "temperature_asymmetry.png",
    dpi=300,
    bbox_inches="tight"
)

plt.show()



# Step 9: Check the effect of grid refinement
alpha = 4
test_time = 0.1

# Solution on the original grid
x_coarse, U_coarse = solve_cn(
    N=199,
    alpha=alpha,
    T=test_time,
    dt=0.0001,
    u0=initial_condition
)

# Solution on a finer grid with a smaller time step
x_fine, U_fine = solve_cn(
    N=399,
    alpha=alpha,
    T=test_time,
    dt=0.00005,
    u0=initial_condition
)

# Every second fine-grid node matches a coarse-grid node
U_fine_on_coarse = U_fine[::2]

# Compare the two solutions
difference = np.max(
    np.abs(U_coarse - U_fine_on_coarse)
)

print("\nGrid refinement check:")
print("Alpha:", alpha)
print("Time:", test_time)
print("Maximum difference:", difference)

# Save the refinement result
refinement_results = pd.DataFrame([{
    "Alpha": alpha,
    "Time": test_time,
    "Coarse N": 199,
    "Fine N": 399,
    "Coarse dt": 0.0001,
    "Fine dt": 0.00005,
    "Maximum Difference": difference
}])

refinement_results.to_csv(
    output_dir / "diffusivity_refinement.csv",
    index=False,
    float_format="%.8e"
)



# Step 10: Summarise the results for each alpha
summary = []

for alpha in alpha_values:

    data = df[df["Alpha"] == alpha]

    # Get the results at the final time
    final = data.iloc[-1]

    # Find the largest asymmetry
    peak = data.loc[data["Asymmetry"].idxmax()]

    summary.append({
        "Alpha": alpha,
        "Final Maximum Temperature":
            final["Maximum Temperature"],
        "Final Peak Position":
            final["Peak Position"],
        "Peak Shift":
            0.5 - final["Peak Position"],
        "Final L2 Norm":
            final["L2 Norm"],
        "Maximum Asymmetry":
            peak["Asymmetry"],
        "Time of Maximum Asymmetry":
            peak["Time"] if alpha != 0 else np.nan
    })

# Save the summary table
summary_df = pd.DataFrame(summary)

summary_df.to_csv(
    output_dir / "diffusivity_summary.csv",
    index=False,
    float_format="%.8e"
)

print("\nDiffusivity Summary:")
print(summary_df.to_string(index=False))