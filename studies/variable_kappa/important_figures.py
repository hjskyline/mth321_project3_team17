import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from pathlib import Path
from matplotlib.colors import Normalize
from matplotlib.ticker import NullFormatter
from scipy.sparse import eye
from scipy.sparse.linalg import splu

from heat_solver import (
    build_operator,
    solve_cn,
    solve_ftcs
)

from reference import (
    initial_condition,
    exact_manufactured,
    manufactured_source
)

from metrics import linf_error


# ========================================
# Step 1: Figure settings
# ========================================

project_dir = Path(__file__).resolve().parent

results_dir = project_dir / "results"
figure_dir = project_dir / "figures"

figure_dir.mkdir(exist_ok=True)


alpha_colors = {
    0: "#2878B5",
    1: "#E3A04F",
    2: "#168477",
    4: "#8359A3"
}

method_colors = {
    "FTCS": "#2878B5",
    "CN": "#E3A04F"
}

navy = "#20364B"
grey = "#64748B"

alpha_values = [0, 1, 2, 4]


plt.rcParams.update({
    "font.family": "DejaVu Sans",
    "font.size": 11,

    "axes.titlesize": 12,
    "axes.titleweight": "semibold",
    "axes.titlecolor": navy,

    "axes.labelsize": 11,
    "axes.labelcolor": navy,

    "axes.edgecolor": "#94A3B8",
    "axes.linewidth": 0.8,

    "xtick.labelsize": 10,
    "ytick.labelsize": 10,

    "xtick.color": grey,
    "ytick.color": grey,

    "axes.spines.top": False,
    "axes.spines.right": False,

    "legend.frameon": False,
    "legend.fontsize": 10,

    "lines.linewidth": 2.2,

    "figure.facecolor": "white",
    "axes.facecolor": "white",

    "savefig.facecolor": "white",
    "savefig.dpi": 300,

    "mathtext.fontset": "stix",
    "pdf.fonttype": 42
})


# Add light horizontal grid lines
def style_axis(ax):

    ax.grid(
        axis="y",
        color="#CBD5E1",
        alpha=0.45,
        linewidth=0.7
    )

    ax.set_axisbelow(True)


# Add a panel title
def panel_title(ax, letter, title):

    ax.set_title(
        f"({letter}) {title}",
        loc="left",
        pad=12
    )


# Add the main figure title
def main_title(fig, title):

    fig.suptitle(
        title,
        fontsize=17,
        fontweight="bold",
        color=navy
    )


# Save the figure as PNG and PDF
def save_figure(fig, filename, square=False):

    bbox = None if square else "tight"

    fig.savefig(
        figure_dir / f"{filename}.png",
        dpi=300,
        bbox_inches=bbox
    )

    fig.savefig(
        figure_dir / f"{filename}.pdf",
        bbox_inches=bbox
    )

    plt.close(fig)

    print(f"Saved: {filename}")


# ========================================
# Step 2: Physical behaviour
# ========================================

df = pd.read_csv(
    results_dir / "diffusivity_results.csv"
)


fig = plt.figure(
    figsize=(12, 6),
    layout="constrained"
)

gs = fig.add_gridspec(
    2, 2,
    width_ratios=[1.2, 1]
)

ax1 = fig.add_subplot(gs[:, 0])
ax2 = fig.add_subplot(gs[0, 1])
ax3 = fig.add_subplot(gs[1, 1])


for alpha in alpha_values:

    color = alpha_colors[alpha]

    data = df[
        df["Alpha"] == alpha
    ].sort_values("Time")


    # Calculate the temperature profile
    x, U = solve_cn(
        N=199,
        alpha=alpha,
        T=0.05,
        dt=0.0001,
        u0=initial_condition
    )


    # Plot the temperature profile
    ax1.plot(
        x,
        U,
        color=color,
        label=fr"$\alpha={alpha}$"
    )


    # Mark the temperature peak
    peak = np.argmax(U)

    ax1.scatter(
        x[peak],
        U[peak],
        color=color,
        s=38,
        zorder=5
    )


    # Plot the peak position
    ax2.plot(
        data["Time"],
        data["Peak Position"],
        color=color
    )

    final = data.iloc[-1]


    ax2.annotate(
        f'{final["Peak Position"]:.3f}',
        (
            final["Time"],
            final["Peak Position"]
        ),
        xytext=(7, 0),
        textcoords="offset points",
        color=color,
        va="center",
        fontsize=10
    )


    # Plot the temperature asymmetry
    ax3.plot(
        data["Time"],
        data["Asymmetry"],
        color=color
    )


    # Mark the maximum asymmetry
    if alpha != 0:

        peak = data.loc[
            data["Asymmetry"].idxmax()
        ]

        ax3.scatter(
            peak["Time"],
            peak["Asymmetry"],
            color=color,
            s=32,
            zorder=5
        )


# Mark the centre of the domain
ax1.axvline(
    0.5,
    color=grey,
    linestyle=":",
    linewidth=1.2
)


panel_title(
    ax1, "a",
    "Temperature profiles at t = 0.05"
)

panel_title(
    ax2, "b",
    "Leftward peak shift"
)

panel_title(
    ax3, "c",
    "Development of asymmetry"
)


ax1.set_xlabel("Position x")
ax1.set_ylabel("Temperature")

ax1.set_xlim(0, 1)
ax1.set_ylim(bottom=0)


ax2.set_ylabel("Peak position")
ax2.set_xlabel("Time t")

ax2.set_xlim(0, 0.225)
ax2.set_ylim(0.35, 0.52)


ax3.set_xlabel("Time t")
ax3.set_ylabel(r"Asymmetry $A(t)$")

ax3.set_xlim(0, 0.2)
ax3.set_ylim(bottom=0)


for ax in [ax1, ax2, ax3]:

    style_axis(ax)


ax1.legend(
    loc="upper right",
    ncol=2
)


main_title(
    fig,
    "Variable diffusivity breaks temperature symmetry"
)


save_figure(
    fig,
    "physical_behaviour"
)


# ========================================
# Step 3: Square space-time heatmaps
# ========================================

N = 199
dt = 0.0001
T = 0.2

n_steps = int(round(T / dt))

# Save the solution every 20 steps
save_every = 20

heatmap_alphas = [0, 1, 2, 4]


# Create a square figure with four square panels
fig, axes = plt.subplots(
    2, 2,
    figsize=(10, 10),
    sharex=True,
    sharey=True
)

axes = axes.ravel()


fig.subplots_adjust(
    left=0.10,
    right=0.96,
    top=0.87,
    bottom=0.19,
    wspace=0.16,
    hspace=0.22
)


# Use a shared temperature scale
norm = Normalize(
    vmin=0,
    vmax=1
)

heatmap_data = []


for i, (ax, alpha) in enumerate(
    zip(axes, heatmap_alphas)
):

    print(f"Creating heatmap: alpha = {alpha}")


    # Build the spatial operator
    x, h, L = build_operator(
        N,
        alpha
    )


    # Construct the CN matrices
    I = eye(N, format="csc")

    A = I - dt / 2 * L
    B = I + dt / 2 * L


    # Factorise the matrix once
    lu = splu(A.tocsc())


    # Set the initial condition
    U = initial_condition(
        x[1:-1]
    )


    temperatures = []
    saved_times = []


    # Calculate the temperature over time
    for n in range(n_steps + 1):

        if n % save_every == 0 or n == n_steps:

            U_full = np.zeros(N + 2)

            U_full[1:-1] = U

            temperatures.append(
                U_full.copy()
            )

            saved_times.append(
                n * dt
            )


        if n < n_steps:

            U = lu.solve(B @ U)


    temperatures = np.array(
        temperatures
    )

    times = np.array(
        saved_times
    )


    # Find the temperature peak at each time
    peak_indices = np.argmax(
        temperatures,
        axis=1
    )

    peak_positions = x[
        peak_indices
    ]


    # Save the numerical data
    for k, t in enumerate(times):

        for j, position in enumerate(x):

            heatmap_data.append({
                "Alpha": alpha,
                "Time": t,
                "Position": position,
                "Temperature": temperatures[k, j]
            })


    # Plot the temperature heatmap
    heatmap = ax.pcolormesh(
        x,
        times,
        temperatures,
        cmap="viridis",
        norm=norm,
        shading="auto",
        rasterized=True
    )


    # Mark the centre of the domain
    ax.axvline(
        0.5,
        color="white",
        linestyle=":",
        linewidth=1,
        alpha=0.45
    )


    # Plot the temperature peak trajectory
    ax.plot(
        peak_positions,
        times,
        color="white",
        linestyle="--",
        linewidth=2,
        zorder=4
    )


    # Mark the initial peak position
    ax.scatter(
        peak_positions[0],
        times[0],
        color="white",
        edgecolor=navy,
        linewidth=0.6,
        s=35,
        zorder=5,
        clip_on=False
    )


    # Mark the final peak position
    ax.scatter(
        peak_positions[-1],
        times[-1],
        color="white",
        edgecolor=navy,
        linewidth=0.6,
        s=40,
        zorder=5,
        clip_on=False
    )


    # Label the final peak position
    ax.annotate(
        fr"$x_{{peak}}={peak_positions[-1]:.3f}$",
        xy=(
            peak_positions[-1],
            times[-1]
        ),
        xytext=(12, 16),
        textcoords="offset points",
        color="white",
        fontsize=11,
        fontweight="medium",
        arrowprops={
            "arrowstyle": "-",
            "color": "white",
            "linewidth": 0.8
        }
    )


    # Add the panel title
    letter = chr(97 + i)

    ax.set_title(
        fr"({letter}) $\alpha={alpha}$",
        fontsize=14,
        fontweight="semibold",
        pad=10
    )


    # Make every heatmap square
    ax.set_box_aspect(1)

    ax.set_xlim(0, 1)
    ax.set_ylim(T, 0)


    ax.set_xticks(
        [0, 0.25, 0.5, 0.75, 1]
    )

    ax.set_yticks(
        [0, 0.05, 0.1, 0.15, 0.2]
    )

    ax.grid(False)


    for spine in ax.spines.values():

        spine.set_visible(True)
        spine.set_linewidth(0.6)


    # Check the final solution against the original solver
    x_check, U_check = solve_cn(
        N=N,
        alpha=alpha,
        T=T,
        dt=dt,
        u0=initial_condition
    )

    difference = np.max(
        np.abs(
            temperatures[-1] - U_check
        )
    )

    print(
        f"Final solution difference: {difference:.3e}"
    )


    assert np.allclose(
        temperatures[-1],
        U_check,
        atol=1e-10,
        rtol=1e-10
    )


# Set the shared axis labels
axes[0].set_ylabel("Time t")
axes[2].set_ylabel("Time t")

axes[2].set_xlabel("Position x")
axes[3].set_xlabel("Position x")


# Add the main title
fig.suptitle(
    "Variable Diffusivity and Temperature Evolution",
    fontsize=20,
    fontweight="bold",
    color=navy,
    y=0.96
)


# Add the subtitle
fig.text(
    0.5,
    0.915,
    "Increasing diffusivity accelerates cooling "
    "and shifts the temperature peak",
    ha="center",
    color=grey,
    fontsize=11
)


# Create one shared horizontal colour bar
cbar_ax = fig.add_axes(
    [0.23, 0.095, 0.54, 0.018]
)

cbar = fig.colorbar(
    heatmap,
    cax=cbar_ax,
    orientation="horizontal"
)

cbar.set_label(
    r"Temperature $u(x,t)$",
    fontsize=11,
    color=navy
)

cbar.set_ticks(
    [0, 0.25, 0.5, 0.75, 1]
)

cbar.outline.set_linewidth(0.6)


# Explain the peak trajectory
fig.text(
    0.5,
    0.035,
    "White dashed line: temperature peak trajectory",
    ha="center",
    color=grey,
    fontsize=10
)


# Save an exactly square figure
save_figure(
    fig,
    "space_time_heatmap",
    square=True
)


# Save the heatmap data
heatmap_df = pd.DataFrame(
    heatmap_data
)

heatmap_df.to_csv(
    figure_dir / "space_time_heatmap_data.csv",
    index=False,
    float_format="%.8e"
)


# ========================================
# Step 4: Stability and accuracy
# ========================================

stability = pd.read_csv(
    results_dir / "stability_limits.csv"
).sort_values("Alpha")

spatial = pd.read_csv(
    results_dir / "spatial_convergence.csv"
)

temporal = pd.read_csv(
    results_dir / "temporal_convergence.csv"
)

summary = pd.read_csv(
    results_dir / "convergence_summary.csv"
)


fig, axes = plt.subplots(
    1, 3,
    figsize=(14, 4.8),
    layout="constrained"
)

ax1, ax2, ax3 = axes


# ----------------------------------------
# Panel A: Stability limits
# ----------------------------------------

ax1.plot(
    stability["Alpha"],
    stability["Critical dt"] * 1e5,
    color="#2878B5",
    marker="o",
    label="Spectral limit"
)

ax1.plot(
    stability["Alpha"],
    stability["Sufficient dt"] * 1e5,
    color="#64748B",
    linestyle="--",
    marker="s",
    markerfacecolor="white",
    label="Sufficient limit"
)


first = stability.loc[
    stability["Alpha"] == 0,
    "Critical dt"
].iloc[0]

last = stability.loc[
    stability["Alpha"] == 4,
    "Critical dt"
].iloc[0]

reduction = (
    1 - last / first
) * 100


ax1.annotate(
    f"{reduction:.1f}% reduction",
    xy=(4, last * 1e5),
    xytext=(1.1, 3.5),
    fontsize=11,
    fontweight="bold",
    color=navy,
    arrowprops={
        "arrowstyle": "->",
        "color": grey,
        "linewidth": 1
    }
)


ax1.set_xlabel(
    r"Diffusivity parameter $\alpha$"
)

ax1.set_ylabel(
    r"Maximum time step ($\times10^{-5}$)"
)

ax1.set_xticks(alpha_values)

ax1.legend(loc="upper right")


# ----------------------------------------
# Panel B: Spatial convergence
# ----------------------------------------

for method in ["FTCS", "CN"]:

    data = spatial[
        spatial["Method"] == method
    ].sort_values("h")

    ax2.loglog(
        data["h"],
        data["L2 Error"],
        color=method_colors[method],
        marker="o" if method == "FTCS" else "s",
        markersize=7 if method == "FTCS" else 4,
        markerfacecolor="white",
        linestyle="-" if method == "FTCS" else "--",
        label=method
    )


data = spatial[
    spatial["Method"] == "CN"
].sort_values("h")

h_ref = data["h"].to_numpy()

error_ref = (
    data["L2 Error"].iloc[0]
    * (h_ref / h_ref[0])**2
)


# Add an offset second-order reference line
ax2.loglog(
    h_ref,
    error_ref * 0.55,
    color=grey,
    linestyle=":",
    linewidth=1.5,
    label=r"$O(h^2)$"
)


ax2.text(
    0.05,
    0.92,
    r"$p\approx2$ for both methods",
    transform=ax2.transAxes,
    color=navy,
    fontsize=11
)

ax2.set_xlabel("Spatial step h")

ax2.set_ylabel(
    r"Discrete $L^2$ error"
)

ax2.legend(loc="lower right")


ax2.set_xticks(
    [0.00625, 0.0125, 0.025, 0.05],
    ["0.00625", "0.0125", "0.025", "0.05"]
)


# ----------------------------------------
# Panel C: Temporal convergence
# ----------------------------------------

for method in ["FTCS", "CN"]:

    data = temporal[
        temporal["Method"] == method
    ].sort_values("dt")


    ax3.loglog(
        data["dt"],
        data["L2 Error"],
        color=method_colors[method],
        marker="o",
        label=method
    )


    p = 1 if method == "FTCS" else 2

    dt_ref = data["dt"].to_numpy()

    error_ref = (
        data["L2 Error"].iloc[0]
        * (dt_ref / dt_ref[0])**p
    )


    # Add the theoretical reference slope
    ax3.loglog(
        dt_ref,
        error_ref * 0.55,
        color=method_colors[method],
        linestyle=":",
        linewidth=1.3,
        alpha=0.8
    )


    order = summary.loc[
        summary["Method"] == method,
        "Observed Temporal Order"
    ].iloc[0]


    ax3.text(
        0.06,
        0.82 if method == "FTCS" else 0.37,
        f"{method}: p = {order:.3f}",
        transform=ax3.transAxes,
        color=method_colors[method],
        fontsize=11,
        fontweight="bold"
    )


ax3.set_xlabel(
    r"Time step $\Delta t$"
)

ax3.set_ylabel(
    r"Discrete $L^2$ error"
)


ax3.set_xticks(
    [
        0.0000625,
        0.000125,
        0.00025,
        0.0005
    ],
    [
        r"$6.25\times10^{-5}$",
        r"$1.25\times10^{-4}$",
        r"$2.5\times10^{-4}$",
        r"$5\times10^{-4}$"
    ]
)

ax3.tick_params(
    axis="x",
    labelsize=8
)


for ax in [ax2, ax3]:

    ax.xaxis.set_minor_formatter(
        NullFormatter()
    )

    ax.yaxis.set_minor_formatter(
        NullFormatter()
    )


panel_title(
    ax1, "a",
    "FTCS stability limit"
)

panel_title(
    ax2, "b",
    "Spatial convergence"
)

panel_title(
    ax3, "c",
    "Temporal convergence"
)


for ax in axes:

    style_axis(ax)


main_title(
    fig,
    "Stability restriction tightens, but accuracy is retained"
)

save_figure(
    fig,
    "stability_accuracy"
)


# ========================================
# Step 5: Computational efficiency
# ========================================

same_step = pd.read_csv(
    results_dir / "cost_same_step.csv"
)

same_error = pd.read_csv(
    results_dir / "cost_same_error.csv"
)

cost_summary = pd.read_csv(
    results_dir / "cost_summary.csv"
)


fig, axes = plt.subplots(
    1, 3,
    figsize=(14, 4.8),
    layout="constrained"
)

ax1, ax2, ax3 = axes


positions = np.arange(
    len(alpha_values)
)

width = 0.32


# Keep the cases that meet the error target
target_met = (
    same_error["Target Met"]
    .astype(str)
    .str.lower()
    .eq("true")
)

valid = same_error[target_met]


for i, method in enumerate(["FTCS", "CN"]):

    color = method_colors[method]

    offset = (
        -width / 2 if i == 0
        else width / 2
    )


    data1 = same_step[
        same_step["Method"] == method
    ].set_index(
        "Alpha"
    ).reindex(
        alpha_values
    )


    data2 = valid[
        valid["Method"] == method
    ].set_index(
        "Alpha"
    ).reindex(
        alpha_values
    )


    # Runtime using the same time step
    ax1.bar(
        positions + offset,
        data1["Runtime (s)"] * 1000,
        width=width,
        color=color,
        label=method
    )


    # Time steps for the same error target
    ax2.bar(
        positions + offset,
        data2["Time Steps"],
        width=width,
        color=color,
        label=method
    )


    # Runtime for the same error target
    ax3.bar(
        positions + offset,
        data2["Runtime (s)"] * 1000,
        width=width,
        color=color,
        label=method
    )


ax2.set_yscale("log")
ax3.set_yscale("log")


# Label the time-step counts
for bars in ax2.containers:

    labels = []

    for bar in bars:

        value = bar.get_height()

        if np.isfinite(value):

            labels.append(
                f"{value:,.0f}"
            )

        else:

            labels.append("")


    ax2.bar_label(
        bars,
        labels=labels,
        padding=3,
        fontsize=8
    )


# Label the measured speedup
for i, alpha in enumerate(alpha_values):

    row = cost_summary[
        cost_summary["Alpha"] == alpha
    ]

    if row.empty:

        continue

    row = row.iloc[0]

    speedup = row["CN Speedup"]

    ftcs_runtime = (
        row["FTCS Runtime (s)"] * 1000
    )

    cn_runtime = (
        row["CN Runtime (s)"] * 1000
    )


    ax3.text(
        i,
        max(
            ftcs_runtime,
            cn_runtime
        ) * 1.2,
        f"{speedup:.0f}×",
        color=navy,
        fontsize=10,
        fontweight="bold",
        ha="center"
    )


panel_title(
    ax1, "a",
    "Same time step"
)

panel_title(
    ax2, "b",
    "Steps at matched accuracy"
)

panel_title(
    ax3, "c",
    "Runtime at matched accuracy"
)


ax1.set_ylabel("Runtime (ms)")
ax2.set_ylabel("Number of time steps")
ax3.set_ylabel("Runtime (ms)")


for ax in [ax2, ax3]:

    ymin, ymax = ax.get_ylim()

    ax.set_ylim(
        ymin,
        ymax * 2.2
    )


for ax in axes:

    ax.set_xticks(
        positions,
        alpha_values
    )

    ax.set_xlabel(
        r"Diffusivity parameter $\alpha$"
    )

    style_axis(ax)


ax1.legend(
    loc="upper left"
)


fig.supxlabel(
    r"Matched temporal error target: $E\leq10^{-5}$"
    "  |  Median of five timed runs",
    fontsize=10,
    color=grey
)


main_title(
    fig,
    "Lower cost per step does not guarantee higher efficiency"
)

save_figure(
    fig,
    "cost_efficiency"
)


# ========================================
# Step 6: Verification summary
# ========================================

alpha = 1
N = 99
T = 0.1
dt = 0.00002


# Define the manufactured source term
def source(x, t):

    return manufactured_source(
        x,
        t,
        alpha
    )


# Calculate the FTCS solution
x, U_ftcs = solve_ftcs(
    N,
    alpha,
    T,
    dt,
    initial_condition,
    source=source
)


# Calculate the CN solution
x, U_cn = solve_cn(
    N,
    alpha,
    T,
    dt,
    initial_condition,
    source=source
)


# Calculate the manufactured reference
U_exact = exact_manufactured(
    x,
    T
)


fig, axes = plt.subplots(
    1, 2,
    figsize=(10, 4.5),
    layout="constrained"
)

ax1, ax2 = axes


# Plot the reference solution
ax1.plot(
    x,
    U_exact,
    color=navy,
    linewidth=3,
    label="Manufactured solution"
)


ax1.plot(
    x,
    U_ftcs,
    color=method_colors["FTCS"],
    linestyle="--",
    label="FTCS"
)


ax1.plot(
    x,
    U_cn,
    color=method_colors["CN"],
    linestyle=":",
    linewidth=2.5,
    label="CN"
)


# Plot the absolute errors
ax2.plot(
    x,
    np.abs(
        U_ftcs - U_exact
    ) * 1e5,
    color=method_colors["FTCS"],
    label="FTCS"
)


ax2.plot(
    x,
    np.abs(
        U_cn - U_exact
    ) * 1e5,
    color=method_colors["CN"],
    linestyle="--",
    label="CN"
)


# Calculate the maximum absolute error
max_error = max(
    linf_error(U_ftcs, U_exact),
    linf_error(U_cn, U_exact)
)


ax2.text(
    0.5,
    0.91,
    f"Maximum error = {max_error:.2e}",
    transform=ax2.transAxes,
    ha="center",
    color=navy,
    fontsize=11,
    fontweight="bold"
)


ax2.set_ylim(
    0,
    max_error * 1e5 * 1.4
)


panel_title(
    ax1, "a",
    "Numerical and manufactured solutions"
)

panel_title(
    ax2, "b",
    "Pointwise absolute error"
)


ax1.set_ylabel("Temperature")

ax2.set_ylabel(
    r"Absolute error ($\times10^{-5}$)"
)


for ax in axes:

    ax.set_xlabel("Position x")

    ax.set_xlim(0, 1)

    style_axis(ax)


ax1.legend(
    loc="lower center"
)

ax2.legend(
    loc="upper right",
    bbox_to_anchor=(1, 0.85)
)


main_title(
    fig,
    "Verification of the variable-coefficient solver"
)

save_figure(
    fig,
    "verification_summary"
)


# ========================================
# Step 7: Finish
# ========================================

print("\nAll presentation figures created.")

print(f"Output folder: {figure_dir}")


