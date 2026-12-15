"""Regenerate a deterministic summary figure from the recorded experiments."""

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import NullFormatter


def summary(stability, clinic, errors, path):
    fig, axes = plt.subplots(2, 2, figsize=(10, 7), layout="constrained")
    ax = axes[0, 0]
    for r in (0.49, 0.5, 0.51, 0.55):
        selected = [row for row in stability if row["method"] == "ftcs"
                    and row["mode"] == 63 and row["r"] == r]
        ax.plot([row["step"] for row in selected],
                [abs(row["signed_amplitude"]) for row in selected], label=f"r = {r:g}")
    ax.set(title="FTCS highest mode", xlabel="Step", ylabel="Absolute amplitude")
    ax.set_yscale("log")
    ax.legend()

    ax = axes[0, 1]
    for method, label in (("cn", "CN"), ("rannacher", "Rannacher")):
        selected = [row for row in clinic if row["case"] == "square_pulse"
                    and row["r"] == 5 and row["method"] == method]
        ax.plot([row["step"] for row in selected], [row["high_mode_ratio"] for row in selected],
                marker="o", markersize=3, label=label)
    ax.axhline(0, color="gray", linewidth=0.8)
    ax.set(title="Square pulse, r = 5", xlabel="Step", ylabel="Signed highest-mode ratio")
    ax.legend()

    ax = axes[1, 0]
    spatial = [row for row in errors if row["study"] == "space"]
    ax.loglog([row["h"] for row in spatial], [row["l2_error"] for row in spatial], "o-")
    ax.set(title="Pure spatial error", xlabel="h", ylabel="Discrete L2 error")
    ax.set_xticks([row["h"] for row in spatial], [f"1/{row['intervals']}" for row in spatial])
    ax.xaxis.set_minor_formatter(NullFormatter())

    ax = axes[1, 1]
    for method in ("ftcs", "be", "cn", "rannacher"):
        selected = [row for row in errors if row["study"] == "time" and row["method"] == method]
        dt_values = [row["dt"] for row in selected]
        ax.loglog(dt_values, [row["l2_error"] for row in selected],
                  "o--" if method == "ftcs" else "o-", label=method.upper(),
                  markerfacecolor="none" if method == "ftcs" else None,
                  zorder=3 if method == "ftcs" else 2)
    ax.set(title="Temporal error on a fixed grid", xlabel="Δt", ylabel="Discrete L2 error")
    ax.set_xticks(dt_values, [f"{value:.2g}" for value in dt_values])
    ax.xaxis.set_minor_formatter(NullFormatter())
    ax.legend()
    fig.savefig(path, dpi=160)
    plt.close(fig)
