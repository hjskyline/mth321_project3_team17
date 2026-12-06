"""Publication figures and fixed-axis animations from recorded experiment tables."""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.animation import FuncAnimation, PillowWriter
from matplotlib.colors import LinearSegmentedColormap, ListedColormap, LogNorm, TwoSlopeNorm

from .heat import evolve, grid, rate
from .heat2d import _solver as solver_2d, exact_cross_2d, initial_data_2d
from .studies import ALL, BASE, STARTUP_TOL, profile

COLORS = {
    "FTCS": "#246490",
    "CN": "#b54823",
    "CN2D": "#b54823",
    "Rannacher": "#147466",
    "Rannacher2D": "#147466",
    "Rannacher4q": "#2563eb",
    "Rannacher2x2": "#9333ea",
    "ADI": "#d97706",
    "ADI-Rannacher": "#147466",
    "ADI-Rannacher4q": "#2563eb",
    "Split CN": "#47659a",
    "Split ADI": "#47659a",
}

HEAT_CMAP = LinearSegmentedColormap.from_list(
    "neg_heat",
    [
        (0.00, "#084298"),
        (0.28, "#3b82f6"),
        (0.495, "#dbeafe"),
        (0.50, "#f8fafc"),
        (0.65, "#fde68a"),
        (0.84, "#ea580c"),
        (1.00, "#7f1d1d"),
    ],
)


def finish(fig, path):
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)


plt.rcParams.update({
    "font.size": 11.5,
    "axes.titlesize": 13,
    "axes.labelsize": 11.5,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "legend.frameon": False,
    "figure.facecolor": "white",
})


def panels(title, subtitles, figsize=(11.5, 4.9)):
    fig, axes = plt.subplots(1, len(subtitles), figsize=figsize, layout="constrained")
    fig.suptitle(title, fontsize=17.5, weight="bold", color="#182c3a")
    axes = np.atleast_1d(axes)
    for ax, label in zip(axes, subtitles):
        ax.set_title(label, loc="left", pad=10)
    return fig, axes


# -------------------- Original 1D Core Figures --------------------

def convergence_figure(rows, path):
    fig, axes = panels(
        "Halving the step reveals the order of accuracy",
        ["Spatial error · continuous reference", "Time error · fixed-grid reference"],
    )
    for ax, study, variable in zip(axes, ("space", "time"), ("h", "dt")):
        methods = BASE if study == "space" else ALL
        for name, marker, style in zip(methods, ("o", "x", "s"), ("-", "--", "-.")):
            g = [r for r in rows if r["study"] == study and r["method"] == name]
            p = g[-1]["pairwise_order"]
            ax.loglog(
                [r[variable] for r in g], [r["l2_error"] for r in g],
                linestyle=style, marker=marker, ms=8, mfc="white", color=COLORS[name],
                label=f"{name}: {2**p:.1f}× smaller per halving (p = {p:.2f})",
            )
        ax.set(
            xlabel="Grid spacing h" if study == "space" else "Time step Δt",
            ylabel="Discrete L2 error",
        )
        ax.grid(alpha=0.22)
        ax.legend(fontsize=9.5)
    finish(fig, path)


def stability_figure(rows, path):
    fig, axes = panels(
        "At z = 2, FTCS reaches its stability limit and CN changes sign",
        ["FTCS · after 12 steps (mode 63)", "CN · after the first step (mode 63)"],
    )
    for ax, method, step in zip(axes, BASE, (12, 1)):
        g = [r for r in rows if r["mode"] == 63 and r["method"] == method and r["step"] == step]
        x = [r["z_high"] for r in g]
        y = [r["signed_amplitude"] for r in g]
        ax.axvline(2, ls=":", color="#666666")
        ax.axhline(
            1 if method == "FTCS" else 0, ls="--", color="#666666",
            label="Initial amplitude" if method == "FTCS" else "Sign change",
        )
        ax.plot(x, y, "o-", lw=2, ms=7, color=COLORS[method])
        ax.set(xlabel="Highest-mode step size z = μ Δt", ylabel="Signed mode amplitude", xlim=(1.75, 2.25))
        ax.annotate(
            f"{y[-1]:+.3f}", (x[-1], y[-1]), xytext=(-4, 12),
            textcoords="offset points", ha="right", weight="bold",
        )
        ax.margins(y=0.2)
        ax.legend(fontsize=10)
    finish(fig, path)


def startup_figure(rows, path):
    fig, axes = panels(
        "When does the first heat step need damping?",
        ["Decision at each setting", "Outcomes across both high modes"],
        (12, 4.6),
    )
    zs = sorted({r["z_high"] for r in rows})
    weights = sorted({r["weight"] for r in rows}, reverse=True)
    colors = ["#d4e9f2", "#fcce74", "#974276"]
    labels = ["CN", "Damp", "Refine"]
    maps = []
    for k in (15, 31):
        matrix = []
        for a in weights:
            line = []
            for z in zs:
                passes = {
                    r["method"]: r["meets_threshold"]
                    for r in rows if r["weight"] == a and r["z_high"] == z and r["high_mode"] == k
                }
                line.append(0 if passes["CN"] else 1 if passes["Rannacher"] else 2)
            matrix.append(line)
        maps.append(matrix)
    ax, counts = axes
    ax.imshow(maps[0], cmap=ListedColormap(colors), vmin=-0.5, vmax=2.5, aspect="auto")
    for i, line in enumerate(maps[0]):
        for j, case in enumerate(line):
            ax.text(j, i, labels[case], ha="center", va="center", fontsize=10,
                    color="white" if case == 2 else "#182c3a")
    ax.set_xticks(range(len(zs)), [f"{z:g}" for z in zs])
    ax.set_yticks(range(len(weights)), [f"{w:g}" for w in weights])
    same = np.array_equal(*maps)
    ax.set(xlabel="High-mode step size z", ylabel="Initial high-mode weight")
    ax.set_title("Modes 15 and 31 give the same map" if same else "Decision map for mode 15", loc="left", pad=10)
    totals = np.bincount(np.ravel(maps), minlength=3)
    counts.barh(range(3), totals, color=colors)
    counts.set_yticks(range(3), ["Ordinary CN", "Use damping", "Refine step"])
    counts.invert_yaxis()
    counts.set(xlabel="Tested cases", xlim=(0, max(totals) * 1.24))
    for i, num in enumerate(totals):
        counts.text(num + 0.4, i, f"{num} / {sum(totals)}", va="center", weight="bold")
    fig.supxlabel(
        "First-step L2 tolerance 0.01  ·  Damp = two backward Euler half-steps  ·  Refine = neither full-step option passes",
        fontsize=10.5,
    )
    finish(fig, path)


def cost_figure(rows, matched, path):
    targets = sorted({r["target"] for r in matched}, reverse=True)
    fig, axes = panels(
        "How long does each 1D method take at the same accuracy?",
        [f"Maximum error ≤ {t:g}" for t in targets],
    )
    for ax, t in zip(axes, targets):
        for i, name in enumerate(ALL):
            win = next(r for r in matched if r["target"] == t and r["method"] == name)
            if not win["eligible"]:
                ax.text(0, i, "Target missed", va="center")
                continue
            trial = next(r for r in rows if r["method"] == name and r["steps"] == win["steps"])
            v = win["median_ms"]
            ax.barh(i, v, color=COLORS[name], height=0.52)
            ax.errorbar(v, i, xerr=[[v - trial["min_ms"]], [trial["max_ms"] - v]],
                        fmt="none", ecolor="#25303a", capsize=3)
            ax.annotate(f"{v:.2f} ms · {win['steps']} steps", (trial["max_ms"], i),
                        xytext=(5, 0), textcoords="offset points", va="center", fontsize=10)
        ax.set_yticks(range(3), ALL)
        ax.invert_yaxis()
        ax.set_xlim(0, ax.get_xlim()[1] * 1.48)
        ax.set_xlabel("Solver time (ms)")
    fig.supxlabel("Fastest tested configuration meeting each target · M = 128, T = 1/32 · five timed runs", fontsize=10.5)
    finish(fig, path)


def pulse_figure(points, metrics, path):
    fig, (left, right) = panels(
        "Startup damping smooths the edge of a square heat pulse",
        ["Temperature near the left jump · step 1", "Maximum error against the continuous PDE"],
    )
    rows = [r for r in points if r["step"] == 1 and 0.27 <= r["x"] <= 0.48]
    for key, label, color, style in (
        ("initial", "Initial", "0.65", ":"),
        ("exact", "Exact PDE", "#222222", "--"),
        ("cn", "CN", COLORS["CN"], "o-"),
        ("damped", "Rannacher", COLORS["Rannacher"], ".-"),
    ):
        left.plot([r["x"] for r in rows], [r[key] for r in rows], style, color=color, label=label, ms=4)
    left.set(xlabel="Position along rod", ylabel="Temperature")
    left.legend(fontsize=10)
    for method in ("CN", "Rannacher"):
        g = [r for r in metrics if r["method"] == method]
        right.semilogy([r["step"] for r in g], [r["linf_pde"] for r in g], "o-",
                       color=COLORS[method], label=method)
    right.set(xticks=[1, 2, 4, 8], xlabel="Full time steps", ylabel="Maximum nodal error")
    right.grid(alpha=0.22)
    right.legend()
    first = {r["method"]: r["linf_pde"] for r in metrics if r["step"] == 1}
    fig.supxlabel(
        f"Step 1 maximum error: CN {first['CN']:.3f}  ·  Rannacher {first['Rannacher']:.3f}  ·  "
        f"{first['CN']/first['Rannacher']:.1f}× reduction  |  M = 128, Δt = 1/1024",
        fontsize=11,
    )
    finish(fig, path)


def positivity_figure(rows, path):
    fig, axes = panels(
        "A stable update can still produce a negative temperature",
        ["Temperature at the original spike", "Fraction of initial squared L2 norm"],
    )
    g = [r for r in rows if r["method"] == "CN"]
    axes[0].plot([r["r"] for r in g], [r["reference_centre"] for r in g], "k--", label="Exact grid evolution")
    for ax, key in zip(axes, ("centre", "energy_ratio")):
        for name in ("CN", "Rannacher"):
            g = [r for r in rows if r["method"] == name]
            ax.plot([r["r"] for r in g], [r[key] for r in g], "o-", color=COLORS[name], label=name)
        ax.set_xscale("log", base=2)
        ax.set_xticks([0.25, 0.5, 1, 2, 4, 8, 16], ["¼", "½", "1", "2", "4", "8", "16"])
        ax.set(xlabel="Mesh ratio r = Δt / h²", ylabel="Centre temperature" if key == "centre" else "Energy ratio")
        ax.axhline(0 if key == "centre" else 1, color="0.55", ls=":")
        ax.grid(alpha=0.2)
        ax.legend(fontsize=10)
    v = next(r["centre"] for r in rows if r["method"] == "CN" and r["r"] == 16)
    axes[0].annotate(
        f"CN {v:+.3f}", (16, v), xytext=(-35, 4), textcoords="offset points",
        ha="right", color=COLORS["CN"], weight="bold",
        bbox=dict(facecolor="white", edgecolor="none", pad=1),
    )
    fig.supxlabel("Unit-height spike on a zero background · first full interval · M = 128 · exact heat flow preserves non-negativity", fontsize=10.5)
    finish(fig, path)


def transfer_figure(rows, cost, path):
    from .transfer import PROFILES
    fig, (a, b) = panels(
        "A tolerance-driven startup transfers to three held-out 1D profiles",
        ["Rule chosen across 81 cases (81/81 pass)", "Solve counts at matched first-step accuracy"],
    )
    categories = ("Ordinary CN", "Damped", "Split CN")
    colors = (COLORS["CN"], COLORS["Rannacher"], COLORS["Split CN"])
    for i, name in enumerate(PROFILES):
        group = [r for r in rows if r["profile"] == name]
        counts = [
            sum(r["selected"] == "CN" and r["first_parts"] == 1 for r in group),
            sum(r["selected"] == "Rannacher" for r in group),
            sum(r["first_parts"] > 1 for r in group),
        ]
        start = 0
        for count, color, label in zip(counts, colors, categories):
            a.barh(i, count, left=start, color=color, label=label if i == 0 else None)
            if count:
                a.text(start + count / 2, i, str(count), va="center", ha="center", color="white", weight="bold")
            start += count
    a.set_yticks(range(3), PROFILES)
    a.set(xlabel="Cases (27 per profile)", xlim=(0, 27))
    a.legend(loc="lower center", bbox_to_anchor=(0.5, -0.34), ncol=3, fontsize=9.5)
    for i, tol in enumerate(sorted({r["tolerance"] for r in cost})):
        for shift, rule, color in [(-0.19, "Uniform CN", "#77828e"), (0.19, "Controlled", COLORS["Split CN"])]:
            r = next(r for r in cost if r["tolerance"] == tol and r["policy"] == rule)
            b.barh(i + shift, r["total_solves"], height=0.32, color=color, label=rule if i == 0 else None)
            b.text(r["total_solves"] + 6, i + shift, str(r["total_solves"]), va="center", fontsize=10)
    b.set_yticks(range(3), [f"{t:g}" for t in sorted({r["tolerance"] for r in cost})])
    b.set(xlabel="Linear solves across 27 inputs", ylabel="L2 tolerance")
    b.set_xlim(0, b.get_xlim()[1] * 1.1)
    b.legend(loc="lower center", bbox_to_anchor=(0.5, -0.34), ncol=2, fontsize=10)
    finish(fig, path)


def transient(path):
    m, k, weight, steps = 64, 31, 0.25, 8
    dt = 12.0 / rate(m, k)
    components = [(1, 1), (k, weight)]
    states = {n: evolve(profile(m, components), dt, steps, n, range(steps + 1)) for n in ("CN", "Rannacher")}
    x = np.r_[0, grid(m), 1]
    fig, ax = plt.subplots(figsize=(6.6, 3.8), layout="constrained")
    lines = {
        n: ax.plot([], [], color=c, label=n)[0]
        for n, c in (("Exact grid evolution", "0.15"), ("CN", COLORS["CN"]), ("Rannacher", COLORS["Rannacher"]))
    }
    lines["Exact grid evolution"].set_linestyle("--")
    ax.set(xlim=(0, 1), ylim=(-0.28, 0.28), xlabel="Position x", ylabel="Temperature minus low mode")
    ax.legend(loc="lower right", fontsize=8.5)

    def frame(i):
        t = i * dt
        low = profile(m, [(1, 1)], t, discrete=True)
        exact = profile(m, components, t, discrete=True)
        for name, line in lines.items():
            u = exact if name == "Exact grid evolution" else states[name][i]
            line.set_data(x, np.r_[0, u - low, 0])
        ax.set_title(f"1D high-frequency transient  |  step {i}  |  t = {t:.5f}  |  M = 64, z = 12")
        return list(lines.values())

    animation = FuncAnimation(fig, frame, frames=steps + 1, interval=500, repeat=True)
    animation.save(path, writer=PillowWriter(fps=2), dpi=90)
    plt.close(fig)


# -------------------- Adopted Backup Figures --------------------

def trajectory_figure(cases, traces, timings, path):
    base = [r for r in cases if r["policy"] == "First only"]
    worst = max(base, key=lambda r: r["peak_error"] / r["tolerance"])
    fig, (left, right) = panels(
        "First-step accuracy does not guarantee later outputs stay within tolerance",
        [f"{worst['profile']}, M = {worst['M']} (largest relative overshoot)", "Full-trajectory pass rate across 48 cases"],
        (12, 4.8),
    )
    for pol, col in (("First only", COLORS["CN"]), ("All outputs", COLORS["Rannacher"])):
        part = [
            r for r in traces
            if all(r[k] == worst[k] for k in ("profile", "M", "steps", "tolerance")) and r["policy"] == pol
        ]
        left.semilogy([r["step"] for r in part], [r["error"] for r in part], "o-", lw=2, color=col, label=pol)
    left.axhline(worst["tolerance"], ls="--", color="#182c3a", lw=1.4, label=f"Tolerance ({worst['tolerance']:g})")
    left.annotate(
        f"Step 2 miss: {worst['peak_error']:.4f}",
        (worst["peak_step"], worst["peak_error"]),
        xytext=(12, 4), textcoords="offset points", color=COLORS["CN"], weight="bold", fontsize=9.5,
    )
    left.set(xlabel="Output step (T = 1/64)", ylabel="Discrete L2 time error", xticks=range(1, worst["steps"] + 1))
    left.grid(alpha=0.22)
    left.legend(fontsize=9.5)

    profiles = ("Tent", "Square pulse", "Grid spike", "Sine k=8")
    x = np.arange(len(profiles))
    for i, (pol, col) in enumerate((("First only", COLORS["CN"]), ("All outputs", COLORS["Rannacher"]))):
        counts = [sum(r["passed"] for r in cases if r["profile"] == p and r["policy"] == pol) for p in profiles]
        bars = right.bar(x + (i - 0.5) * 0.36, counts, 0.36, label=pol, color=col)
        right.bar_label(bars, padding=2, fontsize=9.5, weight="bold")
    right.set(xticks=x, xticklabels=["Tent", "Square", "Spike", "Sine k=8"], ylim=(0, 14.8),
              ylabel="Cases passing at every output (of 12)")
    right.legend(loc="upper center", bbox_to_anchor=(0.5, 1.01), ncol=2, fontsize=9.5)

    t_first = next(r for r in timings if r["policy"] == "First only")
    t_all = next(r for r in timings if r["policy"] == "All outputs")
    fig.supxlabel(
        f"48 configurations (T = 1/64): First only passes {t_first['passed_cases']}/48 ({t_first['total_solves']} solves, "
        f"{t_first['median_ms']:.1f} ms)  ·  All outputs passes {t_all['passed_cases']}/48 ({t_all['total_solves']} solves, "
        f"{t_all['median_ms']:.1f} ms)",
        fontsize=10.2,
    )
    finish(fig, path)


def space_time_figure(rows, path):
    fig, (left, right) = panels(
        "Temporal refinement hits a spatial error floor once time error drops below h²",
        ["Total PDE error vs time steps on four grids", "Error decomposition on M = 128"],
        (11.8, 4.7),
    )
    palette = {32: "#7c3aed", 64: "#d97706", 128: "#147466", 256: "#246490"}
    for m in (32, 64, 128, 256):
        part = [r for r in rows if r["M"] == m]
        left.loglog([r["steps"] for r in part], [r["total_error"] for r in part],
                    "o-", lw=2, ms=5, color=palette[m], label=f"M = {m}")
    left.set(xlabel="Time steps to T = 1/1024 (Rannacher + CN)", ylabel="Total continuous-PDE L2 error")
    left.grid(alpha=0.22)
    left.legend(fontsize=9.5)

    part = [r for r in rows if r["M"] == 128]
    for key, label, col, style in (
        ("total_error", "Total PDE error", "#182c3a", "o-"),
        ("space_error", "Spatial floor (semidiscrete vs PDE)", COLORS["CN"], "--"),
        ("time_error", "Pure temporal error (vs grid exact)", COLORS["Rannacher"], "s-"),
    ):
        right.loglog([r["steps"] for r in part], [r[key] for r in part], style, lw=2, ms=5, color=col, label=label)
    p32 = next(r for r in part if r["steps"] == 32)
    right.annotate(
        f"Floor ≈ {p32['space_error']:.2e}\n(refining time further\nadds no PDE accuracy)",
        (32, p32["space_error"]), xytext=(12, 24), textcoords="offset points",
        fontsize=9, color="#182c3a", arrowprops=dict(arrowstyle="->", color="#555555"),
    )
    right.set(xlabel="Time steps to T = 1/1024", ylabel="Discrete L2 error")
    right.grid(alpha=0.22)
    right.legend(fontsize=9.5, loc="lower left")
    fig.supxlabel("Square pulse (3/8 < x < 5/8) at T = 1/1024 · exact 256-term Fourier PDE reference and tridiagonal eigendecomposition", fontsize=10.2)
    finish(fig, path)


# -------------------- Extension B: Flux & Regime Atlas Figures --------------------

def flux_diagnostics_figure(profiles, errors, path):
    fig, axes = plt.subplots(3, 2, figsize=(12.2, 9.6), layout="constrained")
    fig.suptitle(
        "The Giles–Carter derivative trap: smooth temperature can hide violent heat-flux oscillations",
        fontsize=15.5, weight="bold", color="#182c3a",
    )
    order = ("cn", "rannacher", "rannacher4q", "rannacher2x2")
    labels = {"cn": "CN", "rannacher": "Rannacher (RT1/2)", "rannacher4q": "Rannacher4q (RT1/4)", "rannacher2x2": "Rannacher2x2 (RT2/2)"}
    c_map = {"cn": COLORS["CN"], "rannacher": COLORS["Rannacher"], "rannacher4q": COLORS["Rannacher4q"], "rannacher2x2": COLORS["Rannacher2x2"]}

    for col, prof in enumerate(("Tent", "Square pulse")):
        # Row 0: Temperature u at step 1
        ax = axes[0, col]
        p_u = [r for r in profiles if r["profile"] == prof and r["quantity"] == "u" and r["step"] == 1]
        if prof == "Square pulse":
            p_u = [r for r in p_u if 0.25 <= r["coord"] <= 0.75]
        xs = [r["coord"] for r in p_u]
        ax.plot(xs, [r["exact"] for r in p_u], "--", color="#111827", lw=2, label="Exact PDE")
        for key in ("cn", "rannacher", "rannacher4q"):
            ax.plot(xs, [r[key] for r in p_u], lw=1.8, color=c_map[key], label=labels[key])
        e_cn = next(r["u_linf_pde"] for r in errors if r["profile"] == prof and r["method"] == "CN" and r["step"] == 1)
        ax.set_title(f"{prof} · Step 1 temperature u (CN L∞ = {e_cn:.4f})", loc="left", fontsize=11.5)
        ax.set(xlabel="Position x", ylabel="Temperature u")
        ax.grid(alpha=0.2)
        if col == 0:
            ax.legend(fontsize=8.8)

        # Row 1: Staggered heat flux q = -u_x at step 1
        ax = axes[1, col]
        p_q = [r for r in profiles if r["profile"] == prof and r["quantity"] == "flux" and r["step"] == 1]
        if prof == "Tent":
            p_q = [r for r in p_q if 0.35 <= r["coord"] <= 0.65]
        else:
            p_q = [r for r in p_q if 0.28 <= r["coord"] <= 0.48]
        xs = [r["coord"] for r in p_q]
        ax.plot(xs, [r["exact"] for r in p_q], "--", color="#111827", lw=2, label="Exact PDE")
        for key in ("cn", "rannacher", "rannacher4q"):
            ax.plot(xs, [r[key] for r in p_q], lw=1.8, color=c_map[key], label=labels[key])
        q_cn = next(r["flux_linf_pde"] for r in errors if r["profile"] == prof and r["method"] == "CN" and r["step"] == 1)
        q_r4 = next(r["flux_linf_pde"] for r in errors if r["profile"] == prof and r["method"] == "Rannacher4q" and r["step"] == 1)
        ax.set_title(f"{prof} · Step 1 heat flux $-u_x$ (CN $L_\\infty$ = {q_cn:.2f} vs RT1/4 = {q_r4:.2f})", loc="left", fontsize=11.5)
        ax.set(xlabel="Cell-face position $x$", ylabel="Heat flux $-u_x$")
        ax.grid(alpha=0.2)

        # Row 2: Flux L2 PDE error across steps 1, 2, 4, 8
        ax = axes[2, col]
        for meth, key in (("CN", "cn"), ("Rannacher", "rannacher"), ("Rannacher4q", "rannacher4q"), ("Rannacher2x2", "rannacher2x2")):
            g = [r for r in errors if r["profile"] == prof and r["method"] == meth]
            ax.semilogy([r["step"] for r in g], [r["flux_l2_pde"] for r in g],
                        "o-", lw=2, ms=5, color=c_map[key], label=labels[key])
        ax.set_title(f"{prof} · Heat-flux L2 error vs exact PDE (steps 1–8)", loc="left", fontsize=11.5)
        ax.set(xticks=[1, 2, 4, 8], xlabel="Full time steps (Δt = 1/1024)", ylabel="Flux L2 error (H1 semi)")
        ax.grid(alpha=0.22)
        if col == 1:
            ax.legend(fontsize=8.8, loc="lower left")

    fig.supxlabel(
        "M = 128, Δt = 1/1024 · RT1/4 (four BE quarter-steps) cuts step-2 flux error below both RT1/2 and RT2/2 by reducing low-frequency bias",
        fontsize=10.2,
    )
    finish(fig, path)


def flux_regime_figure(atlas, transfer_rows, path):
    fig, axes = plt.subplots(1, 3, figsize=(13.8, 4.7), layout="constrained")
    fig.suptitle(
        "Controlling heat flux (H1) shifts the optimal startup boundary and closes L2 failures",
        fontsize=15.5, weight="bold", color="#182c3a",
    )
    cats = ["CN", "Rannacher", "Rannacher4q", "Split CN", "Unattained"]
    cat_colors = ["#d4e9f2", "#147466", "#2563eb", "#7c3aed", "#9ca3af"]
    cat_labels = ["CN (1)", "RT1/2 (2)", "RT1/4 (4)", "Split CN (≥2)", "Budget >4096"]
    cmap = ListedColormap(cat_colors)

    dts = sorted({r["dt"] for r in atlas})
    tols = sorted({r["rel_tol"] for r in atlas})
    for ax, norm, title in zip(axes[:2], ("l2", "h1"), ("Square pulse · L2 temperature target", "Square pulse · H1 heat-flux target")):
        grid_idx = np.zeros((len(tols), len(dts)), dtype=int)
        lookup = {(r["dt"], r["rel_tol"]): r["category"] for r in atlas if r["norm"] == norm}
        for i, tol in enumerate(tols):
            for j, dt in enumerate(dts):
                grid_idx[i, j] = cats.index(lookup[(dt, tol)])
        ax.pcolormesh(dts, tols, grid_idx, cmap=cmap, vmin=-0.5, vmax=4.5, shading="nearest")
        ax.set_xscale("log")
        ax.set_yscale("log")
        ax.set(xlabel="Time step Δt (M = 128)", ylabel="Relative error tolerance")
        ax.set_title(title, loc="left", fontsize=11.5)

    # Legend strip using dummy handles on axes[0]
    handles = [plt.Rectangle((0, 0), 1, 1, color=c) for c in cat_colors[:4]]
    axes[0].legend(handles, cat_labels[:4], loc="lower center", bbox_to_anchor=(1.22, -0.34), ncol=4, fontsize=9.5)

    # Right panel: 81-case L2 vs H1 audit
    ax = axes[2]
    profs = ("Tent", "Square pulse", "Grid spike")
    x = np.arange(len(profs))
    l2_pass = [sum(r["l2_plan_passes_h1"] for r in transfer_rows if r["profile"] == p) for p in profs]
    h1_pass = [sum(r["h1_plan_actual"] <= r["h1_tol"] + 1e-10 for r in transfer_rows if r["profile"] == p) for p in profs]
    b1 = ax.bar(x - 0.18, l2_pass, 0.34, color=COLORS["CN"], label="L2-controlled plan")
    b2 = ax.bar(x + 0.18, h1_pass, 0.34, color=COLORS["Rannacher"], label="H1-controlled plan")
    ax.bar_label(b1, padding=2, fontsize=9.5, weight="bold")
    ax.bar_label(b2, padding=2, fontsize=9.5, weight="bold")
    tot_fail = sum(not r["l2_plan_passes_h1"] for r in transfer_rows)
    ax.set(xticks=x, xticklabels=["Tent", "Square", "Spike"], ylim=(0, 32),
           ylabel="Cases meeting H1 flux target (of 27)")
    ax.set_title(f"81-case transfer: {tot_fail}/81 L2 plans fail H1", loc="left", fontsize=11.5)
    ax.legend(loc="lower center", bbox_to_anchor=(0.5, -0.34), ncol=1, fontsize=9.2)
    finish(fig, path)


# -------------------- Extension A: 2D ADI Figures & Animation --------------------

def corner_mode_2d_figure(rows, path):
    fig, axes = panels(
        r"2D ADI turns axial modes negative ($z_x \gg 2, z_y \ll 2$) yet pushes corners toward $+1$",
        ["Axial edge mode (kx = 31, ky = 1)", "Diagonal corner mode (kx = 31, ky = 31)"],
        (12.2, 4.9),
    )
    styles = [
        ("CN2D", COLORS["CN2D"], "o-", "CN2D (unsplit)"),
        ("ADI", COLORS["ADI"], "s-", "ADI (Peaceman–Rachford)"),
        ("ADI-Rannacher", COLORS["ADI-Rannacher"], "^-", "Rannacher-ADI (RT1/2)"),
        ("ADI-Rannacher4q", COLORS["ADI-Rannacher4q"], "d-", "Rannacher4q-ADI (RT1/4)"),
    ]
    for ax, mtype in zip(axes, ("Axial edge", "Diagonal corner")):
        exact_g = [r for r in rows if r["mode_type"] == mtype and r["method"] == "CN2D"]
        ax.plot([r["z_axis"] for r in exact_g], [r["exact_grid"] for r in exact_g],
                "--", color="#111827", lw=1.8, label="Exact grid exp(−z)")
        for meth, col, sty, lbl in styles:
            g = [r for r in rows if r["mode_type"] == mtype and r["method"] == meth]
            ax.plot([r["z_axis"] for r in g], [r["signed_amplitude"] for r in g],
                    sty, color=col, lw=2, ms=5.5, label=lbl)
        ax.axvline(2.0, ls=":", color="#666666")
        ax.axhline(0.0, ls="--", color="#94a3b8", lw=1)
        ax.set(xlabel=r"Axial step parameter $z_x = \mu_{31}\,\Delta t$  ($M = 32$)", ylabel="One-step signed amplification", ylim=(-1.12, 1.12))
        ax.grid(alpha=0.22)
    axes[1].annotate(
        r"$g_{\mathrm{ADI}} \to (-1)(-1) = +1$ as $z_x, z_y \to \infty$" + "\n(+0.716 at $z_x = 24$: slow corner decay)",
        (24, 0.72), xytext=(6.2, 0.14), fontsize=9.2, weight="bold", color="#b45309",
        arrowprops=dict(arrowstyle="->", color="#b45309", lw=1.5),
        bbox=dict(facecolor="white", edgecolor="#fed7aa", pad=3),
    )
    axes[0].legend(fontsize=9, loc="lower left")
    finish(fig, path)


def plate_2d_figure(metrics, snapshots, path):
    fig, axes = plt.subplots(2, 4, figsize=(14.4, 7.6), layout="constrained")
    fig.suptitle(
        "2D Hot Cross (M = 64, Δt = 1/256, step 1): physical field and 2D DST-I modal spectrum",
        fontsize=16, weight="bold", color="#182c3a",
    )
    cols = [
        ("exact", "Exact 2D PDE", None),
        ("cn2d", "CN2D (Unsplit)", "CN2D"),
        ("adi", "ADI (Peaceman–Rachford)", "ADI"),
        ("adi_rannacher4q", "Rannacher4q-ADI", "ADI-Rannacher4q"),
    ]
    norm_temp = TwoSlopeNorm(vmin=-0.25, vcenter=0.0, vmax=1.05)
    norm_spec = LogNorm(vmin=1e-9, vmax=1.0)
    im_t = im_s = None

    for j, (key, title, mname) in enumerate(cols):
        u = snapshots[f"{key}_step1"]
        spec = np.maximum(snapshots[f"spec_{key}_step1"], 1e-10)
        im_t = axes[0, j].imshow(u.T, origin="lower", extent=[0, 1, 0, 1], cmap=HEAT_CMAP, norm=norm_temp)
        if mname is None:
            sub = f"{title}\nmin = {u.min():+.4f} · max = {u.max():.3f}"
        else:
            row = next(r for r in metrics if r["method"] == mname and r["step"] == 1)
            sub = f"{title}\nL∞ = {row['linf_pde']:.4f} · min = {row['min_temp']:+.4f}"
        axes[0, j].set_title(sub, fontsize=10.5, loc="left")
        axes[0, j].set(xlabel="x", ylabel="y" if j == 0 else "")

        im_s = axes[1, j].imshow(spec.T, origin="lower", extent=[1, 63, 1, 63], cmap="inferno", norm=norm_spec)
        hf = (1.0 - snapshots[f"spec_{key}_step1"][:32, :32].sum()) * 100
        axes[1, j].set_title(f"2D spectrum $|C|^2$ · high-freq {hf:.2f}%", fontsize=10, loc="left")
        axes[1, j].set(xlabel=r"Mode $k_x$", ylabel=r"Mode $k_y$" if j == 0 else "")

    cb1 = fig.colorbar(im_t, ax=axes[0, :], shrink=0.88, pad=0.015)
    cb1.set_label("Temperature u (blue = negative!)")
    cb2 = fig.colorbar(im_s, ax=axes[1, :], shrink=0.88, pad=0.015)
    cb2.set_label("Normalized 2D spectral power")
    finish(fig, path)


def cost_2d_figure(transfer_rows, cost_rows, path):
    c_cn = next(r for r in cost_rows if r["intervals"] == 128 and r["policy"] == "CN2D Uniform (Sparse LU)")
    c_ctrl = next(r for r in cost_rows if r["intervals"] == 128 and r["policy"] == "ADI Controlled")
    speedup = c_cn["median_ms"] / c_ctrl["median_ms"]
    fig, (left, right) = panels(
        f"2D spectral startup control transfers 54/54 and delivers a {speedup:.1f}× speedup at M = 128",
        ["2D controller choices across 54 cases", "8-step runtime scaling (first-step L2 ≤ 0.01)"],
        (13.0, 5.0),
    )
    profs = ("2D Tent", "2D Hot Cross", "2D Grid Spike")
    cats = ("ADI", "ADI-Rannacher", "ADI-Rannacher4q", "Split ADI")
    cat_cols = (COLORS["ADI"], COLORS["ADI-Rannacher"], COLORS["ADI-Rannacher4q"], COLORS["Split ADI"])
    for i, p in enumerate(profs):
        grp = [r for r in transfer_rows if r["profile"] == p]
        counts = [
            sum(r["selected"] == "ADI" and r["first_parts"] == 1 for r in grp),
            sum(r["selected"] == "ADI-Rannacher" for r in grp),
            sum(r["selected"] == "ADI-Rannacher4q" for r in grp),
            sum(r["first_parts"] > 1 for r in grp),
        ]
        start = 0
        for count, col, lbl in zip(counts, cat_cols, cats):
            left.barh(i, count, left=start, color=col, label=lbl if i == 0 else None)
            if count:
                left.text(start + count / 2, i, str(count), va="center", ha="center", color="white", weight="bold")
            start += count
    left.set_yticks(range(3), profs)
    left.set(xlabel="Cases (18 per profile · 54/54 pass)", xlim=(0, 18))
    left.legend(loc="lower center", bbox_to_anchor=(0.5, -0.34), ncol=2, fontsize=9)

    policy_styles = [
        ("CN2D Uniform (Sparse LU)", COLORS["CN2D"], "o-"),
        ("Damped CN2D (Sparse LU)", "#9333ea", "^--"),
        ("ADI Uniform", COLORS["ADI"], "s-"),
        ("ADI Controlled", COLORS["ADI-Rannacher4q"], "d-"),
    ]
    for pol, col, sty in policy_styles:
        g = sorted((r for r in cost_rows if r["policy"] == pol), key=lambda r: r["intervals"])
        xs = [r["unknowns"] for r in g]
        ys = [r["median_ms"] for r in g]
        yerr = [[r["median_ms"] - r["min_ms"] for r in g], [r["max_ms"] - r["median_ms"] for r in g]]
        lbl = f"{pol} ({g[-1]['first_method']})" if pol == "Damped CN2D (Sparse LU)" else pol
        right.errorbar(xs, ys, yerr=yerr, fmt=sty, color=col, lw=2, ms=6, capsize=3, label=lbl)
    right.annotate(
        f"M = 128 ({c_ctrl['unknowns']:,} unknowns)\n{c_ctrl['median_ms']:.2f} ms vs {c_cn['median_ms']:.1f} ms\n({speedup:.1f}× speedup!)",
        (c_ctrl["unknowns"], c_ctrl["median_ms"]),
        xytext=(-155, -78), textcoords="offset points",
        fontsize=9.2, weight="bold", color=COLORS["ADI-Rannacher4q"],
        arrowprops=dict(arrowstyle="->", color=COLORS["ADI-Rannacher4q"], lw=1.4),
        bbox=dict(facecolor="white", edgecolor="#cbd5e1", pad=3),
    )
    right.set_xscale("log")
    right.set_yscale("log")
    right.set(xlabel="Interior unknowns N = (M − 1)²", ylabel="Median wall-clock time (ms)")
    right.grid(alpha=0.22)
    right.legend(fontsize=8.8, loc="upper left")
    finish(fig, path)


def plate_2d_animation(path):
    """Fixed-scale 2D Hot Cross evolution paired with live quantitative L_inf error."""
    m, dt, steps = 64, 1 / 256, 8
    u0 = initial_data_2d(m, "2D Hot Cross")
    methods = ("CN2D", "ADI", "ADI-Rannacher4q")
    states = {meth: solver_2d(meth)(u0, dt, steps, meth, range(steps + 1)) for meth in methods}
    exacts = {i: exact_cross_2d(m, i * dt) for i in range(steps + 1)}
    errs = {
        meth: [float(np.max(np.abs(states[meth][i] - exacts[i]))) for i in range(1, steps + 1)]
        for meth in methods
    }

    fig, axes = plt.subplots(1, 4, figsize=(14.2, 3.8), layout="constrained")
    norm_temp = TwoSlopeNorm(vmin=-0.25, vcenter=0.0, vmax=1.05)
    titles = {"CN2D": "CN2D (Unsplit)", "ADI": "2D ADI", "ADI-Rannacher4q": "Rannacher4q-ADI"}
    ims = {}
    for ax, meth in zip(axes[:3], methods):
        ims[meth] = ax.imshow(u0.T, origin="lower", extent=[0, 1, 0, 1], cmap=HEAT_CMAP, norm=norm_temp)
        ax.set(xlabel="x", ylabel="y" if meth == "CN2D" else "")
    ax_err = axes[3]
    lines = {
        meth: ax_err.semilogy([], [], "o-", lw=2, ms=5, color=COLORS[meth], label=titles[meth])[0]
        for meth in methods
    }
    ax_err.set(xlim=(0.7, steps + 0.3), ylim=(1e-4, 1.0), xticks=range(1, steps + 1),
               xlabel="Step", ylabel="Max PDE error (L∞)")
    ax_err.set_title("Quantitative error", loc="left", fontsize=11)
    ax_err.grid(alpha=0.25)
    ax_err.legend(fontsize=8, loc="lower left")

    def frame(i):
        t = i * dt
        for ax, meth in zip(axes[:3], methods):
            u = states[meth][i]
            ims[meth].set_data(u.T)
            ax.set_title(f"{titles[meth]}\nmin = {u.min():+.3f}", loc="left", fontsize=10.5)
        for meth in methods:
            if i == 0:
                lines[meth].set_data([], [])
            else:
                lines[meth].set_data(range(1, i + 1), errs[meth][:i])
        fig.suptitle(f"2D Hot Cross diffusion  |  step {i}/{steps}  |  t = {t:.5f}  |  M = 64, Δt = 1/256",
                     fontsize=13, weight="bold", color="#182c3a")
        return [*ims.values(), *lines.values()]

    animation = FuncAnimation(fig, frame, frames=steps + 1, interval=550, repeat=True)
    animation.save(path, writer=PillowWriter(fps=2), dpi=95)
    plt.close(fig)
