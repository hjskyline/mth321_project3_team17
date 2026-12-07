"""Figures from recorded measurements; GIF panels use the same fixed axes."""
from collections import namedtuple
import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.animation import FuncAnimation, PillowWriter, FFMpegWriter

from .heat import evolve, grid, rate
from .studies import ALL, BASE, STARTUP_TOL, profile

DEFAULT_LC = mpl.rcParams["lines.color"]
DEFAULT_BG = "#080808"
MethodStyle = namedtuple("MethodStyle", ("c", "ms", "ls"))
STYLES = {
    "FTCS": MethodStyle("C0", "o", ":"),
    "CN": MethodStyle("C1", "D", "--"),
    "Rannacher": MethodStyle("C2", "s", "-."),
    "RK3": MethodStyle("C3", "P", (0, (1, 1))),
    "Radau": MethodStyle("C4", "X", (0, (5, 1))),
    "BDF": MethodStyle("C5", "*", (0, (3, 1, 1, 1))),
    "Initial": MethodStyle((DEFAULT_LC, 0.5), " ", ":"),
    "Exact": MethodStyle((DEFAULT_LC, 0.875), " ", "--"),
}

def finish(fig, path):
    fig.savefig(path)
    plt.close(fig)


def panels(title, subtitles, figsize=(11.5, 5.0)):
    fig, axes = plt.subplots(1, len(subtitles), figsize=figsize, layout="constrained")
    fig.suptitle(title, color="C0")
    axes = np.atleast_1d(axes)
    for ax, label in zip(axes, subtitles):
        ax.set_title(label, loc="left", pad=12)
    return fig, axes


def convergence_figure(rows, path):
    fig, axes = panels("Halving the step reveals the order of accuracy",
                       ["Spatial error · continuous reference", "Time error · fixed-grid reference"])
    for ax, study, variable in zip(axes, ("space","time"), ("h","dt")):
        methods = BASE if study == "space" else ALL
        for name in methods:
            g = [r for r in rows if r["study"]==study and r["method"]==name]
            p = g[-1]["pairwise_order"]
            ax.loglog(
                [r[variable] for r in g],
                [r["l2_error"] for r in g],
                linestyle=STYLES[name].ls,
                marker=STYLES[name].ms,
                ms=8,
                color=STYLES[name].c,
                label=f"{name}: $O({"Δt" if variable == "dt" else variable}^{p:.1g})$",
            )
        ax.set(xlabel="Grid spacing h" if study=="space" else "Time step Δt", ylabel="Discrete L2 error")
        ax.legend(fontsize=10)
    finish(fig,path)


def stability_figure(rows, path):
    fig, axes = panels("At z = 2, FTCS reaches its stability limit and CN changes sign",
                       ["FTCS · per step", "CN · per step"])
    for ax, method in zip(axes, BASE):
        g = [r for r in rows if r["method"] == method]
        x = [r["z_high"] for r in g]
        y = [r["signed_amplitude"] for r in g]
        ax.axvline(2,ls=":",color="#666666")
        ax.axhline(
            -1 if method == "FTCS" else 0,
            ls="--",
            color="#666666",
            label="Stability limit" if method == "FTCS" else "Sign change",
        )
        ax.plot(x,y,"o-",lw=2,ms=7,color=STYLES[method].c)
        ax.set(xlabel="Highest-mode step size z = μ Δt", ylabel="Mode amplification")
        ax.annotate(f"{y[-1]:+.3f}",(x[-1],y[-1]),xytext=(-4,0),
                    textcoords="offset points",ha="right",va="top",weight="bold")
        ax.margins(y=0.2)
        ax.legend(fontsize=10)
    finish(fig,path)


def startup_figure(rows, path):
    from matplotlib.colors import ListedColormap

    fig,axes = panels("When does the first heat step need damping?",
                      ["Decision at each setting", "Outcomes across both high modes"], (12,4.6))
    zs = sorted({r["z_high"] for r in rows})
    weights = sorted({r["weight"] for r in rows},reverse=True)
    colors = [STYLES["CN"].c, STYLES["Rannacher"].c, "C3"]
    labels = ["CN", "Damp", "Refine"]
    maps = []
    for k in (15,31):
        matrix = []
        for a in weights:
            line = []
            for z in zs:
                passes = {r["method"]:r["meets_threshold"] for r in rows
                          if r["weight"]==a and r["z_high"]==z and r["high_mode"]==k}
                line.append(0 if passes["CN"] else 1 if passes["Rannacher"] else 2)
            matrix.append(line)
        maps.append(matrix)
    ax,counts=axes
    ax.imshow(maps[0],cmap=ListedColormap([(c, 0.5) for c in colors]),vmin=-0.5,vmax=2.5,aspect="auto")
    for i,line in enumerate(maps[0]):
        for j,case in enumerate(line):
            ax.text(j,i,labels[case],ha="center",va="center",fontsize=10)
    ax.set_xticks(range(len(zs)),[f"{z:g}" for z in zs])
    ax.set_yticks(range(len(weights)),[f"{w:g}" for w in weights])
    same = np.array_equal(*maps)
    ax.set(xlabel="High-mode step size z",ylabel="Initial high-mode weight")
    ax.set_title("Modes 15 and 31 give the same map" if same else "Decision map for mode 15",
                 loc="left",pad=12)
    totals=np.bincount(np.ravel(maps),minlength=3)
    counts.barh(
        range(3), totals, edgecolor=colors, facecolor=[(c, 0.125) for c in colors]
    )
    counts.set_yticks(range(3),["Ordinary CN","Use damping","Refine step"])
    counts.invert_yaxis()
    counts.set(xlabel="Tested cases",xlim=(0,max(totals)*1.24))
    for i,num in enumerate(totals):
        counts.text(num+0.4,i,f"{num} / {sum(totals)}",va="center",weight="bold")
    fig.supxlabel("First-step L2 tolerance 0.01   ·   Damp = two backward Euler half-steps   ·   Refine = neither full-step option passes",
                  fontsize=11)
    finish(fig,path)


def cost_figure(rows, matched, path):
    targets = sorted({r["target"] for r in matched},reverse=True)
    fig,axes=panels("How long does each method take at the same accuracy?",
                    [f"Maximum error ≤ {t:g}" for t in targets])
    for ax,t in zip(axes,targets):
        for i,name in enumerate(ALL):
            win = next(r for r in matched if r["target"]==t and r["method"]==name)
            if not win["eligible"]:
                ax.text(0,i,"Target missed",va="center")
                continue
            trial = next(r for r in rows if r["method"]==name and r["steps"]==win["steps"])
            v = win["median_ms"]
            ax.barh(i, v, edgecolor=STYLES[name].c, facecolor=(STYLES[name].c, 0.125), height=0.5)
            ax.errorbar(
                v,
                i,
                xerr=[[v - trial["min_ms"]], [trial["max_ms"] - v]],
                fmt="none",
                ecolor=STYLES[name].c,
                capsize=3,
            )
            ax.annotate(f"{v:.2f} ms · {win['steps']} steps",(trial["max_ms"],i),
                        xytext=(5,0),textcoords="offset points",va="center",fontsize=10)
        ax.set_yticks(range(len(ALL)),ALL)
        ax.invert_yaxis()
        ax.set_xlim(0,ax.get_xlim()[1]*1.48)
        ax.set_xlabel("Solver time (ms)")
    fig.supxlabel("Fastest tested configuration meeting each target · five timed runs · whiskers show the range",fontsize=11)
    finish(fig,path)


def pulse_figure(points, metrics, path):
    fig,(left,right)=panels("Startup damping smooths the edge of a square heat pulse",
                            ["Temperature near the left jump · step 1","Maximum error against the continuous PDE"])
    rows=[r for r in points if r["step"]==1 and 0.325<=r["x"]<=0.425]
    for key, label, color, style in (
        ("initial", "Initial", (DEFAULT_LC, 0.5), ":"),
        ("exact", "Exact", DEFAULT_LC, "--"),
        ("cn", "CN", STYLES["CN"].c, "o-"),
        ("damped", "Rannacher", STYLES["Rannacher"].c, ".-"),
        ("radau", "Radau", STYLES["Radau"].c, ".-"),
        ("bdf", "BDF", STYLES["BDF"].c, "*-"),
    ):
        left.plot(
            [r["x"] for r in rows],
            [r[key] for r in rows],
            linestyle=STYLES[label].ls,
            marker=STYLES[label].ms,
            color=STYLES[label].c,
            label=label,
            ms=4,
        )
    left.set(xlabel="Position along rod", ylabel="Temperature", ylim=(0.25, 0.75))
    left.legend(fontsize=10)
    for method in ("CN", "Rannacher", "Radau", "BDF"):
        g=[r for r in metrics if r["method"]==method]
        right.semilogy(
            [r["step"] for r in g],
            [r["linf_pde"] for r in g],
            linestyle="-",
            marker=STYLES[method].ms,
            color=STYLES[method].c,
            label=method,
        )
    right.set(xticks=[1,2,4,8],xlabel="Full time steps",ylabel="Maximum nodal error")
    right.legend()
    first={r["method"]:r["linf_pde"] for r in metrics if r["step"]==1}
    fig.supxlabel(f"Step 1 maximum error: CN {first['CN']:.3f}   ·   Rannacher {first['Rannacher']:.3f}   ·   "
                  f"{first['CN']/first['Rannacher']:.1f}× reduction   |   128 intervals, Δt = 1/1024",fontsize=12)
    finish(fig,path)


def positivity_figure(rows,path):
    fig,axes=panels("A stable update can produce a negative temperature",
                    ["Temperature at the original spike","Fraction of initial squared L2 norm"])
    g=[r for r in rows if r["method"]=="CN"]
    axes[0].plot(
        [r["r"] for r in g],
        [r["reference_centre"] for r in g],
        "--",
        color=DEFAULT_LC,
        label="Exact",
    )
    for ax,key in zip(axes,("centre","energy_ratio")):
        for name in ("CN","Rannacher"):
            g=[r for r in rows if r["method"]==name]
            ax.plot(
                [r["r"] for r in g],
                [r[key] for r in g],
                linestyle="-",
                marker=STYLES[name].ms,
                color=STYLES[name].c,
                label=name,
            )
        ax.set_xscale("log",base=2)
        ax.set_xticks([0.25,0.5,1,2,4,8,16],["¼","½","1","2","4","8","16"])
        ax.set(xlabel="Mesh ratio r = Δt / h²",ylabel="Centre temperature" if key=="centre" else "Energy ratio")
        ax.axhline(0 if key=="centre" else 1,color="0.55",ls=":")
        ax.legend(fontsize=10)
    v=next(r["centre"] for r in rows if r["method"]=="CN" and r["r"]==16)
    axes[0].annotate(
        f"CN {v:+.3f}",
        (16, v),
        xytext=(-6, 0),
        textcoords="offset points",
        ha="right",
        va="center",
        color=STYLES["CN"].c,
        weight="bold",
        bbox=dict(facecolor=DEFAULT_BG, edgecolor="none", pad=1),
    )
    fig.supxlabel("Unit-height spike on a zero background · first full interval · exact heat flow preserves non-negativity",fontsize=11)
    finish(fig,path)


def transfer_figure(rows, cost, path):
    from .transfer import PROFILES
    fig,(a,b)=panels("A tolerance-driven startup transfers to three new heat profiles",
                     ["Rule chosen across 81 cases", "Solve counts at matched first-step accuracy"])
    categories=("Ordinary CN","Damped","Split CN")
    colors = (STYLES["CN"].c, STYLES["Rannacher"].c, "C6")
    for i,name in enumerate(PROFILES):
        group=[r for r in rows if r["profile"]==name]
        counts=[sum(r["selected"]=="CN" and r["first_parts"]==1 for r in group),
                sum(r["selected"]=="Rannacher" for r in group),
                sum(r["first_parts"]>1 for r in group)]
        start=0
        for count,color,label in zip(counts,colors,categories):
            a.barh(
                i,
                count,
                left=start,
                edgecolor=color,
                facecolor=(color, 0.125),
                label=label if i == 0 else None,
            )
            if count:
                a.text(
                    start + count / 2,
                    i,
                    str(count),
                    va="center",
                    ha="center",
                    weight="bold",
                )
            start+=count
    a.set_yticks(range(3),PROFILES)
    a.set(xlabel="Cases (27 per profile)",xlim=(0,27))
    a.legend(loc="lower center",bbox_to_anchor=(0.5,-0.35),ncol=3,fontsize=9)
    for i,tol in enumerate(sorted({r["tolerance"] for r in cost})):
        for shift, rule, color in [
            (-0.19, "Uniform CN", "C3"),
            (0.19, "Controlled", "C4"),
        ]:
            r=next(r for r in cost if r["tolerance"]==tol and r["policy"]==rule)
            b.barh(
                i + shift,
                r["total_solves"],
                height=0.32,
                edgecolor=color,
                facecolor=(color, 0.125),
                label=rule if i == 0 else None,
            )
            b.text(
                r["total_solves"] + 8,
                i + shift,
                str(r["total_solves"]),
                va="center",
                fontsize=10,
            )
    b.set_yticks(range(3),[f"{t:g}" for t in sorted({r["tolerance"] for r in cost})])
    b.set(xlabel="Linear solves across 27 inputs",ylabel="L2 tolerance")
    b.set_xlim(0,b.get_xlim()[1]*1.08)
    b.legend(loc="lower center",bbox_to_anchor=(0.5,-0.35),ncol=2,fontsize=10)
    finish(fig,path)


def transient(path):
    m, k, weight, steps = 16, 7, 0.25, 16
    dt = 8.0 / rate(m, k)
    components = [(1, 1), (k, weight)]
    states = {n: evolve(profile(m, components), dt, steps, n, range(steps+1))
              for n in ("CN", "Rannacher")}
    # Remove the exact semidiscrete low mode so the high-frequency transient is visible.
    x = np.r_[0, grid(m), 1]
    fig, ax = plt.subplots(figsize=(6.6, 3.8), layout="constrained", facecolor=DEFAULT_BG)
    lines = {n: ax.plot([], [], color=c, label=n)[0] for n,c in
             (("Exact", (DEFAULT_LC, 0.85)), ("CN", STYLES["CN"].c), ("Rannacher", STYLES["Rannacher"].c))}
    lines["Exact"].set_linestyle("--")
    ax.set(xlim=(0,1), ylim=(-0.28,0.28), xlabel="Position x", ylabel="Temperature minus low mode")
    ax.set_yscale("asinh", linear_width=1e-4)
    ax.legend(loc="lower right", fontsize=8)

    def frame(i):
        t = i*dt
        low = profile(m, [(1,1)], t, discrete=True)
        exact = profile(m, components, t, discrete=True)
        for name,line in lines.items():
            u = exact if name == "Exact" else states[name][i]
            line.set_data(x, np.r_[0, u-low, 0])
        ax.set_title(f"High-frequency transient  |  step {i}  |  t = {t:.5f}")
        return list(lines.values())

    animation = FuncAnimation(fig, frame, frames=steps+1, interval=250, repeat=True, blit=True)
    animation.save(path, writer=PillowWriter(fps=4))
    plt.close(fig)
