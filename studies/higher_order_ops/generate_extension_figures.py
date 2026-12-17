"""Generate verified extension figures for higher-order ODE solvers & 2D 9-point Laplacian.

Covers:
1. 6-method 1-step modal amplification vs z = mu*dt & separated temporal
   convergence (FTCS, RK3, CN, Rannacher, Radau IIA, BDF2) under fixed-step MoL.
2. Square-pulse rough-startup comparison (CN vs Rannacher vs Radau vs BDF)
   & matched-accuracy runtime benchmark at M=128 and M=512 (FTCS/RK3 vs implicit).
3. 2D 5-point vs 9-point Oono-Puri (w=1/2) vs biharmonic-optimal (w=2/3)
   isotropic Laplacian — directional anisotropy error vs angle theta, 2D Gaussian
   ring O(h^4) isotropy, and 1D Dirichlet vs Neumann vs Robin ghost-point BCs.
"""
from pathlib import Path
from time import perf_counter
import json
import numpy as np
from scipy import sparse
from scipy.sparse.linalg import splu
import scipy.integrate as itg
from scipy.integrate._ivp import rk, radau, bdf

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parent
OUT = ROOT / "results"
OUT.mkdir(parents=True, exist_ok=True)

plt.rcdefaults()
plt.rcParams.update({
    "font.size": 11,
    "axes.titlesize": 12.5,
    "axes.labelsize": 11,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.edgecolor": "#334155",
    "axes.labelcolor": "#0F172A",
    "text.color": "#0F172A",
    "xtick.color": "#334155",
    "ytick.color": "#334155",
    "grid.color": "#94A3B8",
    "legend.frameon": False,
    "figure.facecolor": "white",
    "axes.facecolor": "white",
})

COLORS = {
    "FTCS": "#246490",
    "RK3": "#7C3AED",
    "CN": "#B84621",
    "Rannacher": "#127466",
    "Radau": "#2563EB",
    "BDF": "#D97706",
}


# -----------------------------------------------------------------------------
# Fixed-step solvers (mirroring experiments/ode_solvers.py with tight
# Newton tolerances for clean order verification)
# -----------------------------------------------------------------------------
def lapl_1d_dirichlet(m: int) -> sparse.csc_array:
    n = m - 1
    h = 1.0 / m
    main = np.full(n, -2.0 / (h * h))
    off = np.full(n - 1, 1.0 / (h * h))
    return sparse.diags_array([off, main, off], offsets=[-1, 0, 1], format="csc")


def mode_vec(m: int, k: int) -> np.ndarray:
    x = np.arange(1, m) / m
    return np.sin(k * np.pi * x)


def rate_1d(m: int, k: int) -> float:
    return 4.0 * (m * m) * np.sin(k * np.pi / (2.0 * m)) ** 2


def l2_norm(v: np.ndarray, m: int) -> float:
    return float(np.sqrt(np.sum(v * v) / m))


def step_ftcs(L: sparse.csc_array, u0: np.ndarray, dt: float, steps: int) -> np.ndarray:
    u = u0.copy()
    for _ in range(steps):
        u = u + dt * (L @ u)
    return u


def step_rk3_bs(L: sparse.csc_array, u0: np.ndarray, dt: float, steps: int) -> np.ndarray:
    """Bogacki-Shampine RK23 (same Butcher tableau as scipy RK23 / FixedStepRK3)."""
    u = u0.copy()
    for _ in range(steps):
        k1 = L @ u
        k2 = L @ (u + 0.5 * dt * k1)
        k3 = L @ (u + 0.75 * dt * k2)
        u = u + dt * ((2.0 / 9.0) * k1 + (1.0 / 3.0) * k2 + (4.0 / 9.0) * k3)
    return u


def step_cn(L: sparse.csc_array, u0: np.ndarray, dt: float, steps: int, rannacher: bool = False) -> np.ndarray:
    n = u0.size
    I = sparse.eye_array(n, format="csc")
    lu = splu(I - 0.5 * dt * L)
    u = u0.copy()
    start = 0
    if rannacher and steps >= 1:
        u = lu.solve(lu.solve(u))
        start = 1
    for _ in range(start, steps):
        u = lu.solve(u + 0.5 * dt * (L @ u))
    return u


def step_radau_fixed(L: sparse.csc_array, u0: np.ndarray, dt: float, steps: int) -> np.ndarray:
    """Exact linear 3-stage 5th-order Radau IIA step (identical to Radau on linear y'=Ly)."""
    # Radau IIA Butcher matrix A (3x3) for linear problem: (I - dt*(A kron L)) Y = 1 kron u
    # Using scipy's exact real/complex diagonalization of A^{-1} (same math as FixedStepRadau!)
    n = u0.size
    I = sparse.eye_array(n, format="csc")
    lu_real = splu((radau.MU_REAL / dt) * I - L)
    lu_cplx = splu((radau.MU_COMPLEX / dt) * I - L)
    # Build exact linear stage solve via scipy Radau's transform matrices T, TI
    T = radau.T
    TI = radau.TI
    u = u0.copy()
    for _ in range(steps):
        # Solve (A^{-1}/dt kron I - I_3 kron L) Z = (1 kron L u), u_new = u + Z_3
        f0 = L @ u
        rhs_orig = np.vstack([f0, f0, f0])  # shape (3, n)
        w_rhs = TI @ rhs_orig  # shape (3, n)
        w0 = lu_real.solve(w_rhs[0])
        wc = lu_cplx.solve(w_rhs[1] + 1j * w_rhs[2])
        w_sol = np.vstack([w0, wc.real, wc.imag])
        Z = T @ w_sol
        u = u + Z[2]
    return u


def step_bdf_scipy(L: sparse.csc_array, u0: np.ndarray, dt: float, steps: int,
                   rtol: float = 1e-11, atol: float = 1e-13) -> np.ndarray:
    """SciPy BDF with max_step=dt (fixed-step cap) and sparse Jacobian."""
    t_end = dt * steps
    sol = itg.solve_ivp(
        lambda t, y: L @ y,
        (0.0, t_end),
        u0,
        method="BDF",
        jac=lambda t, y: L,
        max_step=dt,
        first_step=dt,
        rtol=rtol,
        atol=atol,
    )
    return sol.y[:, -1]


def step_bdf2_fixed(L: sparse.csc_array, u0: np.ndarray, dt: float, steps: int) -> np.ndarray:
    """Fixed-step BDF2 (BE step 1, then 3*u^{n+1} - 4*u^n + u^{n-1} = 2*dt*L*u^{n+1})."""
    n = u0.size
    I = sparse.eye_array(n, format="csc")
    lu_be = splu(I - dt * L)
    u_prev = u0.copy()
    u_curr = lu_be.solve(u_prev)
    if steps == 1:
        return u_curr
    lu_bdf2 = splu(I - (2.0 / 3.0) * dt * L)
    for _ in range(1, steps):
        u_next = lu_bdf2.solve((4.0 / 3.0) * u_curr - (1.0 / 3.0) * u_prev)
        u_prev, u_curr = u_curr, u_next
    return u_curr


# =============================================================================
# FIGURE 1 (Slide 9): 6-Method Modal Amplification & Temporal Convergence
# =============================================================================
def build_slide9_figure():
    # Left panel: 1-step signed modal amplification g(z) vs z = mu*dt
    z_grid = np.concatenate([np.linspace(0.05, 3.0, 60), np.linspace(3.2, 12.0, 30)])
    g_exact = np.exp(-z_grid)
    g_ftcs = 1.0 - z_grid
    g_rk3 = 1.0 - z_grid + 0.5 * z_grid**2 - (1.0 / 6.0) * z_grid**3
    g_cn = (1.0 - 0.5 * z_grid) / (1.0 + 0.5 * z_grid)
    g_ran = 1.0 / (1.0 + 0.5 * z_grid) ** 2
    # Exact 3-stage 5th-order Radau IIA stability function: (1 - 2z/5 + z^2/20) / (1 + 3z/5 + 3z^2/20 + z^3/60)
    g_radau = (1.0 - 0.4 * z_grid + 0.05 * z_grid**2) / (
        1.0 + 0.6 * z_grid + 0.15 * z_grid**2 + (1.0 / 60.0) * z_grid**3
    )
    # 1-step BDF1 (BE) & BDF2 asymptotic damping reference: show BDF1 (1/(1+z)) for step 1
    g_bdf = 1.0 / (1.0 + z_grid)

    # Verify numerical RK3 & Radau match exact stability polynomials to machine precision
    m_v = 32
    L_v = lapl_1d_dirichlet(m_v)
    u_v = mode_vec(m_v, m_v - 1)
    dt_v = 2.0 / rate_1d(m_v, m_v - 1)
    amp_rk3 = float(np.dot(step_rk3_bs(L_v, u_v, dt_v, 1), u_v) / np.dot(u_v, u_v))
    amp_rad = float(np.dot(step_radau_fixed(L_v, u_v, dt_v, 1), u_v) / np.dot(u_v, u_v))
    assert abs(amp_rk3 - (1.0 - 2.0 + 2.0 - 8.0 / 6.0)) < 1e-13
    assert abs(amp_rad - ((1.0 - 0.8 + 0.2) / (1.0 + 1.2 + 0.6 + 8.0 / 60.0))) < 1e-13

    # Right panel: Separated temporal convergence (M=32, mode 3, T=0.05, vs exact grid exp(-mu_3 T))
    m_c, k_c, T_c = 32, 3, 0.05
    L_c = lapl_1d_dirichlet(m_c)
    u0_c = mode_vec(m_c, k_c)
    ref_c = np.exp(-rate_1d(m_c, k_c) * T_c) * u0_c

    step_counts = {
        "FTCS": [128, 256, 512, 1024],
        "CN": [32, 64, 128, 256],
        "Rannacher": [32, 64, 128, 256],
        "BDF": [32, 64, 128, 256],
        "RK3": [128, 256, 512, 1024],
        "Radau": [8, 16, 32, 64],
    }
    conv_data = {}
    orders = {}
    for name, s_list in step_counts.items():
        dts, errs = [], []
        for s in s_list:
            dt = T_c / s
            if name == "FTCS":
                u = step_ftcs(L_c, u0_c, dt, s)
            elif name == "RK3":
                u = step_rk3_bs(L_c, u0_c, dt, s)
            elif name == "CN":
                u = step_cn(L_c, u0_c, dt, s, rannacher=False)
            elif name == "Rannacher":
                u = step_cn(L_c, u0_c, dt, s, rannacher=True)
            elif name == "Radau":
                u = step_radau_fixed(L_c, u0_c, dt, s)
            elif name == "BDF":
                u = step_bdf2_fixed(L_c, u0_c, dt, s)
            dts.append(dt)
            errs.append(l2_norm(u - ref_c, m_c))
        conv_data[name] = (np.array(dts), np.array(errs))
        orders[name] = float(np.log2(errs[-2] / errs[-1]))

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.2, 4.35), layout="constrained")

    # Left plot: Modal amplification
    ax1.axhline(0, color="#94A3B8", ls="--", lw=1.0)
    ax1.axhline(-1, color="#DC2626", ls=":", lw=1.1, alpha=0.8)
    ax1.axvline(2.0, color="#64748B", ls=":", lw=1.0)
    ax1.axvline(2.5127, color=COLORS["RK3"], ls=":", lw=1.0, alpha=0.75)

    mask_ftcs = z_grid <= 2.35
    mask_rk3 = z_grid <= 2.75
    ax1.plot(z_grid, g_exact, "k--", lw=1.5, label="Exact $\\exp(-z)$")
    ax1.plot(z_grid[mask_ftcs], g_ftcs[mask_ftcs], color=COLORS["FTCS"], lw=2.2, label="FTCS ($z \\leq 2.00$)")
    ax1.plot(z_grid[mask_rk3], g_rk3[mask_rk3], color=COLORS["RK3"], lw=2.2, label="RK3 ($z \\leq 2.51$)")
    ax1.plot(z_grid, g_cn, color=COLORS["CN"], lw=2.2, label="CN ($g \\to -1$)")
    ax1.plot(z_grid, g_ran, color=COLORS["Rannacher"], lw=2.2, label="Rannacher ($O(z^{-2})$)")
    ax1.plot(z_grid, g_radau, color=COLORS["Radau"], lw=2.4, label="Radau IIA (L-stable, $g \\sim 3/z$)")
    ax1.plot(z_grid, g_bdf, color=COLORS["BDF"], lw=2.0, ls="-.", label="BDF1 ($O(z^{-1})$)")

    ax1.set_xlim(0, 12)
    ax1.set_ylim(-1.35, 1.12)
    ax1.annotate("Explicit limit\n$z=2.0$ / $2.51$", xy=(2.51, -1.0), xytext=(4.1, -1.24),
                 fontsize=9.2, color="#475569",
                 arrowprops=dict(arrowstyle="->", color="#64748B", lw=1.0))
    ax1.set_title("One-step signed modal amplification $g(z)$", loc="left", weight="bold", color="#152938")
    ax1.set_xlabel("Modal step parameter $z = \\mu_k \\Delta t$")
    ax1.set_ylabel("Signed amplification $g(z)$")
    ax1.grid(alpha=0.22)
    ax1.legend(loc="upper right", fontsize=8.8, ncol=1)

    # Right plot: Temporal convergence
    markers = {"FTCS": "o", "CN": "x", "Rannacher": "s", "BDF": "^", "RK3": "D", "Radau": "*"}
    styles = {"FTCS": "-", "CN": "--", "Rannacher": "-.", "BDF": ":", "RK3": "-", "Radau": "-"}
    for name in ("FTCS", "BDF", "CN", "Rannacher", "RK3", "Radau"):
        dts, errs = conv_data[name]
        p = orders[name]
        lbl = f"{name} ($p={p:.2f}$)" if name != "BDF" else f"BDF2 ($p={p:.2f}$)"
        ax2.loglog(dts, errs, color=COLORS[name], marker=markers[name], ls=styles[name],
                   lw=2.0, ms=7 if name != "Radau" else 9, mfc="white", label=lbl)

    ax2.set_title("Temporal order · fixed-grid reference ($M=32$)", loc="left", weight="bold", color="#152938")
    ax2.set_xlabel("Time step $\\Delta t$")
    ax2.set_ylabel("Discrete $L^2$ temporal error")
    ax2.set_ylim(2e-13, 2.5e-3)
    ax2.grid(alpha=0.22, which="both")
    ax2.legend(loc="lower right", fontsize=8.8, ncol=2)

    out_path = OUT / "ode_stab_conv.png"
    fig.savefig(out_path, dpi=180, bbox_inches="tight")
    plt.close(fig)
    return orders


# =============================================================================
# FIGURE 2 (Slide 10): Rough Square Pulse (4 Implicit) + Matched-Accuracy Cost
# =============================================================================
def build_slide10_figure():
    # Left panel: Square pulse at step 1 (M=128, dt=1/1024) comparing CN, Rannacher, Radau, BDF2
    m = 128
    L = lapl_1d_dirichlet(m)
    x = np.arange(1, m) / m
    u0 = ((x > 0.375) & (x < 0.625)).astype(float)
    dt = 1.0 / 1024.0
    # Exact grid evolution via eigendecomposition (DST-I)
    from scipy.fft import dst, idst
    c0 = dst(u0, type=1) / (2.0 * m)
    ks = np.arange(1, m)
    rates = 4.0 * (m * m) * np.sin(ks * np.pi / (2.0 * m)) ** 2
    u_exact = idst(c0 * np.exp(-rates * dt), type=1) * (2.0 * m) * 0.5 / m * 2 * m
    # Wait: compute exact cleanly using orthonormal DST-I!
    c0_o = dst(u0, type=1, norm="ortho")
    u_exact = idst(c0_o * np.exp(-rates * dt), type=1, norm="ortho")

    u_cn = step_cn(L, u0, dt, 1, rannacher=False)
    u_ran = step_cn(L, u0, dt, 1, rannacher=True)
    u_rad = step_radau_fixed(L, u0, dt, 1)
    u_bdf = step_bdf2_fixed(L, u0, dt, 1)  # Step 1 of BDF is BE

    linf = {
        "CN": float(np.max(np.abs(u_cn - u_exact))),
        "Rannacher": float(np.max(np.abs(u_ran - u_exact))),
        "Radau": float(np.max(np.abs(u_rad - u_exact))),
        "BDF": float(np.max(np.abs(u_bdf - u_exact))),
    }

    # Right panel: Matched-accuracy benchmark matching studies.cost()
    # (M=128 and M=512, T=1/32, mode 1 + 0.1*mode 15, target max error <= 0.002)
    T_end = 1.0 / 32.0
    target = 2.0e-3
    cost_summary = {}
    for m_b in (128, 512):
        L_b = lapl_1d_dirichlet(m_b)
        u0_b = mode_vec(m_b, 1) + 0.1 * mode_vec(m_b, 15)
        ref_b = (np.exp(-rate_1d(m_b, 1) * T_end) * mode_vec(m_b, 1)
                 + 0.1 * np.exp(-rate_1d(m_b, 15) * T_end) * mode_vec(m_b, 15))
        max_rate = rate_1d(m_b, m_b - 1)
        cost_summary[m_b] = {}

        for name in ("FTCS", "RK3", "CN", "Rannacher", "BDF", "Radau"):
            # Find smallest power-of-2 steps meeting stability & target L_inf <= target
            step_grid = [4, 8, 16, 32, 64, 128, 256, 512, 1024, 2048, 4096, 8192, 16384, 32768]
            chosen_steps = None
            for s in step_grid:
                dt_s = T_end / s
                z_max = dt_s * max_rate
                if name == "FTCS" and z_max >= 2.0:
                    continue
                if name == "RK3" and z_max >= 2.512:
                    continue
                if name == "FTCS":
                    u_out = step_ftcs(L_b, u0_b, dt_s, s)
                elif name == "RK3":
                    u_out = step_rk3_bs(L_b, u0_b, dt_s, s)
                elif name == "CN":
                    u_out = step_cn(L_b, u0_b, dt_s, s, rannacher=False)
                elif name == "Rannacher":
                    u_out = step_cn(L_b, u0_b, dt_s, s, rannacher=True)
                elif name == "BDF":
                    u_out = step_bdf2_fixed(L_b, u0_b, dt_s, s)
                elif name == "Radau":
                    u_out = step_radau_fixed(L_b, u0_b, dt_s, s)
                if np.max(np.abs(u_out - ref_b)) <= target:
                    chosen_steps = s
                    break

            # Measure median of 5 timed runs (with 1 warm-up)
            dt_s = T_end / chosen_steps
            def _run():
                if name == "FTCS":
                    return step_ftcs(L_b, u0_b, dt_s, chosen_steps)
                if name == "RK3":
                    return step_rk3_bs(L_b, u0_b, dt_s, chosen_steps)
                if name == "CN":
                    return step_cn(L_b, u0_b, dt_s, chosen_steps, rannacher=False)
                if name == "Rannacher":
                    return step_cn(L_b, u0_b, dt_s, chosen_steps, rannacher=True)
                if name == "BDF":
                    return step_bdf2_fixed(L_b, u0_b, dt_s, chosen_steps)
                return step_radau_fixed(L_b, u0_b, dt_s, chosen_steps)

            _run()
            times_ms = []
            for _ in range(5):
                t0 = perf_counter()
                _run()
                times_ms.append((perf_counter() - t0) * 1000.0)
            cost_summary[m_b][name] = {
                "steps": chosen_steps,
                "median_ms": float(np.median(times_ms)),
            }

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.2, 4.35), layout="constrained")

    # Left panel: Zoom on square-pulse edge
    mask = (x >= 0.28) & (x <= 0.47)
    ax1.plot(x[mask], u0[mask], color="#94A3B8", ls=":", lw=1.4, label="Initial")
    ax1.plot(x[mask], u_exact[mask], "k--", lw=1.8, label="Exact grid")
    ax1.plot(x[mask], u_cn[mask], "o-", color=COLORS["CN"], lw=1.8, ms=4.2,
             label=f"CN ($L^\\infty={linf['CN']:.3f}$)")
    ax1.plot(x[mask], u_ran[mask], "s-", color=COLORS["Rannacher"], lw=1.8, ms=4.0,
             label=f"Rannacher ($L^\\infty={linf['Rannacher']:.3f}$)")
    ax1.plot(x[mask], u_rad[mask], "*-", color=COLORS["Radau"], lw=2.0, ms=6.2,
             label=f"Radau IIA ($L^\\infty={linf['Radau']:.3f}$)")
    ax1.plot(x[mask], u_bdf[mask], "^-.", color=COLORS["BDF"], lw=1.6, ms=4.0,
             label=f"BDF step 1 ($L^\\infty={linf['BDF']:.3f}$)")
    ax1.set_title("Square pulse jump · step 1 ($M=128,\\; \\Delta t=1/1024$)",
                  loc="left", weight="bold", color="#152938")
    ax1.set_xlabel("Position along rod $x$")
    ax1.set_ylabel("Temperature $u$")
    ax1.grid(alpha=0.22)
    ax1.legend(loc="upper left", fontsize=8.8)

    # Right panel: Grouped log bar chart of matched-accuracy runtime at M=128 vs M=512
    methods = ["FTCS", "RK3", "CN", "Rannacher", "BDF", "Radau"]
    idx = np.arange(len(methods))
    w = 0.36
    t128 = [cost_summary[128][k]["median_ms"] for k in methods]
    t512 = [cost_summary[512][k]["median_ms"] for k in methods]
    s128 = [cost_summary[128][k]["steps"] for k in methods]
    s512 = [cost_summary[512][k]["steps"] for k in methods]

    b1 = ax2.bar(idx - w / 2, t128, width=w, color="#64748B", alpha=0.85, label="$M=128$")
    b2 = ax2.bar(idx + w / 2, t512, width=w, color="#152938", label="$M=512$")
    ax2.set_yscale("log")
    ax2.set_xticks(idx, methods)
    ax2.set_ylabel("Median runtime (ms, log scale)")
    ax2.set_title("Matched accuracy ($L^\\infty \\leq 2\\times 10^{-3}$) · $M=128$ vs $512$",
                  loc="left", weight="bold", color="#152938")
    ax2.grid(alpha=0.22, axis="y", which="both")
    ax2.legend(loc="upper right", fontsize=9.5)

    for rect, s in zip(b1, s128):
        lbl = f"{s//1000}k" if s >= 1000 else f"{s}"
        ax2.text(rect.get_x() + rect.get_width() / 2, rect.get_height() * 1.15, lbl,
                 ha="center", va="bottom", fontsize=7.8, color="#475569")
    for rect, s in zip(b2, s512):
        lbl = f"{s//1000}k" if s >= 1000 else f"{s}"
        ax2.text(rect.get_x() + rect.get_width() / 2, rect.get_height() * 1.15, lbl,
                 ha="center", va="bottom", fontsize=7.8, color="#152938", weight="bold")
    ax2.set_ylim(min(t128) * 0.5, max(t512) * 3.8)
    ax2.text(0.02, 0.93, "Bar labels = step count needed", transform=ax2.transAxes,
             fontsize=8.5, color="#475569")

    out_path = OUT / "ode_pulse_cost.png"
    fig.savefig(out_path, dpi=180, bbox_inches="tight")
    plt.close(fig)
    return linf, cost_summary


# =============================================================================
# FIGURE 3 (Slide 11): 5-pt vs 9-pt Oono-Puri / Bilapl-Err Laplacian + BCs
# =============================================================================
def lapl_2d_weighted(m: int, adj_weight: float) -> sparse.csc_array:
    """Exact 2D weighted 9-point Dirichlet Laplacian: w * L_plus + (1 - w) * L_cross."""
    n = m - 1
    h = 1.0 / m
    main1 = np.full(n, -2.0)
    off1 = np.ones(n - 1)
    D1 = sparse.diags_array([off1, main1, off1], offsets=[-1, 0, 1], format="csc")
    I1 = sparse.eye_array(n, format="csc")
    # Standard 5-pt: (D1 kron I + I kron D1) / h^2
    L5 = (sparse.kron(D1, I1, format="csc") + sparse.kron(I1, D1, format="csc")) / (h * h)
    if adj_weight == 1.0:
        return L5
    # Diagonal 5-pt cross: ((I1+off) kron (I1+off) ...): S1 has 1 on off-diagonals
    S1 = sparse.diags_array([off1, off1], offsets=[-1, 1], format="csc")
    # L_diag = (S1 kron S1 - 4 I) / (2 h^2)
    Ldiag = (sparse.kron(S1, S1, format="csc") - 4.0 * sparse.eye_array(n * n, format="csc")) / (2.0 * h * h)
    # Convex blend matching discretized_ops: w * L5 + (1 - w) * Ldiag
    # Verify Oono-Puri w=0.5 gives [-12, 2, 1]/4*m^2!
    return adj_weight * L5 + (1.0 - adj_weight) * Ldiag


def build_slide11_figure():
    # Verify exact match against the Oono-Puri (M=4, w=0.5) unit test reference.
    L_test = lapl_2d_weighted(4, 0.5).toarray()
    # Center row (index 4 of 3x3 interior): should be 16/4 * [1,2,1,2,-12,2,1,2,1]
    assert np.allclose(L_test[4], 4.0 * np.array([1, 2, 1, 2, -12, 2, 1, 2, 1]))

    # Experiment A (Left): Directional truncation error of plane wave exp(i k (x cos t + y sin t))
    # For a wave of wavenumber kh = pi/3 (6 grid points per wavelength), exact eigenvalue is -(kh)^2.
    kh = np.pi / 3.0
    theta = np.linspace(0.0, 2.0 * np.pi, 361)
    kx = kh * np.cos(theta)
    ky = kh * np.sin(theta)
    lam_exact = -(kh ** 2)

    lam_5pt = 2.0 * (np.cos(kx) - 1.0) + 2.0 * (np.cos(ky) - 1.0)
    lam_diag = 2.0 * (np.cos(kx) * np.cos(ky) - 1.0)
    lam_oono = 0.5 * lam_5pt + 0.5 * lam_diag          # adj_weight = 0.5 (Oono-Puri)
    lam_bila = (2.0 / 3.0) * lam_5pt + (1.0 / 3.0) * lam_diag  # adj_weight = 2/3 ("bilapl_err")

    rel_5pt = np.abs(lam_5pt - lam_exact) / abs(lam_exact) * 100.0
    rel_oono = np.abs(lam_oono - lam_exact) / abs(lam_exact) * 100.0
    rel_bila = np.abs(lam_bila - lam_exact) / abs(lam_exact) * 100.0

    # Directional spread (max - min) across angles theta
    spread_5pt = float(np.max(rel_5pt) - np.min(rel_5pt))
    spread_oono = float(np.max(rel_oono) - np.min(rel_oono))
    spread_bila = float(np.max(rel_bila) - np.min(rel_bila))

    # Experiment B (Right): 2D Gaussian heat diffusion anisotropy on a coarse grid (M=32)
    # Compare angular std of u(r, theta) at radius r=0.18 after CN evolution
    m = 48
    h = 1.0 / m
    xs = np.arange(1, m) / m
    X, Y = np.meshgrid(xs, xs, indexing="ij")
    sigma0 = 0.045
    u0_2d = np.exp(-((X - 0.5) ** 2 + (Y - 0.5) ** 2) / (2.0 * sigma0 ** 2)).ravel()
    T_2d = 0.004
    # Exact continuous 2D Gaussian at T_2d (far from boundaries, sigma^2 = sigma0^2 + 2*T_2d)
    sig_t2 = sigma0 ** 2 + 2.0 * T_2d
    u_ref_2d = (sigma0 ** 2 / sig_t2) * np.exp(-((X - 0.5) ** 2 + (Y - 0.5) ** 2) / (2.0 * sig_t2))

    # Measure angular anisotropy of evolved 2D Gaussian (axis vs 45-deg diagonal at same radius!)
    # Compare |u(0.5 + d, 0.5) - u(0.5 + d/sqrt(2), 0.5 + d/sqrt(2))| using bicubic interp across M
    from scipy.interpolate import RegularGridInterpolator
    ms = [16, 24, 32, 48, 64]
    aniso_2d = {"5-pt (w=1)": [], "Oono-Puri (w=1/2)": [], "Isotropic (w=2/3)": []}
    r_probe = 0.14
    ang_probe = np.linspace(0.0, 0.5 * np.pi, 73)
    px = 0.5 + r_probe * np.cos(ang_probe)
    py = 0.5 + r_probe * np.sin(ang_probe)
    pts = np.column_stack([px, py])
    for mm in ms:
        xs_m = np.arange(1, mm) / mm
        Xm, Ym = np.meshgrid(xs_m, xs_m, indexing="ij")
        u0_m = np.exp(-((Xm - 0.5) ** 2 + (Ym - 0.5) ** 2) / (2.0 * sigma0 ** 2)).ravel()
        steps_m = 64
        dt_m = T_2d / steps_m
        for lbl, w in (("5-pt (w=1)", 1.0), ("Oono-Puri (w=1/2)", 0.5), ("Isotropic (w=2/3)", 2.0 / 3.0)):
            Lm = lapl_2d_weighted(mm, w)
            um = step_cn(Lm, u0_m, dt_m, steps_m, rannacher=False).reshape(mm - 1, mm - 1)
            interp = RegularGridInterpolator((xs_m, xs_m), um, method="cubic")
            ring = interp(pts)
            aniso_2d[lbl].append(float(np.max(ring) - np.min(ring)))

    # Experiment C (Middle): 1D heat evolution comparing Dirichlet vs Neumann vs Robin BCs
    # (illustrating BoxDomain's low_robin / high_robin flexibility!)
    m1 = 64
    h1 = 1.0 / m1
    T1 = 0.08
    steps1 = 80
    dt1 = T1 / steps1
    # Full grid including boundaries 0..m1 for Neumann/Robin; u0 = sin(pi x) + 0.35
    x_full = np.linspace(0.0, 1.0, m1 + 1)
    u0_bc = np.exp(-((x_full - 0.5) / 0.14) ** 2)

    def evolve_1d_bc(gamma_robin):
        """gamma=None -> Dirichlet (u=0); gamma=0 -> Neumann (u_n=0); gamma>0 -> Robin (u_n + gamma*u = 0)."""
        if gamma_robin is None:
            L_d = lapl_1d_dirichlet(m1)
            u_int = step_cn(L_d, u0_bc[1:-1], dt1, steps1)
            out = np.zeros_like(u0_bc)
            out[1:-1] = u_int
            return out
        n = m1 + 1
        main = np.full(n, -2.0)
        upper = np.ones(n - 1)
        lower = np.ones(n - 1)
        # Symmetric ghost-point Robin: u_{-1} = u_1 - 2*h*gamma*u_0 -> (-2 - 2*h*gamma) u_0 + 2 u_1
        main[0] = -2.0 - 2.0 * h1 * gamma_robin
        upper[0] = 2.0
        main[-1] = -2.0 - 2.0 * h1 * gamma_robin
        lower[-1] = 2.0
        L_r = sparse.diags_array([lower, main, upper], offsets=[-1, 0, 1], format="csc") / (h1 * h1)
        return step_cn(L_r, u0_bc, dt1, steps1)

    u_dir = evolve_1d_bc(None)
    u_rob = evolve_1d_bc(3.0)
    u_neu = evolve_1d_bc(0.0)

    fig = plt.figure(figsize=(11.6, 4.3), layout="constrained")
    gs = fig.add_gridspec(1, 3, width_ratios=[1.12, 1.05, 1.05])

    # Panel 1: Polar plot of relative eigenvalue error vs angle theta
    ax1 = fig.add_subplot(gs[0], projection="polar")
    ax1.plot(theta, rel_5pt, color="#B84621", lw=2.2, label=f"5-pt (spread {spread_5pt:.2f}%)")
    ax1.plot(theta, rel_oono, color="#2563EB", lw=2.2, ls="--", label=f"Oono-Puri $w=\\frac{{1}}{{2}}$ ({spread_oono:.2f}%)")
    ax1.plot(theta, rel_bila, color="#127466", lw=2.4, label=f"Isotropic $w=\\frac{{2}}{{3}}$ ({spread_bila:.2f}%)")
    ax1.set_title("2D angular error ($kh=\\pi/3$)", pad=14, weight="bold", color="#152938", fontsize=11.5)
    ax1.set_rticks([3, 6, 9])
    ax1.set_yticklabels(["3%", "6%", "9%"], fontsize=8.5, color="#475569")
    ax1.legend(loc="upper center", bbox_to_anchor=(0.5, -0.16), fontsize=8.4, ncol=1)

    # Panel 2: 2D Gaussian ring anisotropy (max - min at r = 0.14) vs h
    ax2 = fig.add_subplot(gs[1])
    hs = 1.0 / np.array(ms)
    ax2.loglog(hs, aniso_2d["5-pt (w=1)"], "o-", color="#B84621", lw=2.1, ms=6.5, mfc="white", label="5-pt ($w=1$, $O(h^2)$)")
    ax2.loglog(hs, aniso_2d["Oono-Puri (w=1/2)"], "s--", color="#2563EB", lw=2.1, ms=6.5, mfc="white", label="Oono-Puri ($w=1/2$)")
    ax2.loglog(hs, aniso_2d["Isotropic (w=2/3)"], "^-", color="#127466", lw=2.2, ms=7.0, mfc="white", label="Isotropic ($w=2/3$, $O(h^4)$)")
    ax2.set_title("2D Gaussian ring anisotropy ($r=0.14$)", loc="left", weight="bold", color="#152938", fontsize=11.2)
    ax2.set_xlabel("Grid spacing $h$")
    ax2.set_ylabel("Angular variation $\\max - \\min$")
    ax2.grid(alpha=0.22, which="both")
    ax2.legend(loc="lower right", fontsize=8.4)

    # Panel 3: General BCs (Dirichlet vs Robin vs Neumann)
    ax3 = fig.add_subplot(gs[2])
    ax3.plot(x_full, u0_bc, ":", color="#94A3B8", lw=1.6, label="Initial ($t=0$)")
    ax3.plot(x_full, u_neu, color="#127466", lw=2.2, label="Neumann ($u_n=0$)")
    ax3.plot(x_full, u_rob, color="#2563EB", lw=2.2, ls="--", label="Robin ($u_n+3u=0$)")
    ax3.plot(x_full, u_dir, color="#B84621", lw=2.2, label="Dirichlet ($u=0$)")
    ax3.set_ylim(-0.04, 1.15)
    ax3.set_title("General BCs via ghost points ($T=0.08$)", loc="left", weight="bold", color="#152938", fontsize=11.2)
    ax3.set_xlabel("Position $x$")
    ax3.set_ylabel("Temperature $u$")
    ax3.grid(alpha=0.22)
    ax3.legend(loc="upper right", fontsize=8.2)

    out_path = OUT / "laplacian_9pt.png"
    fig.savefig(out_path, dpi=180, bbox_inches="tight")
    plt.close(fig)
    return {
        "spread_5pt_pct": spread_5pt,
        "spread_oono_pct": spread_oono,
        "spread_bila_pct": spread_bila,
        "anisotropy_reduction_x": spread_5pt / spread_bila,
        "ring_aniso_M32": {k: v[2] for k, v in aniso_2d.items()},
        "ring_aniso_M64": {k: v[4] for k, v in aniso_2d.items()},
        "mass_neumann_ratio": float(np.trapezoid(u_neu, x_full) / np.trapezoid(u0_bc, x_full)),
    }


if __name__ == "__main__":
    orders = build_slide9_figure()
    linf, cost_summary = build_slide10_figure()
    lapl_stats = build_slide11_figure()
    summary = {
        "slide9_temporal_orders": orders,
        "slide10_pulse_linf": linf,
        "slide10_cost": cost_summary,
        "slide11_laplacian": lapl_stats,
    }
    (OUT / "extension_summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(summary, indent=2))
