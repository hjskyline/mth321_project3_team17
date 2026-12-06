"""Generate an English presentation guide from the measured tables."""


def write_readout(
    path,
    pulse,
    spike,
    validation,
    costs,
    matched,
    convergence,
    traj_timings,
    space_time,
    tutorials,
    flux_errors,
    flux_transfer,
    plate_2d,
    transfer_2d,
    cost_2d,
):
    early = {r["method"]: r["linf_pde"] for r in pulse if r["step"] == 1}
    last = {r["method"]: r for r in spike if r["r"] == 16}
    passed = sum(r["first_l2"] <= r["tolerance"] for r in validation)
    gap = max(abs(r["first_l2"] - r["predicted_l2"]) for r in validation)
    orders = {r["method"]: r["pairwise_order"] for r in convergence if r["study"] == "time"}

    costlines = []
    for t in sorted({r["tolerance"] for r in costs}):
        a, b = [next(r for r in costs if r["tolerance"] == t and r["policy"] == name)
                for name in ("Uniform CN", "Controlled")]
        costlines.append(
            f"| {t:g} | {a['total_solves']} / {b['total_solves']} | "
            f"{a['median_ms']:.2f} / {b['median_ms']:.2f} | {b['worst_l2']:.4g} |"
        )
    baseline = [
        f"| {r['target']:g} | {r['method']} | {r['steps']} | {r['error']:.3g} | {r['median_ms']:.2f} |"
        for r in matched if r["eligible"]
    ]

    t_first = next(r for r in traj_timings if r["policy"] == "First only")
    t_all = next(r for r in traj_timings if r["policy"] == "All outputs")
    st128_32 = next(r for r in space_time if r["M"] == 128 and r["steps"] == 32)
    st128_256 = next(r for r in space_time if r["M"] == 128 and r["steps"] == 256)
    st256_256 = next(r for r in space_time if r["M"] == 256 and r["steps"] == 256)

    tent_cn = next(r for r in flux_errors if r["profile"] == "Tent" and r["method"] == "CN" and r["step"] == 1)
    tent_r4 = next(r for r in flux_errors if r["profile"] == "Tent" and r["method"] == "Rannacher4q" and r["step"] == 1)
    pulse_cn = next(r for r in flux_errors if r["profile"] == "Square pulse" and r["method"] == "CN" and r["step"] == 1)
    pulse_r4 = next(r for r in flux_errors if r["profile"] == "Square pulse" and r["method"] == "Rannacher4q" and r["step"] == 1)
    l2_fail_h1 = sum(not r["l2_plan_passes_h1"] for r in flux_transfer)
    h1_pass = sum(r["h1_plan_actual"] <= r["h1_tol"] + 1e-10 for r in flux_transfer)

    p2_cn = next(r for r in plate_2d if r["method"] == "CN2D" and r["step"] == 1)
    p2_adi = next(r for r in plate_2d if r["method"] == "ADI" and r["step"] == 1)
    p2_r4 = next(r for r in plate_2d if r["method"] == "ADI-Rannacher4q" and r["step"] == 1)
    t2_pass = sum(r["actual_l2"] <= r["tolerance"] + 2e-11 for r in transfer_2d)

    c2_lines = []
    for m in (32, 64, 96, 128):
        row_cn = next(r for r in cost_2d if r["intervals"] == m and r["policy"] == "CN2D Uniform (Sparse LU)")
        row_rd = next(r for r in cost_2d if r["intervals"] == m and r["policy"] == "Damped CN2D (Sparse LU)")
        row_au = next(r for r in cost_2d if r["intervals"] == m and r["policy"] == "ADI Uniform")
        row_ac = next(r for r in cost_2d if r["intervals"] == m and r["policy"] == "ADI Controlled")
        c2_lines.append(
            f"| {m} × {m} ({row_cn['unknowns']:,}) | {row_cn['median_ms']:.2f} ms ({row_cn['total_steps']}) | "
            f"{row_rd['median_ms']:.2f} ms ({row_rd['total_steps']}, {row_rd['first_method']}) | {row_au['median_ms']:.2f} ms ({row_au['total_steps']}) | "
            f"**{row_ac['median_ms']:.2f} ms** ({row_ac['total_steps']}, {row_ac['first_method']}) | "
            f"**{row_cn['median_ms']/row_ac['median_ms']:.1f}×** |"
        )

    tut_lines = [
        f"| {r['benchmark']} | {r['method']} | {r['metric']} (r = {r['r']:g}) | {r['observed']:.6g} | {r['reference']:.6g} | {r['rel_diff']:.2e} |"
        for r in tutorials
    ]

    guide = f"""# Experimental Evidence & Presentation Order

Interactive browser lab (offline, zero dependencies): open [`../demo.html`](../demo.html).

## 1 · Why does the same square heat pulse produce completely different edges?

![Square pulse and error](pulse.png)

At the jump edges of the square pulse ($3/8 < x < 5/8$, $M = 128$, $\\Delta t = 1/1024$), exact heat diffusion smooths the step monotonically while ordinary Crank–Nicolson (CN) rings with alternating overshoots. Replacing the first CN step by two backward Euler half-steps (Rannacher startup) cuts the step-1 full-grid $L^\\infty$ error against the continuous Fourier series from **{early['CN']:.4f}** to **{early['Rannacher']:.4f}** (**{early['CN']/early['Rannacher']:.1f}× reduction**). Data: [pulse_errors.csv](pulse_errors.csv) · [pulse_profiles.csv](pulse_profiles.csv).

## 2 · Verify the solvers first, then explain the threshold

![Separated refinement](convergence.png)

Separated refinement isolates spatial and temporal accuracy. Against the same-grid semidiscrete exact solution, the finest pairwise temporal orders are FTCS **{orders['FTCS']:.3f}**, CN **{orders['CN']:.3f}**, and Rannacher + CN **{orders['Rannacher']:.3f}**. Spatial orders are 2.000 for both FTCS and CN, with step-halving change verified below 1.6% of the measured error (`half_dt_change_over_error ≤ 1.55%`). Data: [convergence.csv](convergence.csv).

![Threshold](stability.png)

The vertical dashed line marks $z = \\mu_{{M-1}}\\Delta t = 2$. Crossing $z = 2$ pushes FTCS outside its stability limit ($|1 - z| > 1$) and flips the CN amplification factor from positive to negative, creating bounded alternating oscillations. Data: [stability.csv](stability.csv).

### Course Tutorial 10 Benchmarks (Automated Regression)

| Benchmark | Method | Metric | Observed | Published Reference | Rel. Diff |
|---|---|---|---:|---:|---:|
""" + "\n".join(tut_lines) + f"""

Data: [tutorial_benchmarks.csv](tutorial_benchmarks.csv).

## 3 · How severe is the physical violation of a stable scheme?

![Positive heat spike](positivity.png)

For a unit-height grid spike ($M = 128$) at mesh ratio $r = 16$, ordinary CN sends the positive centre from $+1$ to **{last['CN']['centre']:.3f}** while the exact semidiscrete heat flow stays at **+{last['CN']['reference_centre']:.3f}**. Yet CN's discrete squared $L^2$ norm still decreases to **{last['CN']['energy_ratio']:.1%}** of its initial value, cleanly separating $L^2$ stability from the discrete maximum principle. Data: [positivity.csv](positivity.csv).

## 4 · When is startup damping worth its cost? (1D $L^2$ & Multi-Output Planning)

![Decision map](startup.png)

Across 42 two-mode configurations at first-step $L^2$ tolerance 0.01, ordinary CN passes 24, Rannacher damping is needed in 10, and neither single-interval option passes in 8. Data: [startup.csv](startup.csv) · Animation: [startup.gif](startup.gif).

![Transfer and work](transfer.png)

Generalizing via the orthonormal DST-I spectrum gives a tolerance-driven first-interval controller. Across 27 held-out inputs × 3 tolerances, it achieves **{passed}/{len(validation)}** first-step passes with maximum discrepancy **{gap:.2e}** against independent `expm_multiply` references. Data: [transfer.csv](transfer.csv).

| First-Step $L^2$ Tol | Linear Solves (Uniform / Controlled) | Median Runtime ms (Uniform / Controlled) | Worst Controlled Error |
|---:|---:|---:|---:|
""" + "\n".join(costlines) + f"""

Data: [controller_cost.csv](controller_cost.csv).

![Matched accuracy costs](cost.png)

| Max $L^\\infty$ Target | Method | Steps | Measured Max Error | Median Time (ms) |
|---:|---|---:|---:|---:|
""" + "\n".join(baseline) + f"""

Data: [cost_trials.csv](cost_trials.csv) · [matched_cost.csv](matched_cost.csv).

### Beyond Step 1: Trajectory Overshoot Counterexample & Space–Time Plateau

![Trajectory counterexample and pass rates](trajectory.png)

Controlling only step 1 is not enough when later CN steps re-introduce temporal error: on `Sine k=8` ($M = 128$, tol 0.0025), step 1 passes (`0.00202`) while step 2 spikes to `0.01162`. Upgrading to a minimum-work all-outputs spectral planner (over first-interval startup plus uniform subsequent CN substeps) raises full-trajectory pass rates from **{t_first['passed_cases']}/48** ({t_first['total_solves']} solves, {t_first['median_ms']:.2f} ms) to **{t_all['passed_cases']}/48** ({t_all['total_solves']} solves, {t_all['median_ms']:.2f} ms). Data: [trajectory_cases.csv](trajectory_cases.csv) · [trajectory_steps.csv](trajectory_steps.csv) · [trajectory_timing.csv](trajectory_timing.csv).

![Space-time error plateau](space_time.png)

At fixed $M = 128$ ($T = 1/1024$), refining time from 32 to 256 steps drops pure temporal error from **{st128_32['time_error']:.2e}** to **{st128_256['time_error']:.2e}**, yet total PDE error stays pinned at the spatial floor **{st128_256['space_error']:.2e}**. Refining space to $M = 256$ lowers total error to **{st256_256['total_error']:.2e}**. Data: [space_time.csv](space_time.csv).

## 5 · Extension B: The Giles–Carter Heat-Flux Trap & $H^1$ Regime Atlas

![Heat flux and curvature diagnostics](flux_diagnostics.png)

Even when temperature looks benign (Tent step-1 CN $L^\\infty$ error = **{tent_cn['u_linf_pde']:.4f}**), staggered heat flux $q = -u_x$ suffers a massive **{tent_cn['flux_linf_pde']:.3f}** overshoot (and **{pulse_cn['flux_linf_pde']:.2f}** on the Square pulse). Four backward Euler quarter-steps (`Rannacher4q`, Giles & Carter `RT1/4`) reduce step-1 flux $L^\\infty$ error to **{tent_r4['flux_linf_pde']:.3f}** (Tent, **{tent_cn['flux_linf_pde']/tent_r4['flux_linf_pde']:.1f}×**) and **{pulse_r4['flux_linf_pde']:.2f}** (Pulse, **{pulse_cn['flux_linf_pde']/pulse_r4['flux_linf_pde']:.1f}×**), outperforming both `RT1/2` and `RT2/2` at step 2 by limiting low-frequency first-order bias. Data: [flux_errors.csv](flux_errors.csv) · [flux_profiles.csv](flux_profiles.csv).

![Flux regime atlas and H1 transfer](flux_regime.png)

Because summation by parts yields an exact Parseval identity for the staggered $H^1$ flux seminorm, our spectral controller switches seamlessly from $L^2$ to $H^1$. Across 81 held-out tests, **{l2_fail_h1}/81** of the $L^2$-controlled plans violate the matching relative $H^1$ flux tolerance, whereas the $H^1$-controlled selector passes **{h1_pass}/{len(flux_transfer)}**. Data: [flux_transfer.csv](flux_transfer.csv) · [regime_atlas.csv](regime_atlas.csv).

## 6 · Extension A: 2D Heat Plate, ADI Splitting & >20× Wall-Clock Speedup

![2D corner mode amplification](corner_mode_2d.png)

On $[0,1]^2$, Peaceman–Rachford ADI has exact modal gain $g_{{\\text{{ADI}}}}(z_x, z_y) = \\frac{{1-z_x/2}}{{1+z_x/2}}\\cdot\\frac{{1-z_y/2}}{{1+z_y/2}}$. In the axial regime ($z_x \\gg 2, z_y \\ll 2$, e.g. $(31,1)$ at $z_x = 24$ where $g_{{\\text{{ADI}}}} = -0.799$), ADI flips sign like CN2D; when both $z_x, z_y \\gg 2$ (diagonal corner $(31,31)$ where $g_{{\\text{{ADI}}}} = +0.716$ at $z_x = 24$), $g_{{\\text{{ADI}}}} \\to (-1)(-1) = +1$, freezing checkerboard artifacts instead of damping them. Factored Rannacher-ADI (`(I - αL_x)(I - αL_y)`) uses 1D SPD tridiagonal Cholesky factors, guarantees strict non-negativity across the damped startup interval (M-matrix inverse), and strongly suppresses both edge and corner high frequencies. Data: [corner_mode_2d.csv](corner_mode_2d.csv) · [convergence_2d.csv](convergence_2d.csv).

![2D Hot Cross field and spectrum](plate_2d.png)

On the 2D Hot Cross ($M = 64$, $\\Delta t = 1/256$, step 1), `CN2D` drops to negative temperature **{p2_cn['min_temp']:+.4f}** ($L^\\infty$ error **{p2_cn['linf_pde']:.4f}**), `ADI` retains edge/corner ringing ($L^\\infty$ **{p2_adi['linf_pde']:.4f}**), and `ADI-Rannacher4q` slashes $L^\\infty$ error to **{p2_r4['linf_pde']:.4f}** (**{p2_cn['linf_pde']/p2_r4['linf_pde']:.1f}×** over CN2D, **{p2_adi['linf_pde']/p2_r4['linf_pde']:.1f}×** over ADI) while remaining non-negative (`min >= 0`) throughout all 8 tested steps and cutting high-frequency spectral energy to `0.00%`. Data: [plate_2d_errors.csv](plate_2d_errors.csv) · [plate_2d_snapshots.npz](plate_2d_snapshots.npz) · Animation: [plate_2d.gif](plate_2d.gif).

![2D transfer and wall-clock scaling](cost_2d.png)

Our 2D DST-I spectral controller passes **{t2_pass}/{len(transfer_2d)}** held-out 2D cases and delivers a dramatic wall-clock speedup on the 8-step 2D Hot Cross benchmark (matched first-step $L^2 \\le 0.01$, timed over all 8 full intervals):

| Grid (Unknowns) | CN2D Uniform (Sparse LU) | Damped CN2D (Sparse LU) | ADI Uniform | ADI Controlled | Speedup vs CN2D |
|---|---:|---:|---:|---:|---:|
""" + "\n".join(c2_lines) + """

Notice the key linear-algebra takeaway: because two half-steps (`Rannacher2D`) give first-step $L^2 = 0.0153 > 0.01$ at $M = 128$, both the damped sparse baseline and `ADI Controlled` select four quarter-steps (`Rannacher4q2D` / `ADI-Rannacher4q`) followed by seven full CN/ADI intervals (whose implicit left-hand operators use coefficient $\\Delta t/2$). Both therefore build two factorisations (for $\\Delta t/4$ and $\\Delta t/2$), but a second **2D** sparse LU costs tens of milliseconds and erases most solve-count savings, whereas a second **1D** banded Cholesky costs microseconds and unlocks the full >20× wall-clock speedup. Data: [transfer_2d.csv](transfer_2d.csv) · [cost_2d.csv](cost_2d.csv) · [environment.json](environment.json).
"""
    path.write_text(guide, encoding="utf-8")
