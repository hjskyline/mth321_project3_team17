# Experimental Evidence & Presentation Order

Interactive browser lab (offline, zero dependencies): open [`../demo.html`](../demo.html).

## 1 · Why does the same square heat pulse produce completely different edges?

![Square pulse and error](pulse.png)

At the jump edges of the square pulse ($3/8 < x < 5/8$, $M = 128$, $\Delta t = 1/1024$), exact heat diffusion smooths the step monotonically while ordinary Crank–Nicolson (CN) rings with alternating overshoots. Replacing the first CN step by two backward Euler half-steps (Rannacher startup) cuts the step-1 full-grid $L^\infty$ error against the continuous Fourier series from **0.2736** to **0.0330** (**8.3× reduction**). Data: [pulse_errors.csv](pulse_errors.csv) · [pulse_profiles.csv](pulse_profiles.csv).

## 2 · Verify the solvers first, then explain the threshold

![Separated refinement](convergence.png)

Separated refinement isolates spatial and temporal accuracy. Against the same-grid semidiscrete exact solution, the finest pairwise temporal orders are FTCS **0.997**, CN **2.000**, and Rannacher + CN **2.000**. Spatial orders are 2.000 for both FTCS and CN, with step-halving change verified below 1.6% of the measured error (`half_dt_change_over_error ≤ 1.55%`). Data: [convergence.csv](convergence.csv).

![Threshold](stability.png)

The vertical dashed line marks $z = \mu_{M-1}\Delta t = 2$. Crossing $z = 2$ pushes FTCS outside its stability limit ($|1 - z| > 1$) and flips the CN amplification factor from positive to negative, creating bounded alternating oscillations. Data: [stability.csv](stability.csv).

### Course Tutorial 10 Benchmarks (Automated Regression)

| Benchmark | Method | Metric | Observed | Published Reference | Rel. Diff |
|---|---|---|---:|---:|---:|
| Tutorial 10 B | FTCS | First-step factor (r = 0.49) | -0.959244 | -0.959244 | 2.31e-16 |
| Tutorial 10 B | FTCS | Final amplitude (r = 0.49) | 0.000243142 | 0.000243142 | 2.71e-14 |
| Tutorial 10 B | FTCS | First-step factor (r = 0.51) | -1.03921 | -1.03921 | 2.14e-16 |
| Tutorial 10 B | FTCS | Final amplitude (r = 0.51) | 2192.63 | 2192.63 | 1.18e-14 |
| Tutorial 10 C | CN | First-step factor (r = 40) | -0.975306 | -0.9753 | 6.45e-06 |
| Tutorial 10 C | CN | Final temporal L2 error (r = 40) | 0.00633747 | 0.006337 | 7.43e-05 |
| Tutorial 10 C | Rannacher | First-step factor (r = 40) | 0.000152445 | 0.0001524 | 2.94e-04 |
| Tutorial 10 C | Rannacher | Final temporal L2 error (r = 40) | 4.89122e-06 | 4.891e-06 | 4.52e-05 |

Data: [tutorial_benchmarks.csv](tutorial_benchmarks.csv).

## 3 · How severe is the physical violation of a stable scheme?

![Positive heat spike](positivity.png)

For a unit-height grid spike ($M = 128$) at mesh ratio $r = 16$, ordinary CN sends the positive centre from $+1$ to **-0.652** while the exact semidiscrete heat flow stays at **+0.071**. Yet CN's discrete squared $L^2$ norm still decreases to **66.2%** of its initial value, cleanly separating $L^2$ stability from the discrete maximum principle. Data: [positivity.csv](positivity.csv).

## 4 · When is startup damping worth its cost? (1D $L^2$ & Multi-Output Planning)

![Decision map](startup.png)

Across 42 two-mode configurations at first-step $L^2$ tolerance 0.01, ordinary CN passes 24, Rannacher damping is needed in 10, and neither single-interval option passes in 8. Data: [startup.csv](startup.csv) · Animation: [startup.gif](startup.gif).

![Transfer and work](transfer.png)

Generalizing via the orthonormal DST-I spectrum gives a tolerance-driven first-interval controller. Across 27 held-out inputs × 3 tolerances, it achieves **81/81** first-step passes with maximum discrepancy **7.67e-16** against independent `expm_multiply` references. Data: [transfer.csv](transfer.csv).

| First-Step $L^2$ Tol | Linear Solves (Uniform / Controlled) | Median Runtime ms (Uniform / Controlled) | Worst Controlled Error |
|---:|---:|---:|---:|
| 0.0025 | 864 / 115 | 5.69 / 3.11 | 0.002422 |
| 0.01 | 432 / 61 | 3.80 / 2.72 | 0.009883 |
| 0.04 | 216 / 38 | 2.67 / 2.53 | 0.03905 |

Data: [controller_cost.csv](controller_cost.csv).

![Matched accuracy costs](cost.png)

| Max $L^\infty$ Target | Method | Steps | Measured Max Error | Median Time (ms) |
|---:|---|---:|---:|---:|
| 0.002 | FTCS | 1024 | 0.000127 | 1.37 |
| 0.0005 | FTCS | 1024 | 0.000127 | 1.37 |
| 0.002 | CN | 32 | 0.00119 | 0.19 |
| 0.0005 | CN | 64 | 0.000476 | 0.32 |
| 0.002 | Rannacher | 64 | 0.000146 | 0.32 |
| 0.0005 | Rannacher | 64 | 0.000146 | 0.32 |

Data: [cost_trials.csv](cost_trials.csv) · [matched_cost.csv](matched_cost.csv).

### Beyond Step 1: Trajectory Overshoot Counterexample & Space–Time Plateau

![Trajectory counterexample and pass rates](trajectory.png)

Controlling only step 1 is not enough when later CN steps re-introduce temporal error: on `Sine k=8` ($M = 128$, tol 0.0025), step 1 passes (`0.00202`) while step 2 spikes to `0.01162`. Upgrading to a minimum-work all-outputs spectral planner (over first-interval startup plus uniform subsequent CN substeps) raises full-trajectory pass rates from **38/48** (594 solves, 10.17 ms) to **48/48** (688 solves, 12.28 ms). Data: [trajectory_cases.csv](trajectory_cases.csv) · [trajectory_steps.csv](trajectory_steps.csv) · [trajectory_timing.csv](trajectory_timing.csv).

![Space-time error plateau](space_time.png)

At fixed $M = 128$ ($T = 1/1024$), refining time from 32 to 256 steps drops pure temporal error from **6.90e-06** to **1.08e-07**, yet total PDE error stays pinned at the spatial floor **2.03e-04**. Refining space to $M = 256$ lowers total error to **5.09e-05**. Data: [space_time.csv](space_time.csv).

## 5 · Extension B: The Giles–Carter Heat-Flux Trap & $H^1$ Regime Atlas

![Heat flux and curvature diagnostics](flux_diagnostics.png)

Even when temperature looks benign (Tent step-1 CN $L^\infty$ error = **0.0165**), staggered heat flux $q = -u_x$ suffers a massive **1.445** overshoot (and **35.04** on the Square pulse). Four backward Euler quarter-steps (`Rannacher4q`, Giles & Carter `RT1/4`) reduce step-1 flux $L^\infty$ error to **0.073** (Tent, **19.8×**) and **0.94** (Pulse, **37.1×**), outperforming both `RT1/2` and `RT2/2` at step 2 by limiting low-frequency first-order bias. Data: [flux_errors.csv](flux_errors.csv) · [flux_profiles.csv](flux_profiles.csv).

![Flux regime atlas and H1 transfer](flux_regime.png)

Because summation by parts yields an exact Parseval identity for the staggered $H^1$ flux seminorm, our spectral controller switches seamlessly from $L^2$ to $H^1$. Across 81 held-out tests, **44/81** of the $L^2$-controlled plans violate the matching relative $H^1$ flux tolerance, whereas the $H^1$-controlled selector passes **81/81**. Data: [flux_transfer.csv](flux_transfer.csv) · [regime_atlas.csv](regime_atlas.csv).

## 6 · Extension A: 2D Heat Plate, ADI Splitting & >20× Wall-Clock Speedup

![2D corner mode amplification](corner_mode_2d.png)

On $[0,1]^2$, Peaceman–Rachford ADI has exact modal gain $g_{\text{ADI}}(z_x, z_y) = \frac{1-z_x/2}{1+z_x/2}\cdot\frac{1-z_y/2}{1+z_y/2}$. In the axial regime ($z_x \gg 2, z_y \ll 2$, e.g. $(31,1)$ at $z_x = 24$ where $g_{\text{ADI}} = -0.799$), ADI flips sign like CN2D; when both $z_x, z_y \gg 2$ (diagonal corner $(31,31)$ where $g_{\text{ADI}} = +0.716$ at $z_x = 24$), $g_{\text{ADI}} \to (-1)(-1) = +1$, freezing checkerboard artifacts instead of damping them. Factored Rannacher-ADI (`(I - αL_x)(I - αL_y)`) uses 1D SPD tridiagonal Cholesky factors, guarantees strict non-negativity across the damped startup interval (M-matrix inverse), and strongly suppresses both edge and corner high frequencies. Data: [corner_mode_2d.csv](corner_mode_2d.csv) · [convergence_2d.csv](convergence_2d.csv).

![2D Hot Cross field and spectrum](plate_2d.png)

On the 2D Hot Cross ($M = 64$, $\Delta t = 1/256$, step 1), `CN2D` drops to negative temperature **-0.1138** ($L^\infty$ error **0.4872**), `ADI` retains edge/corner ringing ($L^\infty$ **0.2920**), and `ADI-Rannacher4q` slashes $L^\infty$ error to **0.0156** (**31.2×** over CN2D, **18.7×** over ADI) while remaining non-negative (`min >= 0`) throughout all 8 tested steps and cutting high-frequency spectral energy to `0.00%`. Data: [plate_2d_errors.csv](plate_2d_errors.csv) · [plate_2d_snapshots.npz](plate_2d_snapshots.npz) · Animation: [plate_2d.gif](plate_2d.gif).

![2D transfer and wall-clock scaling](cost_2d.png)

Our 2D DST-I spectral controller passes **54/54** held-out 2D cases and delivers a dramatic wall-clock speedup on the 8-step 2D Hot Cross benchmark (matched first-step $L^2 \le 0.01$, timed over all 8 full intervals):

| Grid (Unknowns) | CN2D Uniform (Sparse LU) | Damped CN2D (Sparse LU) | ADI Uniform | ADI Controlled | Speedup vs CN2D |
|---|---:|---:|---:|---:|---:|
| 32 × 32 (961) | 1.80 ms (32) | 1.82 ms (11, Rannacher4q2D) | 0.37 ms (16) | **0.26 ms** (9, ADI) | **7.0×** |
| 64 × 64 (3,969) | 9.16 ms (32) | 10.67 ms (11, Rannacher4q2D) | 2.33 ms (32) | **0.78 ms** (11, ADI-Rannacher4q) | **11.7×** |
| 96 × 96 (9,025) | 32.21 ms (64) | 27.01 ms (11, Rannacher4q2D) | 9.54 ms (64) | **1.68 ms** (11, ADI-Rannacher4q) | **19.1×** |
| 128 × 128 (16,129) | 63.50 ms (64) | 52.96 ms (11, Rannacher4q2D) | 17.04 ms (64) | **2.95 ms** (11, ADI-Rannacher4q) | **21.5×** |

Notice the key linear-algebra takeaway: because two half-steps (`Rannacher2D`) give first-step $L^2 = 0.0153 > 0.01$ at $M = 128$, both the damped sparse baseline and `ADI Controlled` select four quarter-steps (`Rannacher4q2D` / `ADI-Rannacher4q`) followed by seven full CN/ADI intervals (whose implicit left-hand operators use coefficient $\Delta t/2$). Both therefore build two factorisations (for $\Delta t/4$ and $\Delta t/2$), but a second **2D** sparse LU costs tens of milliseconds and erases most solve-count savings, whereas a second **1D** banded Cholesky costs microseconds and unlocks the full >20× wall-clock speedup. Data: [transfer_2d.csv](transfer_2d.csv) · [cost_2d.csv](cost_2d.csv) · [environment.json](environment.json).
