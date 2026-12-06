# MTH321 Project 3 · Team 17

**Research question:** *In 1D and 2D heat-diffusion simulations, when is Crank–Nicolson's unconditional stability misleading, how can we predict and control transient errors across temperature ($L^2$), heat flux ($H^1$), full trajectories, and 2D operator splitting, and what is the measured cost–accuracy trade-off?*

**[Full English Results & Presentation Guide](results/README.md)** · **[Offline Interactive Browser Lab](demo.html)** · [Square Pulse](results/pulse.png) · [Flux Trap](results/flux_diagnostics.png) · [2D Hot Cross](results/plate_2d.png) · [2D >20× Speedup](results/cost_2d.png)

## One-Command Reproduction

Use Python 3.12. In a fresh virtual environment, install pinned dependencies once:

```sh
python -m pip install -r requirements.txt
python run_all.py
```

(`python reproduce.py` runs the identical pipeline.) This executes all 20 unit tests and the standalone standard-library FTCS reference (`experiments/heat_baseline.py`), regenerates 24 CSV tables and `results/plate_2d_snapshots.npz`, renders 14 static figures and 2 fixed-axis GIF animations, updates [results/README.md](results/README.md), and records [results/environment.json](results/environment.json). All numerical experiments are completely deterministic (no random sampling); only wall-clock timing columns vary across hardware.

## Mathematical Model, Schemes & Library Boundary

All quantities are dimensionless ($\kappa = 1$). We solve the homogeneous Dirichlet heat IBVP:
- **1D:** $u_t = u_{xx}$ on $(0, 1)$ with $u(0, t) = u(1, t) = 0$, discretised on $M$ uniform intervals ($h = 1/M$, $M - 1$ interior nodes).
- **2D:** $u_t = u_{xx} + u_{yy}$ on $(0, 1)^2$ with $u|_{\partial\Omega} = 0$, discretised on $M \times M$ uniform intervals ($(M - 1)^2$ interior unknowns).

Well-posedness follows from the energy identity $\frac{d}{dt}\|u\|_2^2 = -2\|\nabla u\|_2^2$ (uniqueness and continuous dependence) and exact sine-series representations (existence).

- **Derived and implemented directly:** centred spatial operators $L_h$ and $L_{2D}$; explicit FTCS, Crank–Nicolson (CN), and Giles–Carter Rannacher startups (`Rannacher` = 2 backward Euler half-steps `RT1/2`, `Rannacher4q` = 4 quarter-steps `RT1/4`, `Rannacher2x2` = 4 half-steps `RT2/2`); staggered cell-face heat flux $q_{j+1/2} = -(u_{j+1} - u_j)/h$ and discrete curvature $L_h u$; 2D Peaceman–Rachford ADI splitting and factored Rannacher-ADI (whose backward-Euler startup interval is M-matrix positivity-preserving); and exact DST-I spectral controllers for $L^2$, $H^1$/$H^2$, full trajectories, and 2D grids.
- **Library routines called (all direct, zero iterative solver tolerances):**
  - `scipy.sparse.linalg.splu` (direct sparse LU, factored once per distinct implicit coefficient: one factor for constant-step CN / `RT1/2` / `RT2/2`, two factors for `RT1/4` quarter-step startup plus continuation) for 1D tridiagonal CN/Rannacher and 2D unsplit sparse baselines (`CN2D`, `Rannacher2D`, `Rannacher4q2D`).
  - `scipy.linalg.cholesky_banded` / `cho_solve_banded` (direct SPD banded Cholesky, factored once per distinct implicit coefficient) for $O(M^2)$ 1D directional sweeps in 2D ADI and Rannacher-ADI.
  - `scipy.fft.dst` / `dstn` / `idstn` (orthonormal type-I discrete sine transform) for exact modal decomposition on uniform Dirichlet grids.
  - `scipy.sparse.linalg.expm_multiply` and `scipy.linalg.eigh_tridiagonal` strictly as **independent verification oracles** (never inside production time steppers).

## Summary of Experimental Evidence

| Module | Core Finding | Primary Artifacts |
|---|---|---|
| **1D Core** (`studies.py`, `transfer.py`) | Separated refinement confirms spatial order 2 and temporal orders 1 (FTCS) / 2 (CN, Rannacher). At $z = 2$, FTCS crosses stability while CN changes sign. At $r = 16$, CN sends a positive spike to $-0.652$ while $L^2$ energy still drops to 66.2%. On the square pulse, Rannacher reduces step-1 $L^\infty$ PDE error 8.3× ($0.2736 \to 0.0330$). 1D spectral startup controller passes **81/81** held-out cases. | [convergence.png](results/convergence.png) · [stability.png](results/stability.png) · [positivity.png](results/positivity.png) · [pulse.png](results/pulse.png) · [transfer.png](results/transfer.png) |
| **Trajectory, Plateau & Course Benchmarks** (`trajectory_spacetime.py`) | Exposes step-2 overshoot counterexample (`Sine k=8`, step 1 passes $0.00202$, step 2 misses at $0.01162$). Upgrading to a minimum-work all-outputs planner (over first-interval startup + uniform subsequent CN substeps) raises pass rate from **38/48** (594 solves) to **48/48** (688 solves). Space–time decomposition proves temporal refinement stalls at the spatial floor ($2.03\times 10^{-4}$ at $M=128$). Automated regression matches **Tutorial 10 Experiments B & C** to $< 10^{-3}$ relative error. | [trajectory.png](results/trajectory.png) · [space_time.png](results/space_time.png) · [tutorial_benchmarks.csv](results/tutorial_benchmarks.csv) |
| **Extension B: Heat Flux & $H^1$ Regime Atlas** (`flux_study.py`) | Demonstrates the Giles–Carter derivative trap: on the Tent profile, step-1 CN temperature $L^\infty$ error is only $0.0165$, yet staggered heat-flux $L^\infty$ error reaches $1.445$ (and $35.04$ on the Square pulse). `Rannacher4q` (`RT1/4`) cuts flux error by 19.8×–37.1× and beats both `RT1/2` and `RT2/2` at step 2. Across 81 tests, **44/81** $L^2$-controlled plans violate the matching relative $H^1$ flux target, while exact Parseval $H^1$ control passes **81/81**. | [flux_diagnostics.png](results/flux_diagnostics.png) · [flux_regime.png](results/flux_regime.png) |
| **Extension A: 2D ADI Splitting & Scaling** (`heat2d.py`) | Proves 2D Peaceman–Rachford ADI has modal gain $\frac{1-z_x/2}{1+z_x/2}\frac{1-z_y/2}{1+z_y/2}$, which flips axial modes ($z_x \gg 2, z_y \ll 2$) negative while **freezing diagonal corner checkerboards ($z_x, z_y \gg 2$) toward $+1$**. Factored Rannacher-ADI guarantees non-negativity across the damped startup interval (M-matrix factors) and suppresses both edge and corner high frequencies. 2D DST-I control passes **54/54** held-out tests and achieves **>20× wall-clock speedup** over 2D sparse-LU CN at $M = 128$ (16,129 unknowns, matched first-step $L^2 \le 0.01$ timed over 8 steps). | [corner_mode_2d.png](results/corner_mode_2d.png) · [plate_2d.png](results/plate_2d.png) · [cost_2d.png](results/cost_2d.png) · [plate_2d.gif](results/plate_2d.gif) |

## Repository Structure & Teammate Integration Hooks

```text
mth321_project3_team17/
├── run_all.py                 # Canonical single-command entry point (calls reproduce.py)
├── reproduce.py               # Runs tests, all 1D/2D studies, plots, animations, readout
├── demo.html                  # Offline single-file interactive 1D/2D browser lab
├── requirements.txt           # Pinned Python 3.12 dependencies
├── experiments/
│   ├── heat.py                # 1D solvers (FTCS, CN, Rannacher RT1/2, RT1/4, RT2/2) + flux/curvature
│   ├── heat_baseline.py       # Standalone standard-library FTCS reference check
│   ├── startup_control.py     # DST-I spectral selectors (L2, H1/H2, all-outputs trajectory)
│   ├── studies.py             # Core 1D convergence, stability, 2-mode startup, baseline cost
│   ├── transfer.py            # 1D 81-case transfer, pulse, spike positivity, controller cost
│   ├── trajectory_spacetime.py# 48-case trajectory counterexample, space-time plateau, Tutorial 10 B/C
│   ├── flux_study.py          # Giles-Carter flux/curvature diagnostics, H1 transfer, regime atlas
│   ├── heat2d.py              # 2D ADI, Rannacher-ADI, sparse CN2D, 2D DST-I controller & scaling
│   ├── figures.py             # Publication-quality static plots and fixed-axis animations
│   └── readout.py             # Auto-generates English results/README.md from CSV tables
├── tests/
│   ├── test_heat.py           # 1D solver dense-matrix & boundary unit tests
│   ├── test_startup.py        # 1D spectral controller & pulse symmetry unit tests
│   └── test_extensions.py     # 1D flux/trajectory, Tutorial 10 B/C, and 2D ADI/CN2D unit tests
└── results/                   # Generated CSVs, NPZ snapshots, PNGs, GIFs, README.md, environment.json
```

**Scope limits:** The DST-I spectral controllers assume constant diffusivity ($\kappa = 1$), uniform rectangular grids, and homogeneous Dirichlet boundary conditions; variable coefficients $\kappa(x)$ or Robin/Neumann boundaries require matrix/energy stability analysis and non-Fourier error estimators.

**Teammate integration slots:** This repository serves as Team 17's verified numerical core. Independent scaffold cross-validation (e.g. Week 10–12 CORE checks and backward Euler baselines) and verified higher-order/general-BC operator comparisons from sibling branches can be attached cleanly alongside `experiments/` without altering the core solver interfaces or breaking `run_all.py`.

## Provenance

Motivated by the MTH321 Project 3 Brief, Problem Pack, Tutorial 10–13 guides, and M. B. Giles & R. Carter, *Convergence analysis of Crank–Nicolson and Rannacher time-marching* (Journal of Computational Finance, 2006). Code and experimental tooling on this branch were AI-assisted and independently cross-checked via dense small-grid matrices, `expm_multiply`, `eigh_tridiagonal`, exact analytical Fourier series, and published Tutorial 10 B/C benchmarks.
