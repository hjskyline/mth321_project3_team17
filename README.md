# MTH321 Project 3 — Team 17: 1D & 2D Heat-Equation IBVP

Unified, deterministic reproduction codebase for Team 17's MTH321 Project 3 report:
**"A Verified Numerical Study of 1D and 2D Heat-Equation Initial--Boundary Value Problems"**
(*Beyond Stability: Physical Fidelity, Spectral Startup Control, ADI Splitting, Variable Diffusivity, and Higher-Order Extensions*).

## Quick Start (One-Command Full Reproduction)

All numerical experiments are **100% deterministic** (analytic grids and profiles, zero random number generation). From the repository root:

```bash
python3 -m pip install -r requirements.txt
python3 run_all.py
```

Executing `python3 run_all.py` automatically:
1. Runs all unit test suites across the core 1D/2D solvers, independent CORE scaffold cross-validator, and higher-order ODE / $n$-D spatial operator modules;
2. Executes every numerical study (1D core, spectral $L^2$/$H^1$/trajectory control, 2D ADI splitting and $20.6\times$ scaling, variable diffusivity $\kappa(x) = 1 + \alpha x$, 6-solver MoL ODE benchmarks, and 2D 9-point isotropic Laplacian + Dirichlet/Neumann/Robin boundary tests);
3. Regenerates and collects **all 19 report figures** (`fig01_convergence_1d.png` through `fig19_laplacian_9pt.png`) into `figures/`;
4. Runs `verify_report_metrics.py` to independently verify all OLS log--log slopes $\pm$ SE and step-1 time-discrete evolution residuals.

## Repository Layout

| Path | Role & Contents |
| :--- | :--- |
| `run_all.py` | Master single-command entry point reproducing all tests, CSVs, and all 19 report figures into `figures/`. |
| `verify_report_metrics.py` | Independently recomputes OLS log--log convergence slopes $\pm$ SE and step-1 BE/CN evolution residuals from generated CSVs. |
| `figures/` | Consolidated output directory containing all 19 regenerated report figures (`fig01_*.png`--`fig19_*.png`). |
| `studies/core_1d_2d/` | Core 1D solvers (FTCS, BE, CN, Rannacher `RT1/2`/`RT1/4`), Tutorial 10 B/C regression, DST-I Parseval $L^2$/$H^1$/trajectory controllers, 2D Peaceman--Rachford ADI + factored Rannacher startup, 20 unit tests, and offline interactive `demo.html`. |
| `studies/core_crosscheck/` | Independent dual-code verification against the official course CORE heat scaffolds (max diff $2.21\times 10^{-14}$) and Week 10--12 checks. |
| `studies/variable_kappa/` | Conservative variable-diffusivity extension $u_t = (\kappa(x) u_x)_x$ with $\kappa(x)=1+\alpha x$, exact tridiagonal spectral limits, asymmetric physics, and matched-accuracy speedups ($47\times$--$82\times$). |
| `studies/higher_order_ops/` | Unified fixed-step MoL ODE solver mixin (`RK3`, `Radau IIA`, `BDF2`), Kronecker $n$-D `BoxDomain` spatial operator module with ghost-point BCs, unit tests, and `generate_extension_figures.py` (regenerating `fig17`--`fig19`). |
| `presentation_scripts/` | Helper `make_crops.py` for generating focused Beamer slide crops from regenerated study figures. |

## Report Figure Mapping (`figures/`)

| Report Figure | Regenerated File | Source Script |
| :--- | :--- | :--- |
| Figures 4.1--4.11 | `fig01_convergence_1d.png` .. `fig13_cost_2d.png` | `studies/core_1d_2d/run_all.py` |
| Figures 4.12--4.14 | `fig14_varkappa_stab_conv.png` .. `fig16_varkappa_cost.png` | `studies/variable_kappa/run_all.py` |
| Figures 4.15--4.16 | `fig17_ode_stab_conv.png` .. `fig19_laplacian_9pt.png` | `studies/higher_order_ops/generate_extension_figures.py` |

## Tested Reference Environment

- Python `3.12.16`, NumPy `2.3.5`, SciPy `1.18.1`, Matplotlib `3.11.2`, pandas, Pillow `13.0.0` (macOS arm64; cross-verified on Python `3.11.9`).
