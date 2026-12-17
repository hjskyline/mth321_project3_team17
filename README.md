# MTH321 Project 3 — Team 17: 1D & 2D Heat-Equation IBVP

Unified reproduction codebase for Team 17's MTH321 Project 3 report:
**"A Verified Numerical Study of 1D and 2D Heat-Equation Initial--Boundary Value Problems"**
(*Beyond Stability: Physical Fidelity, Spectral Startup Control, ADI Splitting, Variable Diffusivity, and Higher-Order Extensions*).

## Quick Start (One-Command Full Reproduction)

Grids, profiles and parameter sweeps are specified analytically. Timings depend on hardware. From the repository root, run the following commands to refresh the experimental outputs, including timed CSVs and figures.

```bash
python3 -m pip install -r requirements.txt
python3 run_all.py
```

Executing `python3 run_all.py` automatically:
1. Runs **36 unit tests** (20 + 7 + 9) across the core 1D/2D solvers, independent CORE scaffold cross-validator, and higher-order ODE / $n$-D spatial operator modules;
2. Executes every numerical study (1D core, spectral $L^2$/$H^1$/trajectory control, 2D ADI splitting and $20.6\times$ scaling, variable diffusivity $\kappa(x) = 1 + \alpha x$, 6-solver MoL ODE benchmarks, and 2D 9-point isotropic Laplacian + Dirichlet/Neumann/Robin boundary tests);
3. Regenerates and collects **19 experimental figures** (`fig01_convergence_1d.png` through `fig19_laplacian_9pt.png`) into `figures/` and copies the static Figure B.1 schematic `fig20_laplacian_19pt.png` verbatim from `studies/higher_order_ops/assets/`;
4. Runs `verify_report_metrics.py` to check OLS orders (reported with standard errors), standalone Thomas BE/CN residuals and controller pass counts. Any failed check raises `AssertionError`.

## Repository Layout

| Path | Role & Contents |
| :--- | :--- |
| `run_all.py` | Master single-command entry point reproducing 36 tests, study CSVs and 19 experimental figures, plus the static schematic. |
| `verify_report_metrics.py` | Checks 1D, 2D and variable-diffusivity convergence from CSVs, independently runs the CORE BE sweep and Thomas residual checks, and verifies transfer, trajectory and flux counts. |
| `figures/` | Consolidated output directory containing 19 regenerated figures (`fig01` through `fig19`) and the archived 3D schematic (`fig20`). |
| `studies/core_1d_2d/` | Core 1D solvers (FTCS, BE, CN, Rannacher `RT1/2`/`RT1/4`), Tutorial 10 B/C regression, DST-I Parseval $L^2$/$H^1$/trajectory controllers, 2D Peaceman--Rachford ADI + factored Rannacher startup, 20 unit tests, and offline interactive `demo.html`. |
| `studies/core_crosscheck/` | Independent dual-code verification against the official course CORE heat scaffolds (max diff $2.21\times 10^{-14}$) and Week 10--12 checks. |
| `studies/variable_kappa/` | Conservative variable-diffusivity extension $u_t = (\kappa(x) u_x)_x$ with $\kappa(x)=1+\alpha x$, exact tridiagonal spectral limits, asymmetric physics, and matched-accuracy speedups ($47\times$--$82\times$). |
| `studies/higher_order_ops/` | Unified fixed-step MoL ODE solver mixin (`RK3`, `Radau IIA`, `BDF2`), Kronecker $n$-D `BoxDomain` spatial operator module with ghost-point BCs, unit tests, and `generate_extension_figures.py` (regenerating `fig17`--`fig19`). |
| `presentation_scripts/` | Helper `make_crops.py` for generating focused Beamer slide crops from regenerated study figures. |

## Report Figure Mapping (`figures/`)

| Report Figure | File | Source |
| :--- | :--- | :--- |
| Figures 4.1--4.11 | `fig01_convergence_1d.png` .. `fig13_cost_2d.png` | `studies/core_1d_2d/run_all.py` |
| Figures 4.12--4.14 | `fig14_varkappa_stab_conv.png` .. `fig16_varkappa_cost.png` | `studies/variable_kappa/run_all.py` |
| Figures 4.15--4.16 | `fig17_ode_stab_conv.png` .. `fig19_laplacian_9pt.png` | `studies/higher_order_ops/generate_extension_figures.py` |
| Figure B.1 | `fig20_laplacian_19pt.png` | Static 19-point 3D stencil schematic copied from `studies/higher_order_ops/assets/` |

## Verification without regenerating experimental outputs

From the repository root, run the three test suites and the metrics checker against existing results.

```bash
(cd studies/core_1d_2d && python3 -m unittest discover -s tests -v)       # 20
(cd studies/core_crosscheck && python3 -m unittest discover -s tests -v) # 7
(cd studies/higher_order_ops && python3 -m unittest discover -s tests -v) # 9
python3 verify_report_metrics.py
```

The external CORE comparison is separate from the master runner. Replace `<core_dir>` in `cd studies/core_crosscheck && python3 -m heat_project.core_validation <core_dir>` with the directory containing `heat_equation_skeleton.py`, `heat_equation_reference.py`, `hyperbolic_skeleton.py`, `hyperbolic_reference.py` and `convergence_tools.py`. No `PYTHONPATH` setting is needed. For the course folder layout, run

```bash
(cd studies/core_crosscheck && python3 -m heat_project.core_validation ../../../03_Scaffolding)
```

## Tested Reference Environment

- `requirements.txt` specifies NumPy >= 2.0 for `np.trapezoid` in the extension figure script. The local verification environment uses NumPy `2.5.4`.

- Python `3.12.16`, NumPy `2.3.5`, SciPy `1.18.1`, Matplotlib `3.11.2`, pandas, Pillow `13.0.0` (macOS arm64; cross-verified on Python `3.11.9` with NumPy `2.4.6`).
