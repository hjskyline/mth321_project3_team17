# MTH321 Project 3 · Topic 1

Independent implementation and verification of FTCS, backward Euler,
Crank–Nicolson (CN), and Rannacher-started CN for the one-dimensional heat
equation. The Week 11 leapfrog exercise is included as a separate wave study.

## Run from a fresh checkout

Use Python 3.11 or later. In a virtual environment, install the dependencies and
run the complete check from the repository root.

```sh
python -m pip install -r requirements.txt
python run_all.py
```

The runner executes the unit tests and experiment assertions, then writes nine
CSV tables and `experiment_summary.png` to `results/`. Use `--output DIRECTORY`
to choose another destination. The grids and initial data are deterministic.
Wall-clock timing columns vary between runs.
The reference run used Python 3.11.9, NumPy 2.4.6, SciPy 1.17.1 and
Matplotlib 3.11.1.

## Problem definition and analysis pathway

- Solve \(u_t=\kappa u_{xx}\) for \(0<x<1\), with zero Dirichlet endpoints.
  The experiments use \(\kappa=1\), \(M\) uniform intervals, and
  \(h=1/M\). The state stores only the interior nodes \(j=1,\ldots,M-1\).
  The endpoint contributions in the first and last Laplacian rows are exactly
  zero. The integrator shortens the last time interval when needed.
- The smooth baseline uses \(u_0(x)=\sin(\pi x)\), with continuous solution
  \(e^{-\kappa\pi^2t}\sin(\pi x)\). A square pulse and a one-node spike stress
  early-time fidelity. The grid spike's width depends on the mesh.
- The constant coefficient, uniform grid and homogeneous Dirichlet conditions
  give a real symmetric centered-difference matrix with a discrete sine basis.
  For mode \(k\), set \(z=4\kappa\Delta t\sin^2(k\pi/(2M))/h^2\). The
  one-step gains are \(1-z\) for FTCS, \(1/(1+z)\) for backward Euler and
  \((1-z/2)/(1+z/2)\) for CN. Two backward Euler half-steps replace the first
  CN interval in the Rannacher variant, with gain \((1+z/2)^{-2}\).
- The highest-mode condition \(z\le2\) gives the exact finite-grid FTCS
  limit. The bound \(r=\kappa\Delta t/h^2\le 1/2\) works across all meshes.
  CN is contractive in discrete \(L^2\) and reverses the sign of modes with
  \(z>2\). The experiment measures signed amplitudes and records extrema.
- Discrete \(L^2\) means \((h\sum_j|e_j|^2)^{1/2}\), and \(L^\infty\) is the
  maximum nodal magnitude. The implicit systems use sparse direct LU with no
  iterative stopping tolerance. The unit tests cross-check small-grid matrix
  rows, shortened steps, and the grid oracle against independent dense forms.

## Experiments and results

| Output in `results/` | Design and verified outcome |
| --- | --- |
| `week10_baseline.csv` | Sine baseline on 127 interior nodes at \(T=0.05,0.1,0.2\). All three methods satisfy the centre tolerance \(5\times10^{-4}\) and full-field \(L^\infty<10^{-3}\). At \(T=0.1\) the midpoints are 0.3727, 0.3729 and 0.3727 for FTCS, backward Euler and CN. |
| `ftcs_cn_stability.csv` | Track modes 1 and 63 on 64 intervals below, at and above the highest-mode stability boundary. The signed amplitudes agree with powers of the discrete gains. |
| `week11_cn_clinic.csv` | Compare sine and pulse data for \(r=0.5,5\) on 99 interior nodes at the same final time, \(T=0.004\). Record min/max, norm, centre value and the pulse's signed highest-mode projection. At \(r=5\), the Rannacher/CN ratio of first-step absolute highest-mode amplitudes is 0.01011, below the 0.02 threshold. |
| `week11_wave_startup.csv` | Taylor and copy start-ups at fixed \(h=1/64\), compared with the same-grid wave reference. Midpoints 0.9877 and 0.9892, with temporal orders approximately 2 and 1. For Taylor start-up the measured modal frequency also gives the phase drift in radians over one continuum period. Separately, the CORE driver checks the non-divisible endpoint \(T=0.05,\Delta t=0.006\). |
| `week12_maximum_principle.csv` | All FTCS nodes and times must stay within \([0,1]\) to tolerance \(10^{-12}\). Sine and spike pass at \(r=0.49\). At \(r=0.51\) the sine still passes, and the spike violates the bound at step 1 and reaches approximately −0.239. The unstable step-size override is used only in diagnostic runs. |
| `separated_errors.csv`, `loglog_fits.csv` | Spatial fit uses exact grid evolution versus the exact PDE with no time integration on 16, 32, 64 and 128 intervals. Temporal fit fixes 32 intervals and \(T=0.05\), doubles the number of steps from 128 to 1024, and uses the exact grid evolution. Four-level log–log \(L^2\) slopes are 1.99960 in space and 0.99364, 1.00609, 1.99998, 2.00008 in time for FTCS, backward Euler, CN and the Rannacher variant. |
| `cost_trials.csv`, `matched_accuracy.csv` | Compare FTCS and CN at fixed \(M=128\) and \(T=1/32\) on the same smooth mode mixture. Use the final-time \(L^\infty\) error against the exact grid solution so both methods face the same temporal-error target. Select the smallest tested step count that passes each target. Time five runs after one warm-up, including matrix setup and time integration. |

At the \(10^{-5}\) cost target, FTCS used 4096 steps and CN used 32. In one
local run the median times were 10.675 ms and 0.463 ms respectively. Their
measured errors were \(9.183\times10^{-6}\) and \(5.083\times10^{-6}\).
The timings apply to these implementations, this environment and the tested
grid, and depend on the machine and workload.

## Validate against the official CORE materials

Download `heat_equation_skeleton.py`, `heat_equation_reference.py`,
`hyperbolic_skeleton.py`, `hyperbolic_reference.py`, and `convergence_tools.py`
from the `03_Scaffolding` section of the [CORE Project 3 folder](https://core.xjtlu.edu.cn/mod/folder/view.php?id=58841).
Keep the downloads separate from this repository. Run:

```sh
python -m heat_project.core_validation /path/to/core/downloads
```

If the browser appended `(1)` to the heat scaffold, supply
`--heat-scaffold '/path/to/heat_equation_skeleton (1).py'`. The check runs the
original heat and wave driver blocks with this project's solvers, compares the
full fields against the separate official reference files, and checks the
refinement tables with CORE's `pairwise_orders`. The heat and wave drivers
passed with maximum reference differences of `2.209e-14` (nine heat cases)
and `2.220e-16` (four wave cases). All ten observed-order groups passed.

The measured start-up suppression refers to one mode on the stated grid.
The fitted orders refer to smooth data. The methods and checks here assume a
constant coefficient and homogeneous Dirichlet boundaries. Code and numerical
verification were AI-assisted, and the reproducible commands and checks above
record the evidence for the reported claims.
