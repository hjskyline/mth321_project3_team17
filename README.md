# MTH321 Project 3 · Team 17

## Extension: Heat Equation with Variable Diffusivity

**Research question:** How does spatially varying
diffusivity affect temperature distribution, numerical
stability, convergence and computational cost in
one-dimensional heat diffusion?

This study extends the constant-coefficient heat
equation to a variable-coefficient problem. FTCS
and Crank-Nicolson (CN) are implemented and compared
using a conservative spatial discretisation.

[Mathematical Derivations](theory.md) ·
[Temperature Profiles](results/diffusivity_profiles.png) ·
[Stability Limits](results/stability_limits.png) ·
[Convergence](results/convergence.png)


## Reproduce the Experiments

Install the required Python packages:

```sh
python3 -m pip install -r requirements.txt
```

Run all numerical tests and experiments:

```sh
python3 run_all.py
```

This runs the basic numerical tests, verification,
variable diffusivity, stability, convergence and
computational cost experiments.

All figures and CSV files are saved in the
`results/` folder.

The experiments use deterministic initial conditions.
Runtime measurements may vary between machines.

Individual experiments can also be run separately.
For example:

```sh
python3 stability.py
python3 convergence.py
```

The spatial convergence experiment may take longer
because a small time step is used to reduce the
influence of temporal error.

## Mathematical Model and Numerical Methods

The governing equation is

$$
u_t=(\kappa(x)u_x)_x,
\qquad 0<x<1.
$$

The diffusion coefficient is defined as

$$
\kappa(x)=1+\alpha x,
\qquad \alpha\geq0.
$$

The boundary and initial conditions are

$$
u(0,t)=u(1,t)=0,
$$

$$
u(x,0)=\sin(\pi x).
$$

Four values of the diffusivity parameter are
considered: $\alpha=0,1,2,4$.

When $\alpha=0$, the model reduces to the standard
constant-coefficient heat equation.

The spatial domain is divided into $N+1$ equal
intervals with $N$ interior nodes and

$$
h=\frac{1}{N+1}.
$$

A conservative finite difference scheme is used:

$$
(L_hU)_j=
\frac{
\kappa_{j+1/2}(U_{j+1}-U_j)
-\kappa_{j-1/2}(U_j-U_{j-1})
}{h^2}.
$$

The resulting spatial matrix is symmetric,
tridiagonal and negative definite.

The FTCS update is

$$
U^{n+1}=(I+\Delta tL_h)U^n.
$$

The Crank-Nicolson update is

$$
\left(I-\frac{\Delta t}{2}L_h\right)U^{n+1}
=
\left(I+\frac{\Delta t}{2}L_h\right)U^n.
$$

The exact finite-grid FTCS stability limit is

$$
\Delta t_{\mathrm{critical}}
=\frac{2}{|\lambda_{\min}(L_h)|}.
$$

A sufficient stability condition is

$$
\Delta t\leq\frac{h^2}{2(1+\alpha)}.
$$

CN is unconditionally stable in the discrete
$L^2$ norm for this problem, although large time
steps may still lead to numerical oscillations
or poor accuracy.

Detailed derivations are available in
[theory.md](theory.md).

### Implementation and Library Routines

- `scipy.sparse.diags`: constructs the spatial
  tridiagonal matrix.

- `scipy.sparse.linalg.splu`: performs sparse LU
  factorisation for CN. The factorisation is reused
  at each time step.

- `scipy.linalg.eigh_tridiagonal`: calculates
  eigenvalues and eigenvectors for stability analysis.

- `scipy.sparse.linalg.expm_multiply`: calculates
  the semidiscrete reference solution for temporal
  convergence and computational cost comparisons.

The FTCS and CN time-stepping formulas are
implemented directly.

## Experiments and Evidence

| Study | Experimental Design | Main Findings and Evidence |
|---|---|---|
| Verification | Compare FTCS and CN with the constant-coefficient exact solution and a variable-coefficient manufactured solution. | Maximum absolute errors are below $10^{-4}$. [Errors](results/verification_errors.csv) · [Plot](results/verification_errors.png) |
| Variable Diffusivity | Compare $\alpha=0,1,2,4$ on 199 interior nodes up to $T=0.2$. | Larger $\alpha$ produces faster temperature decay and a greater leftward peak shift in the tested cases. [Summary](results/diffusivity_summary.csv) · [Profiles](results/diffusivity_profiles.png) |
| Grid Refinement | Compare 199 and 399 interior nodes for $\alpha=4$ at $T=0.1$, with a smaller time step on the finer grid. | The two solutions have a small maximum difference. [CSV](results/diffusivity_refinement.csv) |
| Stability | Calculate the spectral stability limit and test the most negative eigenmode below, at and above the FTCS limit. | The spectral stability limit decreases as $\alpha$ increases. The numerical modal amplitudes agree with the theoretical predictions. [Limits](results/stability_limits.csv) · [Modes](results/stability_modes.png) |
| Spatial Convergence | Use 19, 39, 79 and 159 interior nodes with a manufactured solution and $\Delta t=0.1h^3$. | Both methods show second-order spatial convergence. [CSV](results/spatial_convergence.csv) |
| Temporal Convergence | Fix 19 interior nodes and compare four time steps against the semidiscrete exact solution. | FTCS shows first-order temporal convergence, while CN shows second-order convergence. [CSV](results/temporal_convergence.csv) · [Plot](results/convergence.png) |
| Computational Cost | Compare both methods using the same time step and the same temporal error target of $10^{-5}$. | Compare the time-step counts, median runtimes and speedup after the cost experiment is completed. |

## Main Findings

### Effect of Variable Diffusivity

The temperature distribution remains symmetric
when $\alpha=0$.

For positive values of $\alpha$, the peak moves
towards the left side of the domain, where the
diffusion coefficient is smaller.

At $T=0.2$, the observed peak positions are:

| Alpha | Peak Position | Leftward Shift |
|---:|---:|---:|
| 0 | 0.500 | 0.000 |
| 1 | 0.440 | 0.060 |
| 2 | 0.405 | 0.095 |
| 4 | 0.365 | 0.135 |

The maximum temperature and discrete $L^2$ norm
decrease faster for larger values of alpha in
the tested cases.

[Temperature Decay](results/temperature_decay.png) ·
[Peak Position and Asymmetry](results/temperature_asymmetry.png)

### Stability

The stability restriction of FTCS becomes more
strict as the diffusivity parameter increases.

The numerical experiments confirm decay below
the spectral stability limit, constant absolute
modal amplitude at the limit and growth above it.

CN remains stable in the tested modal experiments.

### Convergence

| Method | Spatial Order | Temporal Order |
|---|---:|---:|
| FTCS | approximately 2 | approximately 1 |
| CN | approximately 2 | approximately 2 |

The observed convergence orders agree with the
theoretical accuracy of both methods.

The spatial and temporal errors are investigated
separately to avoid the influence of spatial error
on the temporal convergence results.

[Convergence Summary](results/convergence_summary.csv) ·
[Time-step Refinement Check](results/spatial_time_check.csv)

## Repository Structure

```text
variable_heat/
├── README.md
├── theory.md
├── results_analysis.md
├── ai_log.md
├── requirements.txt
├── heat_solver.py
├── reference.py
├── metrics.py
├── verification.py
├── diffusivity.py
├── stability.py
├── convergence.py
├── cost.py
└── results/
```

- `heat_solver.py`: spatial operator, FTCS and CN.
- `reference.py`: exact and manufactured solutions.
- `metrics.py`: error and convergence calculations.
- `verification.py`: numerical verification.
- `diffusivity.py`: variable diffusivity experiments.
- `stability.py`: eigenvalue and modal stability tests.
- `convergence.py`: spatial and temporal refinement.
- `cost.py`: computational cost comparison.
- `results/`: numerical tables and figures.
- `theory.md`: detailed mathematical derivations.
- `results_analysis.md`: experimental results and discussion.
- `ai_log.md`: AI use and claim verification.

## Limitations

The current study is limited to a one-dimensional
heat equation with a smooth linear diffusion
coefficient and homogeneous Dirichlet boundaries.

The physical experiments use a smooth sine initial
condition. Discontinuous diffusion coefficients
and non-smooth initial conditions are not considered.

The computational cost comparison is limited to
the selected grid, error target and candidate
time steps. Runtime measurements depend on the
hardware and software environment.

## Provenance and Independent Checks

The study is motivated by the MTH321 Project 3
brief and the heat equation experiments in the
course materials.

ChatGPT was used to assist with mathematical
understanding, code implementation, experiment
design and debugging.

The numerical methods were checked through:

- Hand-calculated small-grid matrices.
- Constant-coefficient reduction tests.
- FTCS and CN one-step tests.
- Comparison with exact and manufactured solutions.
- Grid and time-step refinement.
- Comparison between theoretical and numerical
  modal amplitudes.

The mathematical derivations and AI-assisted
claims are documented separately for review.
