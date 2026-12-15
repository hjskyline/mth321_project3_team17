# Variable-Coefficient Heat Equation

## 1. Mathematical Model

The original heat equation assumes a constant diffusion coefficient. In this extension, the diffusion coefficient is allowed to vary with the spatial position.

The governing equation is:

$$
u_t=\frac{\partial}{\partial x}
\left(\kappa(x)\frac{\partial u}{\partial x}\right),
\quad 0<x<1.
$$

The diffusion coefficient is defined as:

$$
\kappa(x)=1+\alpha x,\qquad \alpha\geq0.
$$

The boundary conditions are:

$$
u(0,t)=u(1,t)=0.
$$

The initial condition is:

$$
u(x,0)=u_0(x).
$$

When $\alpha=0$, the equation reduces to the standard heat equation used in the main project.

## 2. Spatial Discretisation

The spatial domain is divided into $N+1$ equal intervals, where $N$ is the number of interior nodes.

$$
h=\frac{1}{N+1},\qquad x_j=jh.
$$

The spatial derivative is approximated using a conservative flux form:

$$
(\kappa u_x)_x
\approx
\frac{1}{h}
\left[
(\kappa u_x)_{j+1/2}
-
(\kappa u_x)_{j-1/2}
\right].
$$

The flux-related terms at the midpoints are approximated by:

$$
(\kappa u_x)_{j+1/2}
\approx
\kappa_{j+1/2}
\frac{U_{j+1}-U_j}{h},
$$

$$
(\kappa u_x)_{j-1/2}
\approx
\kappa_{j-1/2}
\frac{U_j-U_{j-1}}{h}.
$$

Substituting these expressions gives:

$$
\frac{dU_j}{dt}
=
\frac{
\kappa_{j+1/2}(U_{j+1}-U_j)
-
\kappa_{j-1/2}(U_j-U_{j-1})
}{h^2}.
$$

The midpoint coefficients are calculated from:

$$
\kappa_{j+1/2}
=1+\alpha(x_j+h/2),
$$

$$
\kappa_{j-1/2}
=1+\alpha(x_j-h/2).
$$

## 3. Matrix Form

The spatially discretised equation can be written as:

$$
\frac{d\mathbf U}{dt}=L_h\mathbf U.
$$

The entries of the spatial matrix are:

$$
(L_h)_{j,j}
=
-\frac{\kappa_{j-1/2}+\kappa_{j+1/2}}{h^2},
$$

$$
(L_h)_{j,j-1}
=
\frac{\kappa_{j-1/2}}{h^2},
$$

$$
(L_h)_{j,j+1}
=
\frac{\kappa_{j+1/2}}{h^2}.
$$

Only the interior nodes are included in the matrix because both boundary values are zero. The resulting matrix is symmetric and tridiagonal.

## 4. Constant-Coefficient Verification

When $\alpha=0$, all midpoint coefficients are equal to one. The spatial discretisation becomes:

$$
\frac{dU_j}{dt}
=
\frac{U_{j-1}-2U_j+U_{j+1}}{h^2}.
$$

This is the standard central difference approximation for the heat equation.

A small matrix test is used to check whether the variable-coefficient implementation reduces to the original constant-coefficient operator.



## 5. FTCS Method

After spatial discretisation, the heat equation can be
written as a system of ordinary differential equations:

$$
\frac{d\mathbf U}{dt}=L_h\mathbf U.
$$

The FTCS method uses the forward difference approximation
for the time derivative:

$$
\frac{\mathbf U^{n+1}-\mathbf U^n}{\Delta t}
=L_h\mathbf U^n.
$$

Rearranging the equation gives:

$$
\mathbf U^{n+1}
=\mathbf U^n+\Delta t L_h\mathbf U^n.
$$

For the equation with a source term, the update becomes:

$$
\mathbf U^{n+1}
=\mathbf U^n+\Delta t
(L_h\mathbf U^n+\mathbf f^n).
$$

The method is explicit because the solution at the next
time level only depends on the values at the current
time level.

The FTCS method is first-order accurate in time. The
spatial discretisation is second-order accurate for
sufficiently smooth solutions and coefficients.

A sufficient stability condition for the variable
diffusion coefficient is:

$$
\Delta t\leq\frac{h^2}{2\kappa_{\max}}.
$$

Since $\kappa(x)=1+\alpha x$ and $\alpha\geq0$,

$$
\kappa_{\max}=1+\alpha.
$$

The time step is therefore restricted by:

$$
\Delta t\leq\frac{h^2}{2(1+\alpha)}.
$$

The exact finite-grid stability limit will be investigated
later using the eigenvalues of the spatial matrix.




## 6. Crank-Nicolson Method

The Crank-Nicolson (CN) method uses the average of the
spatial terms at the current and next time levels.

After spatial discretisation, the method can be written as:

$$
\frac{\mathbf U^{n+1}-\mathbf U^n}{\Delta t}
=
\frac{1}{2}
L_h(\mathbf U^n+\mathbf U^{n+1}).
$$

Rearranging the equation gives:

$$
\left(I-\frac{\Delta t}{2}L_h\right)\mathbf U^{n+1}
=
\left(I+\frac{\Delta t}{2}L_h\right)\mathbf U^n.
$$

Two matrices are defined as:

$$
A=I-\frac{\Delta t}{2}L_h,
$$

$$
B=I+\frac{\Delta t}{2}L_h.
$$

The resulting linear system is:

$$
A\mathbf U^{n+1}=B\mathbf U^n.
$$

For the equation with a source term, the update becomes:

$$
A\mathbf U^{n+1}
=
B\mathbf U^n+
\frac{\Delta t}{2}
(\mathbf f^n+\mathbf f^{n+1}).
$$

Unlike FTCS, CN is an implicit method because the
unknown values at the next time level are included
in the equation.

The method is second-order accurate in time and space
for sufficiently smooth solutions and coefficients.

The spatial matrix is symmetric and negative definite.
For this problem, CN is unconditionally stable in the
discrete L2 norm. However, a large time step may still
lead to poor accuracy or numerical oscillations.

Since matrix A remains unchanged when the time step
is fixed, it is factorised once using sparse LU
decomposition. The same factorisation is used
throughout the simulation to reduce computational cost.



## 7. Manufactured Solution

For the constant-coefficient heat equation, the exact
solution with the given initial condition is

$$
u(x,t)=e^{-\pi^2t}\sin(\pi x).
$$

However, this solution is no longer valid when the
diffusion coefficient varies with position.

The method of manufactured solutions is used to verify
the variable-coefficient solver. A known solution is
first selected:

$$
u(x,t)=e^{-t}\sin(\pi x).
$$

This function satisfies the zero boundary conditions
and the initial condition.

A source term is added to the original equation:

$$
u_t=(\kappa(x)u_x)_x+f(x,t).
$$

Rearranging the equation gives:

$$
f(x,t)=u_t-(\kappa(x)u_x)_x.
$$

The derivatives of the manufactured solution are

$$
u_t=-e^{-t}\sin(\pi x),
$$

$$
u_x=\pi e^{-t}\cos(\pi x),
$$

$$
u_{xx}=-\pi^2e^{-t}\sin(\pi x).
$$

Since the diffusion coefficient is

$$
\kappa(x)=1+\alpha x,
$$

its derivative is

$$
\kappa'(x)=\alpha.
$$

Using the product rule,

$$
(\kappa(x)u_x)_x
=\kappa'(x)u_x+\kappa(x)u_{xx}.
$$

Substituting the derivatives gives the source term:

$$
f(x,t)=e^{-t}
\left[
((1+\alpha x)\pi^2-1)\sin(\pi x)
-\alpha\pi\cos(\pi x)
\right].
$$

The manufactured solution provides a reference for
checking the numerical results from FTCS and CN.

The source term is only introduced for verification.
The following physical experiments use the original
homogeneous heat equation without a source term.




## 8. Error Metrics

The discrete L2 error and maximum absolute error
are used to measure the difference between the
numerical solution and the reference solution.

The discrete L2 error is defined as

$$
E_2=
\sqrt{
h\sum_{j=1}^{N}
|U_j-u(x_j,T)|^2
}.
$$

The maximum absolute error is defined as

$$
E_\infty=
\max_j|U_j-u(x_j,T)|.
$$

The L2 error measures the overall difference
between the two solutions, while the maximum error
measures the largest difference at a single node.

The observed convergence order is calculated by

$$
p=
\frac{\log(E_1/E_2)}
{\log(s_1/s_2)},
$$

where $s$ represents either the spatial step size
or the time step size.



## 9. Effect of Variable Diffusivity

The diffusion coefficient is defined as

$$
\kappa(x)=1+\alpha x.
$$

Four values of $\alpha$ are considered:

$$
\alpha=0,1,2,4.
$$

The initial condition, boundary conditions, spatial
grid and time step remain unchanged. No source term
is added in this experiment.

The CN method is used to study how different diffusion
coefficients affect the temperature distribution.

### 9.1 Maximum Temperature

The maximum temperature at each time is defined as

$$
U_{\max}(t)=\max_j U_j(t).
$$

This quantity is used to compare the temperature decay
under different diffusion coefficients.

### 9.2 Peak Position

The position of the maximum temperature is given by

$$
x_{\max}(t)=x_{j^*},
\qquad
j^*=\arg\max_j U_j(t).
$$

For the constant-coefficient case, the temperature
distribution remains symmetric. When the diffusion
coefficient varies with position, the peak position
may move away from the centre.

### 9.3 Temperature Norm

The discrete L2 norm is calculated as

$$
\|U(t)\|_{2,h}
=
\sqrt{h\sum_{j=1}^{N}U_j(t)^2}.
$$

It measures the overall magnitude of the temperature
distribution.

### 9.4 Temperature Asymmetry

The asymmetry of the temperature distribution is
measured by

$$
A(t)=\max_j
|U_j(t)-U_{N+1-j}(t)|.
$$

A symmetric temperature distribution gives an
asymmetry value of zero.

### 9.5 Grid Refinement Check

A refinement test is carried out for alpha = 4.
The numerical solution on the original grid is
compared with a solution obtained using a finer grid
and a smaller time step.

The comparison is used to check the numerical
sensitivity of the temperature profiles.

### Grid Refinement Check

A refinement test was carried out for $\alpha=4$
at $T=0.1$. The number of interior nodes was increased
from 199 to 399, while the time step was reduced from
0.0001 to 0.00005.

The maximum difference between the two numerical
solutions was approximately $2\times10^{-6}$.
The small difference suggests that the original
grid and time step are sufficiently fine for the
temperature analysis in this test case.

However, since both the spatial and temporal step
sizes were reduced, this test does not establish
the individual convergence orders.



## 10. Stability Analysis

### 10.1 Properties of the Spatial Operator

The spatial operator is a real symmetric
tridiagonal matrix.

For any non-zero vector $\mathbf v$, with
$v_0=v_{N+1}=0$, the following identity holds:

$$
\mathbf v^T L_h\mathbf v
=
-\frac{1}{h^2}
\sum_{j=0}^{N}
\kappa_{j+1/2}(v_{j+1}-v_j)^2.
$$

Since the diffusion coefficients are positive,
the spatial matrix is negative definite.

All eigenvalues of the matrix are therefore real
and negative.

### 10.2 FTCS Stability

The FTCS method can be written as

$$
\mathbf U^{n+1}
=
(I+\Delta t L_h)\mathbf U^n.
$$

Let $\mathbf v$ be an eigenvector of $L_h$ with
eigenvalue $\lambda$:

$$
L_h\mathbf v=\lambda\mathbf v.
$$

The amplification factor is

$$
G_{\mathrm{FTCS}}=1+\Delta t\lambda.
$$

For stability, the magnitude of the amplification
factor must not exceed one:

$$
|1+\Delta t\lambda|\leq1.
$$

Since all eigenvalues are negative, the stability
condition becomes

$$
\Delta t\leq\frac{2}{|\lambda|}.
$$

The condition must hold for every eigenvalue.
The exact finite-grid stability limit is therefore

$$
\Delta t_{\mathrm{critical}}
=
\frac{2}{|\lambda_{\min}(L_h)|}.
$$

A sufficient stability condition is also given by

$$
\Delta t_{\mathrm{sufficient}}
=
\frac{h^2}{2(1+\alpha)}.
$$

The sufficient condition guarantees non-negative
FTCS update weights, while the spectral condition
gives the exact stability limit on a fixed grid.

### 10.3 Crank-Nicolson Stability

For the CN method, the amplification factor is

$$
G_{\mathrm{CN}}
=
\frac{1+\Delta t\lambda/2}
{1-\Delta t\lambda/2}.
$$

Let

$$
z=-\Delta t\lambda.
$$

Since $\lambda$ is negative, $z$ is positive.

The amplification factor becomes

$$
G_{\mathrm{CN}}
=
\frac{1-z/2}{1+z/2}.
$$

Its magnitude is smaller than one for any positive
time step. CN is therefore unconditionally stable
in the discrete L2 norm for this problem.

However, the amplification factor becomes negative
when $z>2$. This may cause alternating signs in the
numerical modes even though the method is stable.

### 10.4 Numerical Stability Test

The eigenvector associated with the most negative
eigenvalue is selected as the initial condition.

Three time steps are tested:

$$
\Delta t=0.9\Delta t_{\mathrm{critical}},
$$

$$
\Delta t=\Delta t_{\mathrm{critical}},
$$

$$
\Delta t=1.1\Delta t_{\mathrm{critical}}.
$$

The numerical modal amplitude is calculated using

$$
a_n=
\frac{\mathbf v^T\mathbf U^n}
{\mathbf v^T\mathbf v}.
$$

The numerical amplitude is compared with the
theoretical prediction obtained from the
amplification factor.

For FTCS, the expected behaviour is decay below
the stability limit, constant absolute amplitude
at the limit and growth above the limit.

CN is expected to remain stable in all three cases.



## 11. Convergence Analysis

The spatial and temporal errors are investigated
separately to examine the accuracy of the numerical
methods.

For sufficiently smooth solutions and diffusion
coefficients, the expected error of FTCS is

$$
E_{\mathrm{FTCS}}=O(h^2+\Delta t).
$$

For the Crank-Nicolson method, the expected error is

$$
E_{\mathrm{CN}}=O(h^2+\Delta t^2).
$$

### 11.1 Spatial Convergence

The diffusion coefficient is fixed as

$$
\kappa(x)=1+x.
$$

The manufactured solution is used as the reference:

$$
u(x,t)=e^{-t}\sin(\pi x).
$$

Four spatial grids are considered, with 19, 39,
79 and 159 interior nodes.

The time step is selected according to

$$
\Delta t=0.1h^3.
$$

This choice reduces the influence of the temporal
error as the spatial grid is refined.

An additional test is performed on the finest grid
by reducing the time step by half. The difference
between the two numerical solutions is used to
check the influence of the remaining temporal error.

Both FTCS and CN are expected to show second-order
spatial convergence.

### 11.2 Temporal Convergence

For the temporal convergence test, the spatial
grid is kept unchanged.

After spatial discretisation, the homogeneous
heat equation becomes

$$
\frac{d\mathbf U}{dt}=L_h\mathbf U.
$$

The exact solution of the semidiscrete system is

$$
\mathbf U(t)=e^{tL_h}\mathbf U(0).
$$

The matrix exponential is used to calculate
the reference solution.

Since the spatial operator is the same for the
numerical and reference solutions, this comparison
measures the error introduced by time discretisation.

The time step is gradually reduced while the
spatial grid and final time remain unchanged.

FTCS is expected to show first-order temporal
convergence, while CN is expected to show
second-order temporal convergence.

### 11.3 Observed Convergence Order

Assume the numerical error approximately satisfies

$$
E=Cs^p,
$$

where $s$ represents either the spatial step size
or the time step size.

The observed convergence order is calculated as

$$
p=
\frac{\log(E_1/E_2)}
{\log(s_1/s_2)}.
$$

When the step size is reduced by half, this becomes

$$
p=\frac{\log(E_1/E_2)}{\log 2}.
$$

The observed orders are compared with the theoretical
orders to evaluate the accuracy of both methods.




## 12. Computational Cost Analysis

### 12.1 Computational Complexity

The FTCS method updates the solution using

$$
\mathbf U^{n+1}
=
\mathbf U^n+\Delta tL_h\mathbf U^n.
$$

Since the spatial matrix is tridiagonal, the
computational cost of each time step is $O(N)$.

For $M$ time steps, the total computational cost
is approximately

$$
O(MN).
$$

The sufficient stability condition is

$$
\Delta t\leq\frac{h^2}{2(1+\alpha)}.
$$

For a fixed final time, a larger diffusion
coefficient requires more time steps when the
time step is selected according to this condition.

Since $h=1/(N+1)$, the computational complexity
under this step-size selection is

$$
O((1+\alpha)N^3).
$$

For CN, a linear system is solved at each time
step. The matrix is factorised once, and the
factorisation is reused during the simulation.

For the one-dimensional tridiagonal system,
the factorisation and each subsequent solve
have linear computational complexity.

Although CN has a higher cost per time step,
it can use larger time steps without violating
the spectral stability condition.

### 12.2 Runtime Comparison

Two experiments are used to compare the
computational efficiency of FTCS and CN.

The first experiment uses the same spatial grid
and time step for both methods.

The second experiment compares the methods
under the same temporal error target:

$$
E_{\mathrm{time}}\leq10^{-5}.
$$

The semidiscrete exact solution is used as the
reference to avoid the influence of spatial error.

The first acceptable time step is selected from
a predefined set of candidate time steps.

Each runtime measurement is repeated five times,
and the median runtime is recorded.

### 12.3 Speedup

The speedup of CN relative to FTCS is defined as

$$
S=\frac{t_{\mathrm{FTCS}}}{t_{\mathrm{CN}}}.
$$

A speedup greater than one indicates that CN
requires less computational time to reach the
selected error target.
