"""Verified trajectory, space-time refinement and tutorial experiments."""
from statistics import median
from time import perf_counter

import numpy as np
from scipy.linalg import eigh_tridiagonal

from .heat import amplitude, evolve, grid, l2, mode
from .startup_control import TrajectoryPlan, choose, choose_trajectory, simulate_trajectory
from .transfer import continuous_pulse, initial_data


def exact_grid_eigh(m, u, times):
    """Evolve the grid operator using independently computed eigenpairs."""
    eig, basis = eigh_tridiagonal(np.full(m - 1, -2.0*m*m), np.full(m - 2, 1.0*m*m))
    return (np.exp(np.outer(times, eig)) * (basis.T @ u)) @ basis.T


def _timed(run):
    """Warm up once, then time five complete runs and return the last result."""
    run()
    samples = []
    for _ in range(5):
        start = perf_counter()
        result = run()
        samples.append(1000 * (perf_counter() - start))
    return result, dict(median_ms=median(samples), min_ms=min(samples), max_ms=max(samples),
                        **{f"run_{i}_ms": ms for i, ms in enumerate(samples, 1)})


def _trajectory_case(u, dt, n, tol, policy):
    if policy == "First only":
        start = choose(u, dt, tol)
        plan = TrajectoryPlan(start.method, start.substeps, 1, start.solves + n - 1,
                              float("nan"))  # This policy predicts only the first output.
    else:
        plan = choose_trajectory(u, dt, n, tol, include_rt4q=False)
    return plan, simulate_trajectory(u, dt, n, plan)


def trajectory_study():
    cases, traces, timings = [], [], []
    inputs = []
    for m in (64, 128):
        for n in (4, 8, 16):
            dt = 1 / (64*n)
            for profile in ("Tent", "Square pulse", "Grid spike", "Sine k=8"):
                u = mode(m, 8) if profile == "Sine k=8" else initial_data(m, profile)
                ref = exact_grid_eigh(m, u, dt * np.arange(1, n + 1))
                for tol in (0.0025, 0.01):
                    inputs.append((u, dt, n, tol, profile, ref))
    for policy in ("First only", "All outputs"):
        def run():
            return [_trajectory_case(u, dt, n, tol, policy) for u, dt, n, tol, _, _ in inputs]

        results, timing = _timed(run)
        batch = []
        for (u, dt, n, tol, profile, ref), (plan, values) in zip(inputs, results):
            m = len(u) + 1
            errors = np.linalg.norm(values - ref, axis=1) / np.sqrt(m)
            peak = float(errors.max())
            passed = peak <= tol + 1e-12
            assert errors[0] <= tol + 1e-12
            if policy == "All outputs":
                assert abs(peak - plan.predicted_peak) <= 2e-12 and passed
            batch.append(dict(profile=profile, M=m, steps=n, dt=dt, tolerance=tol, policy=policy,
                              startup=plan.first_method, first_parts=plan.first_parts,
                              later_parts=plan.later_parts, solves=plan.total_solves,
                              first_error=errors[0], peak_error=peak, end_error=errors[-1],
                              peak_step=int(np.argmax(errors)) + 1, passed=passed))
            traces.extend(dict(profile=profile, M=m, steps=n, tolerance=tol, policy=policy,
                               step=j, t=j*dt, error=err) for j, err in enumerate(errors, 1))
        timings.append(dict(policy=policy, cases=len(batch), passed_cases=sum(r["passed"] for r in batch),
                            total_solves=sum(r["solves"] for r in batch), **timing))
        cases.extend(batch)
    return cases, traces, timings


def space_time_study():
    rows = []
    end = 1 / 1024
    for m in (32, 64, 128, 256):
        u, x = initial_data(m, "Square pulse"), grid(m)
        ref = exact_grid_eigh(m, u, [end])[0]
        exact = continuous_pulse(x, end, 256)
        np.testing.assert_allclose(exact, continuous_pulse(x, end, 512), atol=1e-13, rtol=0)
        space = l2(ref - exact)
        for n in (1, 2, 4, 8, 16, 32, 64, 128, 256):
            value = evolve(u, end/n, n, "Rannacher")[n]
            time, total = l2(value - ref), l2(value - exact)
            assert abs(space - time) - 1e-13 <= total <= space + time + 1e-13
            rows.append(dict(M=m, steps=n, T=end, dt=end/n, space_error=space,
                             time_error=time, total_error=total, solves=n + 1))
    return rows


def tutorial_benchmarks():
    rows = []

    def record(benchmark, method, metric, observed, reference):
        rows.append(dict(benchmark=benchmark, method=method, M=m, steps=n, T=end, r=r,
                         metric=metric, observed=observed, reference=reference,
                         rel_diff=abs((observed - reference) / reference)))

    m, n = 80, 200
    for r in (0.49, 0.51):
        dt = r / m**2
        end = n * dt
        states = evolve(mode(m, 79), dt, n, "FTCS", [1])
        factor = 1 - 4*r*np.cos(np.pi/(2*m))**2
        for j, metric in ((1, "First-step factor"), (n, "Final amplitude")):
            observed = amplitude(states[j], 79)
            assert abs(observed - factor**j) <= 1e-8
            record("Tutorial 10 B", "FTCS", metric, observed, factor**j)

    m, n, end = 160, 64, 0.1
    dt = end/n
    r = dt*m*m
    x = grid(m)
    u = ((0.2 <= x) & (x < 0.45)).astype(float)
    ref = exact_grid_eigh(m, u, [end])[0]
    for method, factor, error in (("CN", -0.9753, 0.006337), ("Rannacher", 0.0001524, 4.891e-6)):
        states = evolve(u, dt, n, method, [1])
        observed = amplitude(states[1], 159) / amplitude(u, 159)
        for metric, value, target in (("First-step factor", observed, factor),
                                      ("Final temporal L2 error", l2(states[n] - ref), error)):
            assert abs(value - target) <= 1e-3 * abs(target)
            record("Tutorial 10 C", method, metric, value, target)
    return rows
