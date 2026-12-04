"""Experiment designs and numerical checks for Tutorials 10–12."""

from statistics import median
from time import perf_counter

import numpy as np

from .heat import (METHODS, amplification, discrete_exact, grid, l2, modal_rate,
                   sine_mode, solve)


WEEK10_INTERVALS = 128
WEEK10_FINAL_TIME = 0.1
WEEK10_STEPSIZES = {"ftcs": 0.4 / WEEK10_INTERVALS**2, "be": 1e-4, "cn": 1e-3}


def baseline():
    intervals = WEEK10_INTERVALS
    h = 1 / intervals
    initial = sine_mode(intervals)
    center = intervals // 2 - 1
    rows = []
    for method, dt in WEEK10_STEPSIZES.items():
        for final_time in (0.05, WEEK10_FINAL_TIME, 0.2):
            reference = np.exp(-np.pi**2 * final_time) * initial
            result = solve(initial, dt, final_time, method)
            error = result.final - reference
            linf = np.max(np.abs(error))
            passed = abs(error[center]) < 5e-4 and linf < 1e-3
            if not passed or result.times[-1] != final_time:
                raise AssertionError(f"{method} failed the sine check at T={final_time}")
            rows.append(dict(method=method, intervals=intervals, h=h, dt=dt, T=final_time,
                             midpoint=result.final[center], exact_midpoint=reference[center],
                             l2_error=l2(error), linf_error=linf, passed=bool(passed)))
    return rows


def project(values, basis):
    return np.dot(values, basis) / np.dot(basis, basis)


def stability():
    """Compare low and high modes across the FTCS stability boundary."""
    intervals = 64
    h = 1 / intervals
    highest = intervals - 1
    critical = 2 / (h**2 * modal_rate(intervals, highest))
    rows = []
    for method in ("ftcs", "cn"):
        for mode in (1, highest):
            initial = sine_mode(intervals, mode)
            rate = modal_rate(intervals, mode)
            for r in (0.49, 0.5, critical, 0.51, 0.55):
                dt = r * h**2
                result = solve(initial, dt, 16 * dt, method, history=True,
                               allow_unstable=(method == "ftcs"))
                gain = amplification(method, dt * rate)
                for i, (time, state) in enumerate(zip(result.times, result.states)):
                    measured = project(state, initial)
                    predicted = gain**i
                    if not np.isclose(measured, predicted, rtol=1e-11, atol=1e-12):
                        raise AssertionError("modal evolution disagrees with amplification")
                    rows.append(dict(method=method, intervals=intervals, mode=mode, r=r,
                                     finite_grid_limit=critical, dt=dt, step=i, time=time,
                                     signed_amplitude=measured, predicted=predicted,
                                     exact_grid_amplitude=np.exp(-rate * time), l2=l2(state)))
    return rows


def cn_clinic():
    """Record both start-ups for smooth and square-pulse data at a common T."""
    intervals = 100
    h = 1 / intervals
    x = grid(intervals)
    final_time = 8 * 5 * h**2
    highest = sine_mode(intervals, intervals - 1)
    center = intervals // 2 - 1
    pulse = np.where((x == 0.375) | (x == 0.625), 0.5,
                     ((x > 0.375) & (x < 0.625)).astype(float))
    initial_projection = project(pulse, highest)
    first_ratios = {}
    rows = []
    for case, initial in (("sine", sine_mode(intervals)), ("square_pulse", pulse)):
        for r in (0.5, 5):
            dt = r * h**2
            for method in ("cn", "rannacher"):
                result = solve(initial, dt, final_time, method, history=True)
                norms = np.array([l2(u) for u in result.states])
                if np.any(np.diff(norms) > 1e-12):
                    raise AssertionError("implicit step increased the discrete L2 norm")
                for i, (time, state) in enumerate(zip(result.times, result.states)):
                    ratio = (project(state, highest) / initial_projection
                             if case == "square_pulse" else None)
                    if i == 1 and ratio is not None:
                        first_ratios[method, r] = ratio
                    error = state - discrete_exact(initial, time)
                    rows.append(dict(case=case, method=method, intervals=intervals, r=r,
                                     dt=dt, step=i, time=time, min_u=min(0.0, np.min(state)),
                                     max_u=max(0.0, np.max(state)), l2=norms[i],
                                     midpoint=state[center], high_mode_ratio=ratio,
                                     l2_time_error=l2(error)))

    for (method, r), ratio in first_ratios.items():
        z = r * h**2 * modal_rate(intervals, intervals - 1)
        if abs(ratio - amplification(method, z)) > 1e-10:
            raise AssertionError("highest-mode start-up gain is incorrect")
    suppression = abs(first_ratios["rannacher", 5] / first_ratios["cn", 5])
    if not suppression <= 0.02:
        raise AssertionError("Rannacher failed the high-mode suppression criterion")
    return rows, suppression


def maximum_principle():
    intervals, final_time = 64, 0.005
    h = 1 / intervals
    spike = np.zeros(intervals - 1)
    spike[intervals // 2 - 1] = 1.0
    tolerance = 1e-12
    rows = []
    for case, initial in (("sine", sine_mode(intervals)), ("spike", spike)):
        for r in (0.49, 0.51):
            dt = r * h**2
            result = solve(initial, dt, final_time, "ftcs", history=True,
                           allow_unstable=(r > 0.5))
            all_values = result.states
            minimum = min(0.0, np.min(all_values))
            maximum = max(0.0, np.max(all_values))
            violations = np.flatnonzero(np.any((all_values < -tolerance)
                                               | (all_values > 1 + tolerance), axis=1))
            passed = bool(not len(violations))
            if passed != (case == "sine" or r <= 0.5):
                raise AssertionError("unexpected outcome in the maximum-principle test")
            rows.append(dict(case=case, method="ftcs", intervals=intervals, r=r, h=h,
                             dt=dt, T=final_time, min_u=minimum, max_u=maximum,
                             first_step_min=min(0.0, np.min(all_values[1])),
                             first_bad_step=int(violations[0]) if len(violations) else None,
                             tolerance=tolerance, passed=passed))
    return rows


def separated_refinement(*, pairwise_orders=None):
    """Fit each error series and optionally verify it with a pairwise oracle."""
    records = []
    for intervals in (16, 32, 64, 128):
        final_time = 0.025
        initial = sine_mode(intervals)
        exact_pde = np.exp(-np.pi**2 * final_time) * initial
        error = discrete_exact(initial, final_time) - exact_pde
        records.append(dict(study="space", method="semidiscrete", mode=1, intervals=intervals,
                            h=1 / intervals, dt=None, T=final_time, l2_error=l2(error),
                            linf_error=np.max(np.abs(error))))

    intervals, mode, final_time = 32, 3, 0.05
    initial = sine_mode(intervals, mode)
    reference = discrete_exact(initial, final_time)
    for method in METHODS:
        for count in (128, 256, 512, 1024):
            dt = final_time / count
            error = solve(initial, dt, final_time, method).final - reference
            records.append(dict(study="time", method=method, mode=mode, intervals=intervals,
                                h=1 / intervals, dt=dt, T=final_time, l2_error=l2(error),
                                linf_error=np.max(np.abs(error))))

    fits = []
    groups = dict.fromkeys((row["study"], row["method"]) for row in records)
    for stage, method in groups:
        matching = [row for row in records if (row["study"], row["method"]) == (stage, method)]
        axis = "h" if stage == "space" else "dt"
        scales = [row[axis] for row in matching]
        log_scale = np.log(scales)
        expected = 1 if method in ("ftcs", "be") else 2
        for norm in ("l2_error", "linf_error"):
            errors = [row[norm] for row in matching]
            slope, _ = np.polyfit(log_scale, np.log(errors), 1)
            if abs(slope - expected) > 0.05:
                raise AssertionError(f"unexpected slope for {stage}/{method}/{norm}: {slope}")
            if pairwise_orders is not None:
                final_order = pairwise_orders(scales, errors)[-1]
                if abs(final_order - expected) > 0.05:
                    raise AssertionError(f"unexpected pairwise order for {stage}/{method}/{norm}: {final_order}")
            fits.append(dict(study=stage, method=method, norm=norm, refined=axis,
                             levels=len(matching), slope=slope, expected=expected))
    return records, fits


def matched_accuracy():
    """Measure FTCS and CN cost at common final-time tolerances and on one grid."""
    intervals, final_time = 128, 1 / 32
    initial = sine_mode(intervals) + 0.2 * sine_mode(intervals, 5)
    reference = discrete_exact(initial, final_time)
    candidates, matched = [], []
    for method in ("ftcs", "cn"):
        for steps in (8, 16, 32, 64, 128, 256, 512, 1024, 2048, 4096, 8192):
            dt = final_time / steps
            if method == "ftcs" and dt * intervals**2 > 0.5:
                continue
            warmup = solve(initial, dt, final_time, method)
            samples = []
            for _ in range(5):
                start = perf_counter()
                solve(initial, dt, final_time, method)
                samples.append(1e3 * (perf_counter() - start))
            candidates.append(dict(method=method, intervals=intervals, T=final_time, dt=dt,
                                   steps=steps, linear_solves=steps if method == "cn" else 0,
                                   linf_time_error=np.max(np.abs(warmup.final - reference)),
                                   median_ms=median(samples), min_ms=min(samples), max_ms=max(samples)))

    for target in (1e-4, 1e-5):
        for method in ("ftcs", "cn"):
            eligible = [row for row in candidates if row["method"] == method
                        and row["linf_time_error"] <= target]
            if not eligible:
                raise AssertionError(f"no {method} case met the target {target:g}")
            selected = min(eligible, key=lambda row: row["steps"])
            matched.append(dict(target=target, **selected))
    return candidates, matched
