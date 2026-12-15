"""Week 11 personal exercise on the one-dimensional Dirichlet wave equation."""

import numpy as np

from .heat import grid, modal_rate, sine_mode
from .timegrid import split_time


def _stencil(u):
    padded = np.pad(u, 1)
    return padded[:-2] - 2 * u + padded[2:]


def leapfrog_wave_step(u_previous, u_current, courant):
    """Advance one uniform time interval on the interior Dirichlet grid."""
    return 2 * u_current - u_previous + courant**2 * _stencil(u_current)


def _integrate(displacement, velocity, dt, final_time, startup, speed):
    """Store full steps and, when needed, one unequal endpoint step."""
    u0 = np.asarray(displacement, dtype=float)
    v0 = np.asarray(velocity, dtype=float)
    if (u0.ndim != 1 or not u0.size or u0.shape != v0.shape
            or not np.isfinite(u0).all() or not np.isfinite(v0).all()):
        raise ValueError("expected equally sized finite interior displacement and velocity")
    if (not np.isfinite([dt, final_time, speed]).all() or dt <= 0
            or final_time < 0 or speed <= 0):
        raise ValueError("require finite dt > 0, T >= 0 and speed > 0")
    if startup not in ("taylor", "copy"):
        raise ValueError(f"unknown start-up {startup!r}")
    if final_time == 0:
        return u0[None, :].copy()

    full_steps, remainder = split_time(dt, final_time)
    first_step = dt if full_steps else remainder
    speed_over_h = speed * (u0.size + 1)
    courant = speed_over_h * first_step
    if not 0 < courant <= 1:
        raise ValueError("wave CFL requires 0 < c*step/h <= 1")

    snapshots = np.empty((1 + full_steps + int(remainder > 0), u0.size))
    snapshots[0] = u0
    if startup == "taylor":
        snapshots[1] = u0 + first_step * v0 + 0.5 * courant**2 * _stencil(u0)
    else:
        snapshots[1] = u0
    for i in range(1, full_steps):
        snapshots[i + 1] = leapfrog_wave_step(snapshots[i - 1], snapshots[i], courant)
    if full_steps and remainder > 0:
        previous, current = snapshots[full_steps - 1:full_steps + 1]
        # Recover the velocity from the preceding interval, then correct
        # for the acceleration across the unequal endpoint interval.
        acceleration = speed_over_h**2 * _stencil(current)
        snapshots[-1] = (current + (remainder / dt) * (current - previous)
                         + 0.5 * remainder * (dt + remainder) * acceleration)
    return snapshots


def leapfrog(displacement, velocity, dt, steps, startup, *, speed=1.0):
    """Return the initial state and a requested number of uniform steps."""
    if not isinstance(steps, int) or steps < 1:
        raise ValueError("require at least one full step")
    return _integrate(displacement, velocity, dt, steps * dt, startup, speed)


def wave_leapfrog_solve(n, dt, final_time, speed=1.0, start_up="taylor"):
    """Course scaffold interface for a sine mode and a possibly shortened endpoint."""
    initial = sine_mode(n + 1)
    states = _integrate(initial, np.zeros_like(initial), dt, final_time, start_up, speed)
    return grid(n + 1), states[-1], final_time


def startup_study():
    intervals, final_time = 64, 0.05
    initial = sine_mode(intervals)
    velocity = np.zeros_like(initial)
    mid = intervals // 2 - 1
    grid_reference = np.cos(np.sqrt(modal_rate(intervals, 1)) * final_time) * initial
    exact_midpoint = np.cos(np.pi * final_time)
    rows = []
    for startup in ("taylor", "copy"):
        previous = None
        for steps in (8, 16, 32):
            dt = final_time / steps
            history = leapfrog(initial, velocity, dt, steps, startup)
            error = np.max(np.abs(history[-1] - grid_reference))
            order = None if previous is None else np.log2(previous / error)
            phase_error = None
            if startup == "taylor":
                frequency = np.arccos(history[1, mid] / initial[mid]) / dt
                phase_error = 2 * (frequency - np.pi)  # c=1, one wavelength is 2
            rows.append(dict(startup=startup, intervals=intervals, steps=steps, dt=dt,
                             T=final_time, midpoint=history[-1, mid],
                             exact_midpoint=exact_midpoint, linf_time_error=error,
                             pairwise_order=order, phase_error_rad_per_wavelength=phase_error))
            previous = error
    if not (round(rows[0]["midpoint"], 4) == round(exact_midpoint, 4)
            and abs(rows[2]["pairwise_order"] - 2) < 0.02
            and abs(rows[5]["pairwise_order"] - 1) < 0.02):
        raise AssertionError("wave start-up failed the midpoint or order check")
    return rows
