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


def leapfrog(displacement, velocity, dt, steps, startup, *, speed=1.0):
    """Return the initial state and all uniform steps for positive wave speed."""
    u0 = np.asarray(displacement, dtype=float)
    v0 = np.asarray(velocity, dtype=float)
    if (u0.ndim != 1 or not u0.size or u0.shape != v0.shape
            or not np.isfinite(u0).all() or not np.isfinite(v0).all()):
        raise ValueError("expected equally sized finite interior displacement and velocity")
    if not np.isfinite([dt, speed]).all() or dt <= 0 or speed <= 0:
        raise ValueError("require finite positive dt and speed")
    courant = speed * dt * (u0.size + 1)
    if not 0 < courant <= 1 or not isinstance(steps, int) or steps < 1:
        raise ValueError("require 0 < dt/h <= 1 and at least one full step")

    snapshots = np.empty((steps + 1, u0.size))
    snapshots[0] = u0
    if startup == "taylor":
        snapshots[1] = u0 + dt * v0 + 0.5 * courant**2 * _stencil(u0)
    elif startup == "copy":
        snapshots[1] = u0
    else:
        raise ValueError(f"unknown start-up {startup!r}")
    for i in range(1, steps):
        snapshots[i + 1] = leapfrog_wave_step(snapshots[i - 1], snapshots[i], courant)
    return snapshots


def wave_leapfrog_solve(n, dt, final_time, speed=1.0, start_up="taylor"):
    """Course scaffold interface for a sine mode and a possibly shortened endpoint."""
    if (not np.isfinite([dt, final_time, speed]).all() or dt <= 0
            or final_time < 0 or speed <= 0):
        raise ValueError("require finite dt > 0, T >= 0 and speed > 0")
    if start_up not in ("taylor", "copy"):
        raise ValueError(f"unknown start-up {start_up!r}")
    intervals = n + 1
    x = grid(intervals)
    initial = sine_mode(intervals)
    if final_time == 0:
        return x, initial, final_time

    steps, remainder = split_time(dt, final_time)
    velocity = np.zeros_like(initial)
    if steps == 0:
        values = leapfrog(initial, velocity, remainder, 1, start_up, speed=speed)[-1]
    else:
        states = leapfrog(initial, velocity, dt, steps, start_up, speed=speed)
        values = states[-1]
        if remainder > 0:
            # Recover the velocity from the preceding interval, correcting
            # it for the acceleration over the unequal interval to the endpoint.
            acceleration = (speed * intervals)**2 * _stencil(values)
            values = (values + (remainder / dt) * (values - states[-2])
                      + (0.5 * remainder * (dt + remainder)) * acceleration)
    return x, values, final_time


def startup_study():
    intervals, final_time = 64, 0.05
    initial = sine_mode(intervals)
    mid = intervals // 2 - 1
    grid_reference = np.cos(np.sqrt(modal_rate(intervals, 1)) * final_time) * initial
    exact_midpoint = np.cos(np.pi * final_time)
    rows = []
    for startup in ("taylor", "copy"):
        previous = None
        for steps in (8, 16, 32):
            dt = final_time / steps
            history = leapfrog(initial, np.zeros_like(initial), dt, steps, startup)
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
