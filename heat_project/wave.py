"""Week 11 personal exercise on the one-dimensional Dirichlet wave equation."""

import numpy as np

from .heat import modal_rate, sine_mode


def leapfrog(displacement, velocity, dt, steps, startup):
    """Return the initial state and all full steps for wave speed c=1."""
    u0 = np.asarray(displacement, dtype=float)
    v0 = np.asarray(velocity, dtype=float)
    if (u0.ndim != 1 or not u0.size or u0.shape != v0.shape
            or not np.isfinite(u0).all() or not np.isfinite(v0).all()):
        raise ValueError("expected equally sized finite interior displacement and velocity")
    courant = dt * (u0.size + 1)
    if not 0 < courant <= 1 or not isinstance(steps, int) or steps < 1:
        raise ValueError("require 0 < dt/h <= 1 and at least one full step")

    def stencil(u):
        padded = np.pad(u, 1)
        return padded[:-2] - 2 * u + padded[2:]

    snapshots = np.empty((steps + 1, u0.size))
    snapshots[0] = u0
    if startup == "taylor":
        snapshots[1] = u0 + dt * v0 + 0.5 * courant**2 * stencil(u0)
    elif startup == "copy":
        snapshots[1] = u0
    else:
        raise ValueError(f"unknown start-up {startup!r}")
    for i in range(1, steps):
        snapshots[i + 1] = (2 * snapshots[i] - snapshots[i - 1]
                            + courant**2 * stencil(snapshots[i]))
    return snapshots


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
