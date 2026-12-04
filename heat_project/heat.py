"""Time integration and reference solutions for heat flow on the unit interval."""

from dataclasses import dataclass
import math

import numpy as np
from scipy.fft import dst, idst
from scipy.sparse import diags, eye
from scipy.sparse.linalg import factorized


METHODS = ("ftcs", "be", "cn", "rannacher")


@dataclass(frozen=True)
class Solution:
    """Stored times and interior states, with one row per stored time."""

    times: np.ndarray
    states: np.ndarray

    @property
    def final(self):
        return self.states[-1]


def grid(intervals):
    return np.arange(1, intervals, dtype=float) / intervals


def sine_mode(intervals, mode=1):
    if not 1 <= mode < intervals:
        raise ValueError("mode must be resolved on the grid")
    return np.sin(mode * np.pi * grid(intervals))


def modal_rate(intervals, mode, kappa=1.0):
    return 4 * kappa * intervals**2 * np.sin(np.pi * mode / (2 * intervals))**2


def amplification(method, z):
    if method == "ftcs":
        return 1 - z
    if method == "be":
        return 1 / (1 + z)
    if method == "cn":
        return (1 - z / 2) / (1 + z / 2)
    if method == "rannacher":
        return (1 + z / 2)**-2  # first full interval only
    raise ValueError(f"unknown method {method!r}")


def l2(values):
    return np.linalg.norm(values) / np.sqrt(values.size + 1)


def discrete_exact(initial, time, kappa=1.0):
    """Exact grid evolution of the Dirichlet discrete Laplacian via DST-I."""
    intervals = len(initial) + 1
    rates = modal_rate(intervals, np.arange(1, intervals), kappa)
    return idst(dst(initial, type=1, norm="ortho") * np.exp(-rates * time),
                type=1, norm="ortho")


def solve(initial, dt, final_time, method, *, kappa=1.0, history=False,
          allow_unstable=False):
    """Integrate interior values with zero endpoints and a shortened last step.

    FTCS enforces the mesh-independent bound r <= 1/2 unless an experiment
    explicitly requests a stability probe. Rannacher uses two BE half-steps
    over the first actual interval, then ordinary CN.
    """
    u = np.array(initial, dtype=float, copy=True)
    if u.ndim != 1 or not u.size or not np.isfinite(u).all():
        raise ValueError("initial state must be a finite, nonempty interior vector")
    if (not np.isfinite([dt, final_time, kappa]).all()
            or dt <= 0 or final_time < 0 or kappa <= 0):
        raise ValueError("require finite dt > 0, T >= 0 and kappa > 0")
    if method not in METHODS:
        raise ValueError(f"unknown method {method!r}")
    if final_time == 0:
        return Solution(np.array([0.0]), u[None, :])

    n = u.size
    scale = kappa * (n + 1)**2
    if method == "ftcs" and min(dt, final_time) * scale > 0.5 and not allow_unstable:
        raise ValueError("FTCS requires kappa * dt / h**2 <= 0.5")

    off_diagonal = np.ones(n - 1)
    lap = scale * diags((off_diagonal, -2 * np.ones(n), off_diagonal),
                        (-1, 0, 1), format="csc")
    identity = eye(n, format="csc")
    factorizations = {}

    def implicit(size):
        if size not in factorizations:
            factorizations[size] = factorized(identity - size * lap)
        return factorizations[size]

    full_steps = math.floor(final_time / dt)
    remainder = final_time - full_steps * dt
    rounding = min(8 * math.ulp(final_time), dt / 4)
    if remainder >= dt - rounding:
        full_steps += 1
        remainder = 0.0
    elif full_steps and remainder <= rounding:
        remainder = 0.0
    intervals = full_steps + int(remainder > 0)
    saved_times = [0.0] if history else []
    saved_states = [u] if history else []

    for i in range(1, intervals + 1):
        step = dt if i <= full_steps else remainder
        if method == "ftcs":
            u = u + step * (lap @ u)
        elif method == "be":
            u = implicit(step)(u)
        elif method == "rannacher" and i == 1:
            half_step = implicit(step / 2)
            u = half_step(half_step(u))
        else:
            half = step / 2
            u = implicit(half)(u + half * (lap @ u))
        if history or i == intervals:
            saved_times.append(final_time if i == intervals else i * dt)
            saved_states.append(u)
    return Solution(np.array(saved_times), np.stack(saved_states))
