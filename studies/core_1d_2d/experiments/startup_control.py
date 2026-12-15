"""Select heat integration rules by their discrete sine-mode errors."""
from dataclasses import dataclass

import numpy as np
from scipy.fft import dst

from .heat import evolve, gain, rate


def _solves(method, parts):
    return {"Rannacher": 2, "Rannacher2x2": 2, "Rannacher4q": 4}.get(method, 1) * parts


@dataclass(frozen=True)
class StartupPlan:
    method: str
    substeps: int
    predicted_error: float

    @property
    def solves(self):
        return _solves(self.method, self.substeps)


@dataclass(frozen=True)
class TrajectoryPlan:
    first_method: str
    first_parts: int
    later_parts: int
    total_solves: int
    predicted_peak: float


def _spectrum(initial):
    u = np.asarray(initial, dtype=float)
    if u.ndim != 1 or not u.size or not np.isfinite(u).all():
        raise ValueError("expected a finite interior profile")
    m = len(u) + 1
    return dst(u, type=1, norm="ortho") / np.sqrt(m), rate(m, np.arange(1, m))


def _validate_target(dt, tolerance):
    if not np.isfinite(dt) or not np.isfinite(tolerance) or min(dt, tolerance) <= 0:
        raise ValueError("dt and tolerance must be positive and finite")


def _norm_candidates(spectrum, rates, dt, norm, include_rt4q):
    """Yield plans in solve order, sharing modal data across tolerance queries."""
    if norm == "h1":
        spectrum = spectrum * np.sqrt(rates)
    elif norm == "h2":
        spectrum = spectrum * rates
    elif norm != "l2":
        raise ValueError("norm must be l2, h1 or h2")
    z = dt * rates
    exact = np.exp(-z)
    candidates = [("CN", 1), ("Rannacher", 1), ("CN", 2)]
    if include_rt4q:
        candidates.append(("Rannacher4q", 1))
    candidates.extend(("CN", 2**j) for j in range(2, 13))
    for name, parts in candidates:
        error = np.linalg.norm(spectrum * (gain(name, z / parts)**parts - exact))
        yield StartupPlan(name, parts, float(error))


def _select(plans, tolerance):
    for plan in plans:
        if plan.predicted_error <= tolerance:
            return plan
    raise ValueError("first-step tolerance unattainable within the substep budget")


def choose_norm(initial, dt, tolerance, norm="l2", include_rt4q=True) -> StartupPlan:
    """Control the first-output error in the specified discrete norm."""
    _validate_target(dt, tolerance)
    plans = _norm_candidates(*_spectrum(initial), dt, norm, include_rt4q)
    return _select(plans, tolerance)


def choose(initial, dt, tolerance):
    """Use the original L2 controller with half-step damping and split CN."""
    return choose_norm(initial, dt, tolerance, include_rt4q=False)


def first_interval(initial, dt, plan):
    return evolve(initial, dt / plan.substeps, plan.substeps, plan.method)[plan.substeps]


def choose_trajectory(initial, dt, steps, tolerance, include_rt4q=False) -> TrajectoryPlan:
    """Minimize solves subject to the L2 tolerance at every requested output."""
    _validate_target(dt, tolerance)
    if not isinstance(steps, int) or steps < 1:
        raise ValueError("expected a positive integer output count")
    spectrum, rates = _spectrum(initial)
    z = dt * rates
    s = np.arange(steps)[:, None]
    exact = np.exp(-(s + 1) * z)
    starts = [("CN", 1), ("Rannacher", 1)]
    if include_rt4q:
        starts.append(("Rannacher4q", 1))
    starts.extend(("CN", p) for p in (2, 4, 8, 16, 32, 64))
    candidates = sorted((_solves(name, p) + (steps - 1)*later, later, p, name)
                        for later in (1, 2, 4, 8, 16, 32) for name, p in starts)
    later_gains = {}
    for work, later, first, name in candidates:
        if later not in later_gains:
            later_gains[later] = gain("CN", z / later)**(s * later)
        path = gain(name, z / first)**first * later_gains[later]
        peak = np.linalg.norm((path - exact) * spectrum, axis=1).max()
        if peak <= tolerance:
            return TrajectoryPlan(name, first, later, work, float(peak))
    raise ValueError("trajectory tolerance unattainable within the substep budget")


def simulate_trajectory(initial, dt, steps, plan: TrajectoryPlan):
    """Return one interior state per full interval, excluding the initial state."""
    if not isinstance(steps, int) or steps < 1:
        raise ValueError("expected a positive integer output count")
    first = plan.first_parts
    start = evolve(initial, dt / first, first, plan.first_method)[first]
    if steps == 1:
        return start[None, :]
    later = plan.later_parts
    count = (steps - 1) * later
    saves = range(later, count + 1, later)
    states = evolve(start, dt / later, count, "CN", saves)
    return np.stack([start, *(states[i] for i in saves)])
