"""Fixed-step heat solvers on the interior nodes of the unit interval.

M denotes the number of equal spatial intervals. Both endpoint values are zero.
All methods use the same second-order centred spatial operator with kappa = 1.
"""
import numpy as np
from scipy.sparse import diags
from scipy.sparse.linalg import splu


def grid(m):
    return np.arange(1, m, dtype=float) / m


def mode(m, k):
    if not 1 <= k < m:
        raise ValueError("mode must be resolved on the interior grid")
    return np.sin(np.pi * k * grid(m))


def rate(m, k):
    return 4 * m**2 * np.sin(np.pi * k / (2 * m))**2


def gain(method, z):
    if method == "FTCS":
        return 1 - z
    if method == "CN":
        return (1 - z / 2) / (1 + z / 2)
    if method in ("Rannacher", "Rannacher2x2"):
        return (1 + z / 2)**-2
    if method == "Rannacher4q":
        return (1 + z / 4)**-4
    raise ValueError(method)


def l2(u):
    return np.sqrt(np.dot(u, u) / (len(u) + 1))


def amplitude(u, k):
    m = len(u) + 1
    return 2 * np.dot(u, mode(m, k)) / m


def flux_grid(m):
    return (np.arange(m, dtype=float) + 0.5) / m


def flux(u):
    """Evaluate negative forward differences on the staggered grid."""
    return -(len(u) + 1) * np.diff(np.r_[0.0, u, 0.0])


def curvature(u):
    return (len(u) + 1)**2 * np.diff(np.r_[0.0, u, 0.0], n=2)


def h1_semi(u):
    q = flux(u)
    return float(np.sqrt(np.dot(q, q) / (len(u) + 1)))


def h2_semi(u):
    return float(l2(curvature(u)))


def _factor(n, weight):
    off = np.full(n - 1, -weight)
    matrix = diags((off, np.full(n, 1 + 2*weight), off), (-1, 0, 1), format="csc")
    return splu(matrix)


def evolve(initial, dt, steps, method, save=()):
    """Return selected full-step states, including the final state.

    'Rannacher' replaces interval one with two backward Euler half-steps.
    'Rannacher4q' uses four quarter-steps in interval one. 'Rannacher2x2'
    uses two half-steps in each of the first two intervals.
    """
    u = np.asarray(initial, dtype=float).copy()
    if u.ndim != 1 or not u.size or not np.isfinite(u).all():
        raise ValueError("expected a finite, nonempty interior profile")
    if not np.isfinite(dt) or dt <= 0 or not isinstance(steps, int) or steps < 1:
        raise ValueError("expected a positive step size and integer step count")
    if method not in ("FTCS", "CN", "Rannacher", "Rannacher4q", "Rannacher2x2"):
        raise ValueError(method)
    wanted = set(save) | {steps}
    if any(not isinstance(i, int) or not 0 <= i <= steps for i in wanted):
        raise ValueError("snapshot index outside integration interval")
    states = {0: u.copy()} if 0 in wanted else {}
    r = dt * (len(u) + 1)**2
    if method != "FTCS" and (method != "Rannacher4q" or steps > 1):
        lu = _factor(len(u), r / 2)
    weight = r if method == "FTCS" else r / 2
    for step in range(1, steps + 1):
        if method == "Rannacher4q" and step == 1:
            quarter = _factor(len(u), r / 4)
            for _ in range(4):
                u = quarter.solve(u)
        elif (method == "Rannacher" and step == 1) or (method == "Rannacher2x2" and step <= 2):
            u = lu.solve(lu.solve(u))
        else:
            rhs = (1 - 2 * weight) * u
            rhs[1:] += weight * u[:-1]
            rhs[:-1] += weight * u[1:]
            u = rhs if method == "FTCS" else lu.solve(rhs)
        if step in wanted:
            states[step] = u.copy()
    return states
