"""Dirichlet heat flow on a square using directional sweeps and sparse CN."""
from dataclasses import dataclass
from math import ceil, log2

import numpy as np
from scipy.fft import dstn, idstn
from scipy.linalg import cho_solve_banded, cholesky_banded
from scipy.sparse import eye, kronsum
from scipy.sparse.linalg import expm_multiply, splu

from .heat import gain, grid, mode, rate
from .trajectory_spacetime import _timed
from .transfer import operator


def grid_2d(m):
    return np.meshgrid(grid(m), grid(m), indexing="ij")


def l2_2d(U):
    return float(np.linalg.norm(U) / (U.shape[0] + 1))


def mode_2d(m, kx, ky):
    return np.outer(mode(m, kx), mode(m, ky))


def amplitude_2d(U, kx, ky):
    m = U.shape[0] + 1
    return float((4.0 / m**2) * np.sum(U * mode_2d(m, kx, ky)))


def gain_2d(method, zx, zy):
    if method == "CN2D":
        return gain("CN", zx + zy)
    if method == "Rannacher2D":
        return gain("Rannacher", zx + zy)
    if method == "Rannacher4q2D":
        return gain("Rannacher4q", zx + zy)
    factors = {"ADI": "CN", "ADI-Rannacher": "Rannacher", "ADI-Rannacher4q": "Rannacher4q"}
    if method not in factors:
        raise ValueError("unknown two-dimensional heat method")
    return gain(factors[method], zx) * gain(factors[method], zy)


def _cross(narrow, wide):
    return np.outer(narrow, wide) + np.outer(wide, narrow) - np.outer(narrow, narrow)


def initial_data_2d(m, name):
    x = grid(m)
    if name == "2D Tent":
        tent = 1 - abs(2*x - 1)
        return np.outer(tent, tent)
    if name == "2D Hot Cross":
        def box(a, b):
            return ((a < x) & (x < b)).astype(float) + 0.5 * ((x == a) | (x == b))
        return _cross(box(3/8, 5/8), box(1/4, 3/4))
    if name == "2D Grid Spike":
        u = np.zeros((m - 1, m - 1))
        u[m//2 - 1, m//2 - 1] = 1
        return u
    raise ValueError("unknown square-grid initial profile")


def exact_cross_2d(m, t, terms=128):
    """Evaluate the separable Fourier solution for the continuous cross."""
    def series(count):
        w = np.pi * np.arange(1, count + 1)
        basis = np.sin(np.outer(grid(m), w))
        a = 2 * np.exp(-w*w*t) / w
        narrow = basis @ (a * (np.cos(3*w/8) - np.cos(5*w/8)))
        wide = basis @ (a * (np.cos(w/4) - np.cos(3*w/4)))
        return _cross(narrow, wide)

    if t == 0:
        return initial_data_2d(m, "2D Hot Cross")
    result = series(terms)
    assert np.max(np.abs(result - series(max(256, 2*terms)))) < 1e-12, "Cross series too short"
    return result


def operator_2d(m):
    lap = operator(m)
    return kronsum(lap, lap, format="csc")


def exact_grid_2d_spectral(U, t):
    m = U.shape[0] + 1
    mu = rate(m, np.arange(1, m))
    spectrum = dstn(U, type=1, norm="ortho")
    return idstn(spectrum * np.exp(-t*(mu[:, None] + mu[None, :])), type=1, norm="ortho")


def _field(initial):
    u = np.asarray(initial, dtype=float)
    if u.ndim != 2 or u.shape[0] != u.shape[1] or not u.size or not np.isfinite(u).all():
        raise ValueError("expected a finite, nonempty square interior field")
    return u


def _integration(initial, dt, steps, save):
    u = _field(initial)
    if not np.isfinite(dt) or dt <= 0 or not isinstance(steps, int) or steps < 1:
        raise ValueError("expected a positive step size and integer step count")
    wanted = set(save) | {steps}
    if any(not isinstance(i, int) or not 0 <= i <= steps for i in wanted):
        raise ValueError("snapshot index outside integration interval")
    return u, wanted, {0: u.copy()} if 0 in wanted else {}


def _band_factor(n, weight):
    band = np.empty((2, n))
    band[0] = 1 + 2*weight
    band[1] = -weight
    return cholesky_banded(band, lower=True, check_finite=False), True


def _explicit_first_axis(u, weight):
    rhs = (1 - 2*weight) * u
    rhs[1:] += weight*u[:-1]
    rhs[:-1] += weight*u[1:]
    return rhs


def evolve_2d_adi(initial, dt, steps, method, save=()):
    """Use multiple right-hand sides to solve all lines in each direction."""
    if method not in ("ADI", "ADI-Rannacher", "ADI-Rannacher4q"):
        raise ValueError("unknown ADI method")
    u, wanted, states = _integration(initial, dt, steps, save)
    n = u.shape[0]
    r = dt * (n + 1)**2
    parts = 4 if method == "ADI-Rannacher4q" else 2
    if parts == 2 or steps > 1:
        half = _band_factor(n, r/2)
    for step in range(1, steps + 1):
        if step == 1 and method != "ADI":
            factor = half if parts == 2 else _band_factor(n, r/4)
            for _ in range(parts):
                y = cho_solve_banded(factor, u.T, check_finite=False).T
                u = cho_solve_banded(factor, y, check_finite=False)
        else:
            rhs = _explicit_first_axis(u.T, r/2).T
            half_state = cho_solve_banded(half, rhs, check_finite=False)
            rhs = _explicit_first_axis(half_state, r/2)
            u = cho_solve_banded(half, rhs.T, check_finite=False).T
        if step in wanted:
            states[step] = u.copy()
    return states


def evolve_2d_cn_sparse(initial, dt, steps, method, save=()):
    if method not in ("CN2D", "Rannacher2D", "Rannacher4q2D"):
        raise ValueError("unknown sparse CN method")
    u, wanted, states = _integration(initial, dt, steps, save)
    lap = operator_2d(u.shape[0] + 1)
    ident = eye(u.size, format="csc")
    delta = (dt/2) * lap
    lu = splu(ident - delta) if (method != "Rannacher4q2D" or steps > 1) else None
    right = (ident + delta).tocsr() if (method != "Rannacher4q2D" or steps > 1) else None
    v = u.ravel()
    for step in range(1, steps + 1):
        if step == 1 and method == "Rannacher4q2D":
            quarter = splu(ident - (dt/4) * lap)
            for _ in range(4):
                v = quarter.solve(v)
        elif step == 1 and method == "Rannacher2D":
            v = lu.solve(lu.solve(v))
        else:
            v = lu.solve(right @ v)
        if step in wanted:
            states[step] = v.reshape(u.shape).copy()
    return states


@dataclass(frozen=True)
class StartupPlan2D:
    method: str
    substeps: int
    predicted_error: float

    @property
    def sweeps(self):
        return {"ADI-Rannacher": 2, "ADI-Rannacher4q": 4}.get(self.method, self.substeps)


def choose_2d(initial, dt, tolerance) -> StartupPlan2D:
    u = _field(initial)
    if not np.isfinite(dt) or not np.isfinite(tolerance) or min(dt, tolerance) <= 0:
        raise ValueError("dt and tolerance must be positive and finite")
    m = u.shape[0] + 1
    spectrum = dstn(u, type=1, norm="ortho") / m
    z = dt * rate(m, np.arange(1, m))
    exact = np.exp(-(z[:, None] + z[None, :]))
    candidates = [("ADI", 1), ("ADI-Rannacher", 1), ("ADI", 2), ("ADI-Rannacher4q", 1)]
    candidates.extend(("ADI", 2**j) for j in range(2, 11))
    for name, parts in candidates:
        g = gain_2d(name, z[:, None]/parts, z[None, :]/parts)**parts
        error = np.linalg.norm(spectrum * (g - exact))
        if error <= tolerance:
            return StartupPlan2D(name, parts, float(error))
    raise ValueError("first-step tolerance unattainable within the sweep budget")


def first_interval_2d(initial, dt, plan: StartupPlan2D):
    p = plan.substeps
    return evolve_2d_adi(initial, dt/p, p, plan.method)[p]


def _solver(method):
    return evolve_2d_cn_sparse if method in ("CN2D", "Rannacher2D", "Rannacher4q2D") else evolve_2d_adi


def convergence_2d():
    rows = []
    for study in ("space", "time"):
        spatial = study == "space"
        methods = ("CN2D", "ADI") if spatial else ("CN2D", "ADI", "ADI-Rannacher", "ADI-Rannacher4q")
        for method in methods:
            prev = None
            for size in ((16, 32, 64) if spatial else (32, 64, 128, 256)):
                if spatial:
                    m, end, kx, ky = size, 0.025, 1, 1
                    n = ceil(end * m*m / 0.02)
                    decay = 2*np.pi**2
                else:
                    m, end, kx, ky, n = 32, 0.05, 2, 3, size
                    decay = rate(m, kx) + rate(m, ky)
                u, dt = mode_2d(m, kx, ky), end/n
                error = _solver(method)(u, dt, n, method)[n] - np.exp(-decay*end)*u
                norm = l2_2d(error)
                order = None if prev is None else log2(prev/norm)
                rows.append(dict(study=study, method=method, intervals=m, mode_x=kx, mode_y=ky,
                                 steps=n, T=end, h=1/m, dt=dt, r=dt*m*m, l2_error=norm,
                                 linf_error=np.max(abs(error)), pairwise_order=order))
                prev = norm
            assert abs(order - 2) < 0.05, f"Unexpected {study} order for {method}"
    return rows


def corner_mode_2d():
    rows = []
    m = 32
    for mode_type, ky in (("Axial edge", 1), ("Diagonal corner", 31)):
        kx = 31
        u = mode_2d(m, kx, ky)
        for z_axis in (0.5, 1.0, 1.5, 2.0, 3.0, 6.0, 12.0, 24.0):
            dt = z_axis / rate(m, kx)
            zx, zy = dt*rate(m, kx), dt*rate(m, ky)
            for method in ("CN2D", "ADI", "ADI-Rannacher", "ADI-Rannacher4q"):
                observed = amplitude_2d(_solver(method)(u, dt, 1, method)[1], kx, ky)
                predicted = gain_2d(method, zx, zy)
                assert abs(observed - predicted) <= 1e-11
                rows.append(dict(mode_type=mode_type, kx=kx, ky=ky, z_axis=z_axis, dt=dt,
                                 method=method, signed_amplitude=observed, predicted=predicted,
                                 exact_grid=np.exp(-(zx + zy))))
    return rows


def _power(u):
    power = dstn(u, type=1, norm="ortho")**2
    return power / power.sum()


def plate_2d_study():
    rows = []
    m, dt = 64, 1/256
    steps = (1, 2, 4, 8)
    initial = initial_data_2d(m, "2D Hot Cross")
    snapshots = dict(x=grid(m), initial=initial)
    states = {}
    for method in ("ADI", "CN2D", "ADI-Rannacher", "ADI-Rannacher4q"):
        saves = range(1, 9) if method.startswith("ADI-Rannacher") else steps
        states[method] = _solver(method)(initial, dt, 8, method, saves)
        if method.startswith("ADI-Rannacher"):
            assert all(u.min() >= -1e-14 for u in states[method].values())
    k = np.arange(1, m)
    high = np.maximum(k[:, None], k[None, :]) > m//2
    for step in steps:
        t = step * dt
        exact = exact_cross_2d(m, t)
        ref = exact_grid_2d_spectral(initial, t)
        snapshots[f"exact_step{step}"] = exact
        snapshots[f"spec_exact_step{step}"] = _power(exact)
        for method, saved in states.items():
            u = saved[step]
            key = method.lower().replace("-", "_") + f"_step{step}"
            snapshots[key] = u
            power = _power(u)
            snapshots["spec_" + key] = power
            rows.append(dict(method=method, step=step, t=t, dt=dt, intervals=m,
                             linf_pde=np.max(abs(u - exact)), l2_pde=l2_2d(u - exact),
                             l2_time=l2_2d(u - ref), min_temp=u.min(), max_temp=u.max(),
                             high_freq_energy_frac=power[high].sum()))
    return rows, snapshots


def _transfer_rows():
    rows = []
    for m in (32, 64):
        lap = operator_2d(m) if m == 32 else None
        for profile in ("2D Tent", "2D Hot Cross", "2D Grid Spike"):
            u = initial_data_2d(m, profile)
            for dt in (1/2048, 1/512, 1/128):
                if m == 32:
                    ref = expm_multiply(dt*lap, u.ravel()).reshape(u.shape)
                else:
                    ref = exact_grid_2d_spectral(u, dt)
                adi = l2_2d(evolve_2d_adi(u, dt, 1, "ADI")[1] - ref)
                damped = l2_2d(evolve_2d_adi(u, dt, 1, "ADI-Rannacher")[1] - ref)
                for tol in (0.005, 0.01, 0.04):
                    plan = choose_2d(u, dt, tol)
                    first = first_interval_2d(u, dt, plan)
                    actual = l2_2d(first - ref)
                    assert abs(actual - plan.predicted_error) <= 2e-11 and actual <= tol + 2e-11
                    rows.append(dict(profile=profile, intervals=m, dt=dt, tolerance=tol,
                                     selected=plan.method, first_parts=plan.substeps, sweeps=plan.sweeps,
                                     predicted_l2=plan.predicted_error, actual_l2=actual, adi_l2=adi,
                                     adi_rannacher_l2=damped, min_temp=first.min()))
    return rows


def _uniform_parts(u, dt, ref, target, method):
    for j in range(11):
        p = 2**j
        if l2_2d(_solver(method)(u, dt/p, p, method)[p] - ref) <= target:
            return p
    raise ValueError("uniform comparator cannot meet the accuracy target")


def _cost_rows():
    rows = []
    dt, n, target = 1/256, 8, 0.01
    for m in (32, 64, 96, 128):
        u = initial_data_2d(m, "2D Hot Cross")
        ref, final_ref = (exact_grid_2d_spectral(u, t) for t in (dt, n*dt))
        # Calibrate the fixed comparators once, outside the timed integrations.
        cp = _uniform_parts(u, dt, ref, target, "CN2D")
        ap = _uniform_parts(u, dt, ref, target, "ADI")
        damped_rule = ("CN2D", cp)
        for cand in ("Rannacher2D", "Rannacher4q2D"):
            if l2_2d(evolve_2d_cn_sparse(u, dt, 1, cand)[1] - ref) <= target:
                damped_rule = (cand, 1)
                break
        policies = [("CN2D Uniform (Sparse LU)", "CN2D", cp),
                    ("Damped CN2D (Sparse LU)", *damped_rule),
                    ("ADI Uniform", "ADI", ap), ("ADI Controlled", None, None)]
        for policy, method, parts in policies:
            def run():
                if policy == "ADI Controlled":
                    plan = choose_2d(u, dt, target)
                    first = first_interval_2d(u, dt, plan)
                    final = evolve_2d_adi(first, dt, n - 1, "ADI")[n - 1]
                    return first, final, plan.method, plan.substeps, plan.sweeps + n - 1
                count = n * parts
                states = _solver(method)(u, dt/parts, count, method, save=[parts])
                extra = {"Rannacher2D": 1, "Rannacher4q2D": 3}.get(method, 0)
                return states[parts], states[count], method, parts, count + extra

            (first, final, used, p, work), timing = _timed(run)
            error = l2_2d(first - ref)
            assert error <= target + 1e-11
            rows.append(dict(intervals=m, unknowns=u.size, target=target, policy=policy,
                             first_method=used, first_parts=p, total_steps=work, first_l2_err=error,
                             final_l2_err=l2_2d(final - final_ref), **timing))
    return rows


def transfer_and_cost_2d():
    """Compare transfer accuracy and full-run cost at matched first-output accuracy."""
    return _transfer_rows(), _cost_rows()
