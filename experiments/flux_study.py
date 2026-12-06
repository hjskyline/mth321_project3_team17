"""Staggered flux, nodal curvature and derivative-controlled startup studies."""
import numpy as np
from scipy.sparse.linalg import expm_multiply

from .heat import curvature, evolve, flux, flux_grid, grid, h1_semi, l2
from .startup_control import _norm_candidates, _select, _spectrum, choose_norm, first_interval
from .transfer import GRIDS, PROFILES, STEPS, initial_data, operator

METHODS = ("CN", "Rannacher", "Rannacher4q", "Rannacher2x2")
QUANTITIES = ("u", "flux", "curv")


def continuous_profile_derivatives(x_nodes, x_flux, t, name, terms=256):
    """Evaluate the Fourier solution and its derivatives on their native grids."""
    nodes, faces = np.asarray(x_nodes), np.asarray(x_flux)

    def series(count):
        w = np.pi * np.arange(1, count + 1)
        if name == "Tent":
            b = 8 * np.sin(w/2) / w**2
        elif name == "Square pulse":
            b = 2 * (np.cos(3*w/8) - np.cos(5*w/8)) / w
        else:
            raise ValueError("expected Tent or Square pulse")
        a = b * np.exp(-w*w*t)
        sine = np.sin(np.outer(nodes, w))
        return sine @ a, np.cos(np.outer(faces, w)) @ (-w*a), sine @ (-w*w*a)

    values = series(terms)
    if t > 0:
        for value, reference in zip(values, series(max(512, 2*terms))):
            assert np.max(np.abs(value - reference)) < 1e-11, "Fourier derivative series too short"
    return values


def _fields(u):
    return u, flux(u), curvature(u)


def flux_diagnostics():
    profiles, errors = [], []
    m, dt = 128, 1/1024
    x, faces, lap = grid(m), flux_grid(m), operator(m)
    steps = (1, 2, 4, 8)
    for profile in ("Tent", "Square pulse"):
        u = initial_data(m, profile)
        snapshots = {method: evolve(u, dt, steps[-1], method, steps) for method in METHODS}
        for step in steps:
            t = step * dt
            exact = continuous_profile_derivatives(x, faces, t, profile)
            ref = _fields(expm_multiply(t*lap, u))
            computed = {method: _fields(states[step]) for method, states in snapshots.items()}
            for method, fields in computed.items():
                row = dict(profile=profile, method=method, step=step, t=t, dt=dt, intervals=m)
                for key, field, pde, semidiscrete in zip(QUANTITIES, fields, exact, ref):
                    row[key + "_l2_pde"] = np.linalg.norm(field - pde) / np.sqrt(m)
                    row[key + "_linf_pde"] = np.max(np.abs(field - pde))
                    row[key + "_l2_time"] = np.linalg.norm(field - semidiscrete) / np.sqrt(m)
                errors.append(row)
            if step in (1, 2):
                for j, (key, coords) in enumerate(zip(QUANTITIES, (x, faces, x))):
                    for i, coord in enumerate(coords):
                        profiles.append(dict(quantity=key, profile=profile, step=step, t=t,
                                             coord=coord, exact=exact[j][i],
                                             **{k.lower(): v[j][i] for k, v in computed.items()}))
    return profiles, errors


def flux_controller_transfer():
    rows = []
    for m in GRIDS:
        lap = operator(m)
        for profile in PROFILES:
            u = initial_data(m, profile)
            l2_initial, h1_initial = l2(u), h1_semi(u)
            for dt in STEPS:
                ref = expm_multiply(dt*lap, u)
                for rel_tol in (0.005, 0.02, 0.08):
                    lt, ht = rel_tol*l2_initial, rel_tol*h1_initial
                    lp, hp = choose_norm(u, dt, lt), choose_norm(u, dt, ht, norm="h1")
                    ld, hd = first_interval(u, dt, lp) - ref, first_interval(u, dt, hp) - ref
                    le, lh, hh = l2(ld), h1_semi(ld), h1_semi(hd)
                    assert abs(le - lp.predicted_error) <= 2e-11 and le <= lt + 2e-11
                    assert abs(hh - hp.predicted_error) <= max(2e-10, 1e-10*h1_initial)
                    assert hh <= ht + 2e-10
                    rows.append(dict(profile=profile, intervals=m, dt=dt, rel_tol=rel_tol,
                                     l2_tol=lt, h1_tol=ht, l2_plan_method=lp.method,
                                     l2_plan_substeps=lp.substeps, l2_plan_solves=lp.solves,
                                     l2_plan_l2_err=le, l2_plan_h1_err=lh, l2_plan_passes_h1=lh <= ht,
                                     h1_plan_method=hp.method, h1_plan_substeps=hp.substeps,
                                     h1_plan_solves=hp.solves, h1_plan_predicted=hp.predicted_error,
                                     h1_plan_actual=hh, h1_plan_l2_err=l2(hd)))
    return rows


def regime_atlas():
    rows = []
    m = 128
    u = initial_data(m, "Square pulse")
    spectrum, rates = _spectrum(u)
    tolerances = np.geomspace(1e-4, 1e-1, 40)
    for norm, norm0 in (("l2", l2(u)), ("h1", h1_semi(u))):
        for dt in np.geomspace(1e-5, 1e-2, 40):
            plans = list(_norm_candidates(spectrum, rates, dt, norm, True))
            for rel_tol in tolerances:
                try:
                    plan = _select(plans, rel_tol*norm0)
                except ValueError:
                    category, method, parts, solves, error = "Unattained", None, None, None, None
                else:
                    method, parts, solves = plan.method, plan.substeps, plan.solves
                    category = "Split CN" if parts > 1 else method
                    error = plan.predicted_error / norm0
                rows.append(dict(norm=norm, dt=dt, r=dt*m*m, rel_tol=rel_tol, category=category,
                                 method=method, substeps=parts, solves=solves, predicted_rel_err=error))
    return rows
