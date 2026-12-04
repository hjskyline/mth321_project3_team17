"""Run downloaded CORE drivers and cross-check against their references."""

import argparse
import ast
from functools import partial
from pathlib import Path
import runpy

import numpy as np

from .experiments import separated_refinement
from .heat import grid, solve
from .wave import leapfrog_wave_step, wave_leapfrog_solve


def _heat_adapter(method, initial_data, n, dt, final_time):
    x = grid(n + 1)
    result = solve(initial_data(x), dt, final_time, method)
    return x, result.final, result.times[-1]


def _course_driver(path, namespace, overrides):
    """Execute a scaffold's original main block with the project solvers bound."""
    tree = ast.parse(path.read_text(encoding="utf-8-sig"), filename=str(path))
    main, = [part for part in tree.body if isinstance(part, ast.If)
             and ast.unparse(part.test) == "__name__ == '__main__'"]
    namespace.update(overrides, __name__="__main__")
    try:
        exec(compile(ast.Module(body=main.body, type_ignores=[]), str(path), "exec"), namespace)
    except SystemExit as status:
        if status.code not in (None, 0):
            raise


def _compare(label, actual, expected, final_time):
    x, u, t = actual
    x_ref, u_ref, t_ref = expected
    np.testing.assert_allclose(x, x_ref, atol=1e-14, rtol=0)
    np.testing.assert_allclose(u, u_ref, atol=2e-11, rtol=0, err_msg=label)
    np.testing.assert_allclose(t, t_ref, atol=1e-12, rtol=0, err_msg=label)
    if t != final_time:
        raise AssertionError(f"{label}: wrong endpoint {t!r}")
    return float(np.max(np.abs(u - u_ref)))


def validate(directory, *, heat_scaffold=None):
    heat_path = heat_scaffold or directory / "heat_equation_skeleton.py"
    wave_path = directory / "hyperbolic_skeleton.py"
    heat_sources = runpy.run_path(str(heat_path))
    wave_sources = runpy.run_path(str(wave_path))
    heat_reference = runpy.run_path(str(directory / "heat_equation_reference.py"))
    wave_reference = runpy.run_path(str(directory / "hyperbolic_reference.py"))
    tools = runpy.run_path(str(directory / "convergence_tools.py"))

    cases = (("ftcs", "ftcs", "solve_ftcs", 0.4 / 128**2),
             ("be", "backward_euler", "solve_backward_euler", 1e-4),
             ("cn", "crank_nicolson", "solve_crank_nicolson", 1e-3))
    heat_solvers = {alias: partial(_heat_adapter, method, heat_sources["initial_data"])
                    for method, _, alias, _ in cases}
    _course_driver(heat_path, heat_sources, heat_solvers)
    _course_driver(wave_path, wave_sources, {"leapfrog_wave_step": leapfrog_wave_step,
                                           "wave_leapfrog_solve": wave_leapfrog_solve})

    largest_heat_gap = 0.0
    for _, reference, alias, baseline_dt in cases:
        for n, dt, end in ((127, baseline_dt, 0.1), (31, 0.00037, 0.023), (31, 0.01, 1e-15)):
            actual = heat_solvers[alias](n, dt, end)
            expected = heat_reference[reference](n, dt, end)
            largest_heat_gap = max(largest_heat_gap, _compare(alias, actual, expected, end))

    largest_wave_gap = 0.0
    for n, dt, end, c in ((63, 0.006, 0.05, 1.0), (63, 1/64, 0.1, 1.0),
                          (31, 0.006, 0.023, 2.0), (31, 1.0, 1e-15, 1.0)):
        actual = wave_leapfrog_solve(n, dt, end, c)
        expected = wave_reference["wave_leapfrog"](n, dt, end, c)
        largest_wave_gap = max(largest_wave_gap, _compare("leapfrog", actual, expected, end))

    refinement, fits = separated_refinement()
    for fit in fits:
        group = [row for row in refinement if row["study"] == fit["study"]
                 and row["method"] == fit["method"]]
        scales = [row[fit["refined"]] for row in group]
        errors = [row[fit["norm"]] for row in group]
        pairwise = tools["pairwise_orders"](scales, errors)
        if abs(pairwise[-1] - fit["expected"]) > 0.05:
            raise AssertionError(f"CORE observed-order check disagrees for {fit}")

    print(f"CORE heat reference: max full-field difference {largest_heat_gap:.3e} (9 cases)")
    print(f"CORE wave reference: max full-field difference {largest_wave_gap:.3e} (4 cases)")
    print(f"CORE convergence tools: {len(fits)} groups passed")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path, help="folder with the five CORE Python files")
    parser.add_argument("--heat-scaffold", type=Path,
                        help="override the default filename if the browser renamed the download")
    args = parser.parse_args()
    validate(args.directory, heat_scaffold=args.heat_scaffold)


if __name__ == "__main__":
    main()
