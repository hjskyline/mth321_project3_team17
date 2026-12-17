"""Run downloaded CORE drivers and cross-check against their references."""

import argparse
import ast
from functools import partial
from pathlib import Path
import runpy
import sys

import numpy as np

from .experiments import (WEEK10_FINAL_TIME, WEEK10_INTERVALS, WEEK10_STEPSIZES,
                          separated_refinement)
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
    directory = Path(directory).resolve()
    original_path = sys.path.copy()
    try:
        # The downloaded drivers import convergence_tools as a sibling module.
        if str(directory) not in sys.path:
            sys.path.insert(0, str(directory))
        _validate_scaffolds(directory, heat_scaffold)
    finally:
        sys.path[:] = original_path


def _validate_scaffolds(directory, heat_scaffold):
    heat_path = heat_scaffold or directory / "heat_equation_skeleton.py"
    wave_path = directory / "hyperbolic_skeleton.py"
    heat_sources = runpy.run_path(str(heat_path))
    wave_sources = runpy.run_path(str(wave_path))
    heat_reference = runpy.run_path(str(directory / "heat_equation_reference.py"))
    wave_reference = runpy.run_path(str(directory / "hyperbolic_reference.py"))
    tools = runpy.run_path(str(directory / "convergence_tools.py"))

    heat_names = {"ftcs": "ftcs", "be": "backward_euler", "cn": "crank_nicolson"}
    heat_solvers = {f"solve_{name}": partial(_heat_adapter, method, heat_sources["initial_data"])
                    for method, name in heat_names.items()}
    _course_driver(heat_path, heat_sources, heat_solvers)
    _course_driver(wave_path, wave_sources, {"leapfrog_wave_step": leapfrog_wave_step,
                                           "wave_leapfrog_solve": wave_leapfrog_solve})

    largest_heat_gap = 0.0
    for method, reference in heat_names.items():
        alias = f"solve_{reference}"
        baseline = (WEEK10_INTERVALS - 1, WEEK10_STEPSIZES[method], WEEK10_FINAL_TIME)
        for n, dt, end in (baseline, (31, 0.00037, 0.023), (31, 0.01, 1e-15)):
            actual = heat_solvers[alias](n, dt, end)
            expected = heat_reference[reference](n, dt, end)
            largest_heat_gap = max(largest_heat_gap, _compare(alias, actual, expected, end))

    largest_wave_gap = 0.0
    for n, dt, end, c in ((63, 0.006, 0.05, 1.0), (63, 1/64, 0.1, 1.0),
                          (31, 0.006, 0.023, 2.0), (31, 1.0, 1e-15, 1.0)):
        actual = wave_leapfrog_solve(n, dt, end, c)
        expected = wave_reference["wave_leapfrog"](n, dt, end, c)
        largest_wave_gap = max(largest_wave_gap, _compare("leapfrog", actual, expected, end))

    _, fits = separated_refinement(pairwise_orders=tools["pairwise_orders"])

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
