"""Unified single-command runner for Team 17 — MTH321 Project 3 (Heat Equation IBVP).

Runs all four team study modules, executes every unit test suite, regenerates 19
experimental figures, stages the Figure B.1 schematic and verifies report metrics.

Usage:
    python3 run_all.py
"""
from __future__ import annotations

import os
import shutil
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
STUDIES = ROOT / "studies"
FIG_OUT = ROOT / "figures"

FIGURE_MAP: list[tuple[Path, str]] = [
    (STUDIES / "core_1d_2d" / "results" / "convergence.png",        "fig01_convergence_1d.png"),
    (STUDIES / "core_1d_2d" / "results" / "stability.png",          "fig02_stability_1d.png"),
    (STUDIES / "core_1d_2d" / "results" / "pulse.png",              "fig03_pulse_1d.png"),
    (STUDIES / "core_1d_2d" / "results" / "positivity.png",         "fig04_positivity_1d.png"),
    (STUDIES / "core_1d_2d" / "results" / "transfer.png",           "fig05_transfer_1d.png"),
    (STUDIES / "core_1d_2d" / "results" / "cost.png",               "fig06_cost_1d.png"),
    (STUDIES / "core_1d_2d" / "results" / "trajectory.png",         "fig07_trajectory_1d.png"),
    (STUDIES / "core_1d_2d" / "results" / "space_time.png",         "fig08_spacetime_floor.png"),
    (STUDIES / "core_1d_2d" / "results" / "flux_diagnostics.png",   "fig09_flux_diagnostics.png"),
    (STUDIES / "core_1d_2d" / "results" / "flux_regime.png",        "fig10_flux_regime.png"),
    (STUDIES / "core_1d_2d" / "results" / "corner_mode_2d.png",     "fig11_corner_mode_2d.png"),
    (STUDIES / "core_1d_2d" / "results" / "plate_2d.png",           "fig12_plate_2d.png"),
    (STUDIES / "core_1d_2d" / "results" / "cost_2d.png",            "fig13_cost_2d.png"),
    (STUDIES / "variable_kappa" / "figures" / "stability_accuracy.png", "fig14_varkappa_stab_conv.png"),
    (STUDIES / "variable_kappa" / "figures" / "physical_behaviour.png", "fig15_varkappa_physics.png"),
    (STUDIES / "variable_kappa" / "figures" / "cost_efficiency.png",    "fig16_varkappa_cost.png"),
    (STUDIES / "higher_order_ops" / "results" / "ode_stab_conv.png",    "fig17_ode_stab_conv.png"),
    (STUDIES / "higher_order_ops" / "results" / "ode_pulse_cost.png",   "fig18_ode_pulse_cost.png"),
    (STUDIES / "higher_order_ops" / "results" / "laplacian_9pt.png",    "fig19_laplacian_9pt.png"),
]


def run_step(title: str, cmd: list[str], cwd: Path) -> None:
    print(f"\n{'=' * 72}\n[STEP] {title}\n{'=' * 72}", flush=True)
    env = os.environ.copy()
    env["MPLBACKEND"] = "Agg"
    subprocess.run(cmd, cwd=cwd, env=env, check=True)


def main() -> None:
    py = sys.executable

    # 1. Core 1D, Tutorial 10, spectral control (L2/H1/trajectory), and 2D ADI
    run_step(
        "1/5 Core 1D/2D heat solvers, spectral startup control, and 20 unit tests",
        [py, "run_all.py"],
        STUDIES / "core_1d_2d",
    )

    # 2. Independent dual-code CORE scaffold cross-check & Week 10-12 tests
    run_step(
        "2/5 Independent solver tests & Week 10-12 checks",
        [py, "run_all.py"],
        STUDIES / "core_crosscheck",
    )

    # 3. Variable diffusivity kappa(x) = 1 + alpha*x extension
    run_step(
        "3/5 Variable diffusivity kappa(x) = 1 + alpha*x stability, physics & cost",
        [py, "run_all.py"],
        STUDIES / "variable_kappa",
    )

    # 4. Higher-order MoL ODE solvers, n-D operator unit tests & extension figures
    run_step(
        "4/5 Higher-order MoL ODE solvers & n-D operator unit tests",
        [py, "-m", "unittest", "discover", "-s", "tests", "-v"],
        STUDIES / "higher_order_ops",
    )
    run_step(
        "4b/5 Generate higher-order ODE & 2D 9-point isotropic Laplacian figures",
        [py, "generate_extension_figures.py"],
        STUDIES / "higher_order_ops",
    )

    # 5. Stage all 19 regenerated report figures & verify report metrics
    FIG_OUT.mkdir(parents=True, exist_ok=True)
    missing: list[str] = []
    for src, dst_name in FIGURE_MAP:
        if not src.exists() or src.stat().st_size == 0:
            missing.append(str(src))
        else:
            shutil.copy2(src, FIG_OUT / dst_name)
    if missing:
        raise RuntimeError(f"Missing regenerated figures: {missing}")

    # Figure B.1 is a static 3D schematic asset. Preserve the original PNG verbatim.
    schematic = STUDIES / "higher_order_ops" / "assets" / "fig20_laplacian_19pt.png"
    shutil.copy2(schematic, FIG_OUT / schematic.name)

    run_step(
        "5/5 Verify convergence, step-1 evolution residuals and controller pass counts",
        [py, "verify_report_metrics.py"],
        ROOT,
    )

    print(
        f"\nALL DONE: Regenerated {len(FIGURE_MAP)} experimental figures and staged Figure B.1 "
        f"in {FIG_OUT} with zero failures.",
        flush=True,
    )


if __name__ == "__main__":
    main()
