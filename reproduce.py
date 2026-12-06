"""Run all verification tests, regenerate CSV/NPZ evidence, and render figures in one command."""
import csv
from importlib.metadata import version
import json
from pathlib import Path
import platform
import subprocess
import sys
import tempfile

import numpy as np

from experiments import figures
from experiments import flux_study
from experiments import heat2d
from experiments import studies
from experiments import trajectory_spacetime as ts
from experiments import transfer
from experiments.readout import write_readout


ROOT = Path(__file__).resolve().parent


def write_table(path, rows):
    with path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=rows[0], lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def main():
    subprocess.run(
        [sys.executable, "-m", "unittest", "discover", "-s", "tests", "-v"],
        cwd=ROOT,
        check=True,
    )
    subprocess.run([sys.executable, "experiments/heat_baseline.py"], cwd=ROOT, check=True)

    dest = ROOT / "results"
    dest.mkdir(exist_ok=True)
    with tempfile.TemporaryDirectory(dir=dest) as tmp:
        out = Path(tmp)

        # Core 1D studies
        convergence = studies.convergence()
        stability = studies.stability()
        startup = studies.startup()
        cost, matched = studies.cost()
        validation = transfer.transfer()
        points, pulse = transfer.pulse()
        spike = transfer.positivity()
        overhead = transfer.controller_cost()

        # Adopted trajectory, space-time plateau, and Tutorial 10 benchmarks
        traj_cases, traj_steps, traj_timings = ts.trajectory_study()
        space_time = ts.space_time_study()
        tutorials = ts.tutorial_benchmarks()

        # Extension B: heat flux, curvature, H1 control, and regime atlas
        flux_profiles, flux_errors = flux_study.flux_diagnostics()
        flux_transfer = flux_study.flux_controller_transfer()
        atlas = flux_study.regime_atlas()

        # Extension A: 2D heat equation, Peaceman-Rachford ADI, and 2D scaling
        conv_2d = heat2d.convergence_2d()
        corner_2d = heat2d.corner_mode_2d()
        plate_2d_metrics, plate_2d_snaps = heat2d.plate_2d_study()
        transfer_2d, cost_2d = heat2d.transfer_and_cost_2d()

        tables = (
            ("convergence", convergence),
            ("stability", stability),
            ("startup", startup),
            ("cost_trials", cost),
            ("matched_cost", matched),
            ("transfer", validation),
            ("pulse_profiles", points),
            ("pulse_errors", pulse),
            ("positivity", spike),
            ("controller_cost", overhead),
            ("trajectory_cases", traj_cases),
            ("trajectory_steps", traj_steps),
            ("trajectory_timing", traj_timings),
            ("space_time", space_time),
            ("tutorial_benchmarks", tutorials),
            ("flux_profiles", flux_profiles),
            ("flux_errors", flux_errors),
            ("flux_transfer", flux_transfer),
            ("regime_atlas", atlas),
            ("convergence_2d", conv_2d),
            ("corner_mode_2d", corner_2d),
            ("plate_2d_errors", plate_2d_metrics),
            ("transfer_2d", transfer_2d),
            ("cost_2d", cost_2d),
        )
        for name, rows in tables:
            write_table(out / f"{name}.csv", rows)
        np.savez_compressed(out / "plate_2d_snapshots.npz", **plate_2d_snaps)

        # Render all figures and animations
        figures.convergence_figure(convergence, out / "convergence.png")
        figures.stability_figure(stability, out / "stability.png")
        figures.startup_figure(startup, out / "startup.png")
        figures.cost_figure(cost, matched, out / "cost.png")
        figures.pulse_figure(points, pulse, out / "pulse.png")
        figures.positivity_figure(spike, out / "positivity.png")
        figures.transfer_figure(validation, overhead, out / "transfer.png")
        figures.transient(out / "startup.gif")

        figures.trajectory_figure(traj_cases, traj_steps, traj_timings, out / "trajectory.png")
        figures.space_time_figure(space_time, out / "space_time.png")
        figures.flux_diagnostics_figure(flux_profiles, flux_errors, out / "flux_diagnostics.png")
        figures.flux_regime_figure(atlas, flux_transfer, out / "flux_regime.png")
        figures.corner_mode_2d_figure(corner_2d, out / "corner_mode_2d.png")
        figures.plate_2d_figure(plate_2d_metrics, plate_2d_snaps, out / "plate_2d.png")
        figures.cost_2d_figure(transfer_2d, cost_2d, out / "cost_2d.png")
        figures.plate_2d_animation(out / "plate_2d.gif")

        write_readout(
            out / "README.md",
            pulse=pulse,
            spike=spike,
            validation=validation,
            costs=overhead,
            matched=matched,
            convergence=convergence,
            traj_timings=traj_timings,
            space_time=space_time,
            tutorials=tutorials,
            flux_errors=flux_errors,
            flux_transfer=flux_transfer,
            plate_2d=plate_2d_metrics,
            transfer_2d=transfer_2d,
            cost_2d=cost_2d,
        )

        environment = dict(
            python=platform.python_version(),
            system=platform.system(),
            system_release=platform.release(),
            arch=platform.machine(),
            packages={p: version(p) for p in ("numpy", "scipy", "matplotlib", "Pillow")},
        )
        (out / "environment.json").write_text(json.dumps(environment, indent=2) + "\n", encoding="utf-8")

        for path in out.iterdir():
            path.replace(dest / path.name)

    print("Verified all 1D/2D studies, 24 CSV tables, 14 figures and 2 animations in", dest)


if __name__ == "__main__":
    main()
