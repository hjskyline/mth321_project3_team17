"""Test the methods and regenerate the tables and figure in one command."""

import argparse
import csv
from pathlib import Path
import unittest

from heat_project import experiments, plots, wave


ROOT = Path(__file__).resolve().parent


def write_table(path, rows):
    with path.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=ROOT / "results",
                        help="directory for regenerated CSV tables and figure")
    options = parser.parse_args()

    tests = unittest.defaultTestLoader.discover(str(ROOT / "tests"))
    if not unittest.TextTestRunner(verbosity=1).run(tests).wasSuccessful():
        raise SystemExit(1)

    baseline = experiments.baseline()
    stable_modes = experiments.stability()
    clinic, suppression = experiments.cn_clinic()
    bounds = experiments.maximum_principle()
    convergence, fits = experiments.separated_refinement()
    cost_trials, matched = experiments.matched_accuracy()
    waves = wave.startup_study()

    options.output.mkdir(parents=True, exist_ok=True)
    tables = {"week10_baseline": baseline, "ftcs_cn_stability": stable_modes,
              "week11_cn_clinic": clinic, "week11_wave_startup": waves,
              "week12_maximum_principle": bounds, "separated_errors": convergence,
              "loglog_fits": fits, "cost_trials": cost_trials, "matched_accuracy": matched}
    for name, table in tables.items():
        write_table(options.output / f"{name}.csv", table)
    plots.summary(stable_modes, clinic, convergence, options.output / "experiment_summary.png")

    for row in baseline:
        if row["T"] == experiments.WEEK10_FINAL_TIME:
            print(f"Week 10 {row['method'].upper():4} midpoint={row['midpoint']:.4f}, "
                  f"L_inf={row['linf_error']:.3e} PASS")
    print(f"Week 11 r=5 Rannacher/CN first-step |highest mode|={suppression:.5f}")
    for row in waves:
        if row["steps"] == 8:
            print(f"Week 11 wave {row['startup']:6} midpoint={row['midpoint']:.4f}")
    stressed = next(row for row in bounds if row["case"] == "spike" and row["r"] == 0.51)
    print(f"Week 12 supercritical spike min={stressed['min_u']:.3g}; "
          f"first violation at step {stressed['first_bad_step']}")
    for row in fits:
        if row["norm"] == "l2_error":
            print(f"{row['study'].capitalize()} {row['method']:12} fitted L2 order={row['slope']:.5f}")
    for row in matched:
        print(f"Matched target {row['target']:.0e}: {row['method'].upper():4} "
              f"steps={row['steps']:4}, error={row['linf_time_error']:.3e}, "
              f"median={row['median_ms']:.3f} ms")
    print(f"Wrote {len(tables)} tables and one figure to {options.output}")


if __name__ == "__main__":
    main()
