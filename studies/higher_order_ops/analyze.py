"""Generate CSV evidence."""

import argparse
import csv
from pathlib import Path
import tempfile

from experiments import studies, transfer as txfer

DEST = Path(__file__).resolve().parent / "results"


def infer_type(value: str):
    if value in ("True", "False"):
        return value == "True"
    if value.isdecimal():
        return int(value)
    try:
        return float(value)
    except ValueError as e:
        return value


def read_table(path):
    with path.open("r", newline="", encoding="utf-8") as stream:
        reader = csv.DictReader(stream)
        return [{k: infer_type(v) for k, v in r.items()} for r in reader]


def write_table(path, rows):
    with path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=rows[0], lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


ANALYSIS_SPEC = {
    "convergence": studies.convergence,
    "stability": studies.stability,
    "startup": studies.startup,
    ("cost_trials", "matched_cost"): studies.cost,
    "transfer": txfer.transfer,
    ("pulse_profiles", "pulse_errors"): txfer.pulse,
    "positivity": txfer.positivity,
    "controller_cost": txfer.controller_cost,
}


def main(substr: str = None):
    DEST.mkdir(exist_ok=True)
    with tempfile.TemporaryDirectory(dir=DEST) as tmp:
        tmp = Path(tmp)
        if substr is not None:
            want_matched = True
            if substr.startswith("^"):
                want_matched = False
                substr = substr[1:]
        for k, analyzer in ANALYSIS_SPEC.items():
            if substr is not None:
                if ((isinstance(k, str) and substr not in k) or (
                    isinstance(k, tuple) and not any(substr in n for n in k)
                )) == want_matched:
                    continue
            print("running", k, "study...")
            data = analyzer()

            if isinstance(k, str):
                name = k
                write_table(tmp / f"{name}.csv", data)
            else:
                for name, rows in zip(k, data):
                    write_table(tmp / f"{name}.csv", rows)

        for path in tmp.iterdir():
            path.replace(DEST / path.name)

    print("Wrote all tables into", DEST)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        prog="analyzer", description="runs some PDE analysis"
    )

    parser.add_argument("-s", "--substr", help="filters on substrings")
    parser.add_argument(
        "-l", "--list", help="lists analyses available and exits", action="store_true"
    )

    args = parser.parse_args()

    if args.list:
        print("\n".join(str(k) for k in ANALYSIS_SPEC.keys()))
        exit(0)

    main(args.substr)
