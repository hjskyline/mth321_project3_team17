"""Reproducible helper verifying log-log slopes +/- SE and step-1 evolution residuals
cited in Team 17's MTH321 Project 3 Report.

Run from the repository root:
    python3 verify_report_metrics.py
"""
import csv
import math
from pathlib import Path

from studies.core_crosscheck.heat_project import heat

ROOT = Path(__file__).resolve().parent
RES = ROOT / "studies" / "core_1d_2d" / "results"


def ols_slope_se(xs, ys):
    lx = [math.log(x) for x in xs]
    ly = [math.log(y) for y in ys]
    n = len(lx)
    mx = sum(lx) / n
    my = sum(ly) / n
    sxx = sum((a - mx) ** 2 for a in lx)
    sxy = sum((a - mx) * (b - my) for a, b in zip(lx, ly))
    slope = sxy / sxx
    intercept = my - slope * mx
    rss = sum((b - (intercept + slope * a)) ** 2 for a, b in zip(lx, ly))
    se = math.sqrt(rss / (n - 2) / sxx) if n > 2 else 0.0
    return slope, se


def apply_L(u, h):
    n = len(u)
    inv_h2 = 1.0 / (h * h)
    return [
        ((u[i - 1] if i > 0 else 0.0) - 2.0 * u[i] + (u[i + 1] if i < n - 1 else 0.0)) * inv_h2
        for i in range(n)
    ]


def thomas(a, b, c, d):
    n = len(d)
    cp = [0.0] * n
    dp = [0.0] * n
    cp[0] = c[0] / b[0]
    dp[0] = d[0] / b[0]
    for i in range(1, n):
        denom = b[i] - a[i] * cp[i - 1]
        cp[i] = (c[i] / denom) if i < n - 1 else 0.0
        dp[i] = (d[i] - a[i] * dp[i - 1]) / denom
    x = [0.0] * n
    x[-1] = dp[-1]
    for i in range(n - 2, -1, -1):
        x[i] = dp[i] - cp[i] * x[i + 1]
    return x


def read_csv(path):
    with path.open(encoding="utf-8") as stream:
        return list(csv.DictReader(stream))


def check_fit(label, xs, errors, expected):
    slope, se = ols_slope_se(xs, errors)
    print(f"  {label:24s} {slope:.5f} +/- {se:.2e}")
    if not abs(slope - expected) <= 0.05:
        raise AssertionError(f"{label}: slope {slope} outside {expected} +/- 0.05")


def check_convergence():
    print("L2 log-log fits (slope +/- SE):")
    for name, filename, space, time in (
        ("1D", "convergence.csv", ("FTCS", "CN"), ("FTCS", "CN", "Rannacher")),
        ("2D", "convergence_2d.csv", ("CN2D", "ADI"),
         ("CN2D", "ADI", "ADI-Rannacher", "ADI-Rannacher4q")),
    ):
        rows = read_csv(RES / filename)
        for study, axis, methods in (("space", "h", space), ("time", "dt", time)):
            for method in methods:
                series = [r for r in rows if r["study"] == study and r["method"] == method]
                levels = 3 if name == "2D" and study == "space" else 4
                if len(series) != levels:
                    raise AssertionError(f"{name} {study} {method}: expected {levels} levels")
                check_fit(f"{name} {study} {method}", [float(r[axis]) for r in series],
                          [float(r["l2_error"]) for r in series],
                          1 if study == "time" and method == "FTCS" else 2)

    # Independent solver and fixed-grid reference, separate from the main 1D CSV.
    initial = heat.sine_mode(32, 3)
    end = 0.05
    reference = heat.discrete_exact(initial, end)
    dts = [end / n for n in (128, 256, 512, 1024)]
    errors = [heat.l2(heat.solve(initial, dt, end, "be").final - reference) for dt in dts]
    check_fit("1D time BE (core)", dts, errors, 1)

    variable = ROOT / "studies" / "variable_kappa" / "results"
    for study, axis in (("spatial", "h"), ("temporal", "dt")):
        rows = read_csv(variable / f"{study}_convergence.csv")
        for method in ("FTCS", "CN"):
            series = [r for r in rows if r["Method"] == method]
            if len(series) != 4:
                raise AssertionError(f"Variable kappa {study} {method}: expected 4 levels")
            check_fit(f"kappa {study} {method}", [float(r[axis]) for r in series],
                      [float(r["L2 Error"]) for r in series],
                      1 if study == "temporal" and method == "FTCS" else 2)


def check_count(label, results, expected, total):
    passed = sum(results)
    print(f"{label}: {passed}/{len(results)}")
    if (passed, len(results)) != (expected, total):
        raise AssertionError(f"{label}: expected {expected}/{total}, got {passed}/{len(results)}")


def check_controllers():
    rows = read_csv(RES / "transfer.csv")
    check_count("1D transfer", [float(r["first_l2"]) <= float(r["tolerance"]) for r in rows], 81, 81)
    rows = read_csv(RES / "trajectory_cases.csv")
    for policy, expected in (("First only", 38), ("All outputs", 48)):
        results = []
        for r in rows:
            if r["policy"] == policy:
                passed = float(r["peak_error"]) <= float(r["tolerance"])
                if str(passed) != r["passed"]:
                    raise AssertionError(f"{policy}: inconsistent trajectory flag")
                results.append(passed)
        check_count(f"Trajectory {policy}", results, expected, 48)

    rows = read_csv(RES / "flux_transfer.csv")
    l2_passes = [float(r["l2_plan_h1_err"]) <= float(r["h1_tol"]) for r in rows]
    if any(str(ok) != r["l2_plan_passes_h1"] for ok, r in zip(l2_passes, rows)):
        raise AssertionError("Inconsistent H1 pass flag for L2 plan")
    check_count("Flux L2 plan", l2_passes, 37, 81)
    check_count("Flux H1 plan", [float(r["h1_plan_actual"]) <= float(r["h1_tol"]) for r in rows], 81, 81)
    rows = read_csv(RES / "transfer_2d.csv")
    check_count("2D transfer", [float(r["actual_l2"]) <= float(r["tolerance"]) for r in rows], 54, 54)


def check_residuals():
    # Time-discrete evolution residual vs elliptic residual (Visualization Guide Rule 5)
    M = 128
    h = 1.0 / M
    dt = 1.0 / 1024.0
    u0 = [math.sin(math.pi * (j + 1) * h) for j in range(M - 1)]
    r_be = dt / (h * h)
    u_be = thomas([-r_be] * (M - 1), [1.0 + 2.0 * r_be] * (M - 1), [-r_be] * (M - 1), u0)
    Lu_be = apply_L(u_be, h)
    res_be = max(abs((u_be[i] - u0[i]) / dt - Lu_be[i]) for i in range(M - 1))

    r_cn = 0.5 * dt / (h * h)
    Lu0 = apply_L(u0, h)
    rhs_cn = [u0[i] + 0.5 * dt * Lu0[i] for i in range(M - 1)]
    u_cn = thomas([-r_cn] * (M - 1), [1.0 + 2.0 * r_cn] * (M - 1), [-r_cn] * (M - 1), rhs_cn)
    Lu_cn = apply_L(u_cn, h)
    res_cn = max(abs((u_cn[i] - u0[i]) / dt - 0.5 * (Lu0[i] + Lu_cn[i])) for i in range(M - 1))
    ellip = max(abs(v) for v in Lu_cn)
    print(f"Step-1 BE evolution residual : {res_be:.3e}")
    print(f"Step-1 CN evolution residual : {res_cn:.3e}")
    print(f"Step-1 elliptic ||L_h U^1||  : {ellip:.3f}")
    if not (res_be < 1e-10 and res_cn < 1e-10):
        raise AssertionError(f"Step-1 residuals must be below 1e-10: BE={res_be}, CN={res_cn}")


def main():
    check_convergence()
    check_residuals()
    check_controllers()
    print("PASS: all convergence orders, step-1 residuals and controller pass counts verified.")


if __name__ == "__main__":
    main()
