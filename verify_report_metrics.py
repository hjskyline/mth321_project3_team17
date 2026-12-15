"""Reproducible helper verifying log-log slopes +/- SE and step-1 evolution residuals
cited in Team 17's MTH321 Project 3 Report.

Run from the repository root:
    python3 verify_report_metrics.py
"""
import csv
import math
from pathlib import Path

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


def main():
    with (RES / "convergence.csv").open(encoding="utf-8") as fh:
        rows = list(csv.DictReader(fh))
    print("1D convergence log-log fits (L2):")
    for study in ("space", "time"):
        for method in sorted(set(r["method"] for r in rows if r["study"] == study)):
            sub = [r for r in rows if r["study"] == study and r["method"] == method]
            xs = [float(r["h"] if study == "space" else r["dt"]) for r in sub]
            ys = [float(r["l2_error"]) for r in sub]
            s, se = ols_slope_se(xs, ys)
            print(f"  {study:5s} {method:10s}: {s:.5f} +/- {se:.2e}")

    with (RES / "convergence_2d.csv").open(encoding="utf-8") as fh:
        rows2 = list(csv.DictReader(fh))
    print("2D convergence log-log fits (L2):")
    for study in ("space", "time"):
        for method in sorted(set(r["method"] for r in rows2 if r["study"] == study)):
            sub = [r for r in rows2 if r["study"] == study and r["method"] == method]
            xs = [float(r["h"] if study == "space" else r["dt"]) for r in sub]
            ys = [float(r["l2_error"]) for r in sub]
            s, se = ols_slope_se(xs, ys)
            print(f"  {study:5s} {method:16s}: {s:.5f} +/- {se:.2e}")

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


if __name__ == "__main__":
    main()
