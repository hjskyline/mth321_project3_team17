import subprocess
import sys
import os
from pathlib import Path


# Get the project folder
project_dir = Path(__file__).resolve().parent

# List all scripts in the order they should be run
scripts = [
    "heat_solver.py",
    "verification.py",
    "diffusivity.py",
    "stability.py",
    "convergence.py",
    "cost.py",
    "important_figures.py",
]

# Save figures without opening plot windows
env = os.environ.copy()
env["MPLBACKEND"] = "Agg"

# Run each script separately
for script in scripts:

    print("\n" + "=" * 50, flush=True)
    print(f"Running {script}", flush=True)
    print("=" * 50, flush=True)

    # Stop if an experiment fails
    subprocess.run(
        [sys.executable, str(project_dir / script)],
        cwd=project_dir,
        env=env,
        check=True
    )

    print(f"{script} completed.", flush=True)


print("\nAll experiments completed successfully.")
print("Figures and CSV files are saved in results/.")
print("Summary figures are saved in figures/.")
