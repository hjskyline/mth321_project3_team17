"""Generate clean, focused panel crops for Team 17's 16:9 Beamer slides.

Reads the regenerated report/study figures from `studies/` and saves cropped
panels into `presentation_scripts/crops/`.
"""
from pathlib import Path
from PIL import Image, ImageChops

SCRIPT_DIR = Path(__file__).resolve().parent
REPO_ROOT = SCRIPT_DIR.parent
CORE_RES = REPO_ROOT / "studies" / "core_1d_2d" / "results"
VARK_FIG = REPO_ROOT / "studies" / "variable_kappa" / "figures"
OUT = SCRIPT_DIR / "crops"
OUT.mkdir(parents=True, exist_ok=True)


def trim_white(im: Image.Image, pad: int = 8) -> Image.Image:
    """Trim pure-white borders while preserving a small uniform padding."""
    bg = Image.new("RGB", im.size, (255, 255, 255))
    rgb = im.convert("RGB")
    diff = ImageChops.difference(rgb, bg)
    bbox = diff.getbbox()
    if not bbox:
        return rgb
    x0, y0, x1, y1 = bbox
    x0 = max(0, x0 - pad)
    y0 = max(0, y0 - pad)
    x1 = min(rgb.width, x1 + pad)
    y1 = min(rgb.height, y1 + pad)
    return rgb.crop((x0, y0, x1, y1))


def crop_frac(src: Path, box: tuple[float, float, float, float], dst_name: str, pad: int = 8) -> None:
    im = Image.open(src).convert("RGB")
    w, h = im.size
    x0, y0, x1, y1 = int(w * box[0]), int(h * box[1]), int(w * box[2]), int(h * box[3])
    cropped = trim_white(im.crop((x0, y0, x1, y1)), pad=pad)
    out_path = OUT / dst_name
    cropped.save(out_path)
    print(f"{dst_name:32s} -> {cropped.width:4d} x {cropped.height:4d} (aspect {cropped.width/cropped.height:.2f})")


def main() -> None:
    # Slide 2: Core verification panels
    crop_frac(CORE_RES / "convergence.png", (0.00, 0.08, 0.492, 1.00), "s2_conv_space.png")
    crop_frac(CORE_RES / "convergence.png", (0.495, 0.08, 1.00, 1.00), "s2_conv_time.png")
    crop_frac(CORE_RES / "stability.png",   (0.00, 0.08, 0.488, 1.00), "s2_stab_ftcs.png")

    # Slide 3: 1D physical failure & spectral control
    crop_frac(CORE_RES / "pulse.png",      (0.00, 0.08, 0.492, 0.942), "s3_pulse_left.png")
    crop_frac(CORE_RES / "positivity.png", (0.00, 0.08, 0.492, 0.942), "s3_positivity_left.png")
    crop_frac(CORE_RES / "transfer.png",   (0.515, 0.08, 1.00, 1.00), "s3_transfer_solves.png")

    # Slide 4: Trajectory counterexample & Giles-Carter flux trap
    crop_frac(CORE_RES / "trajectory.png",       (0.00, 0.08, 0.505, 0.945), "s4_traj_sine.png")
    crop_frac(CORE_RES / "flux_diagnostics.png", (0.00, 0.038, 0.495, 0.653), "s4_flux_tent_pair.png")
    crop_frac(CORE_RES / "flux_regime.png",      (0.733, 0.075, 1.00, 1.00), "s4_flux_bars.png")

    # Slide 5: 2D ADI corner mode & 2D Hot Cross plate
    crop_frac(CORE_RES / "corner_mode_2d.png", (0.505, 0.085, 1.00, 1.00), "s5_corner_diag.png")
    crop_frac(CORE_RES / "plate_2d.png",       (0.00, 0.048, 1.00, 1.00), "s5_plate_2d_clean.png")

    # Slide 6: 2D control & 21.5x speedup
    crop_frac(CORE_RES / "cost_2d.png", (0.00, 0.072, 1.00, 1.00), "s6_cost_2d_clean.png")

    # Slide 7-8: Variable-kappa summary panels
    crop_frac(VARK_FIG / "stability_accuracy.png", (0.00, 0.08, 1.00, 1.00), "s7_yux_stab_conv.png")
    crop_frac(VARK_FIG / "physical_behaviour.png", (0.00, 0.06, 0.525, 1.00), "s9_yux_profiles.png")
    crop_frac(VARK_FIG / "cost_efficiency.png",    (0.335, 0.08, 0.658, 0.935), "s9_yux_steps.png")
    crop_frac(VARK_FIG / "cost_efficiency.png",    (0.664, 0.08, 1.00, 0.935), "s9_yux_runtime.png")


if __name__ == "__main__":
    main()
