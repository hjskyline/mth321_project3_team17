"""Generate clean, focused panel crops for Team 17's 16:9 Beamer slides.

Reads regenerated figures from `results/` (and optional variable-kappa figures
if placed in `results/variable_kappa/`) and saves crops to `presentation_scripts/crops/`.
"""
from pathlib import Path
from PIL import Image, ImageChops

SCRIPT_DIR = Path(__file__).resolve().parent
RES = SCRIPT_DIR.parent / "results"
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
    if not src.exists():
        print(f"[skip] {src.name} not present on this branch")
        return
    im = Image.open(src).convert("RGB")
    w, h = im.size
    x0, y0, x1, y1 = int(w * box[0]), int(h * box[1]), int(w * box[2]), int(h * box[3])
    cropped = trim_white(im.crop((x0, y0, x1, y1)), pad=pad)
    out_path = OUT / dst_name
    cropped.save(out_path)
    print(f"{dst_name:32s} -> {cropped.width:4d} x {cropped.height:4d} (aspect {cropped.width/cropped.height:.2f})")


def main() -> None:
    # Slide 2: Core verification panels
    crop_frac(RES / "convergence.png", (0.00, 0.08, 0.492, 1.00), "s2_conv_space.png")
    crop_frac(RES / "convergence.png", (0.495, 0.08, 1.00, 1.00), "s2_conv_time.png")
    crop_frac(RES / "stability.png",   (0.00, 0.08, 0.488, 1.00), "s2_stab_ftcs.png")

    # Slide 3: 1D physical failure & spectral control
    crop_frac(RES / "pulse.png",      (0.00, 0.08, 0.492, 0.942), "s3_pulse_left.png")
    crop_frac(RES / "positivity.png", (0.00, 0.08, 0.492, 0.942), "s3_positivity_left.png")
    crop_frac(RES / "transfer.png",   (0.515, 0.08, 1.00, 1.00), "s3_transfer_solves.png")

    # Slide 4: Trajectory counterexample & Giles-Carter flux trap
    crop_frac(RES / "trajectory.png",       (0.00, 0.08, 0.505, 0.945), "s4_traj_sine.png")
    crop_frac(RES / "flux_diagnostics.png", (0.00, 0.038, 0.495, 0.653), "s4_flux_tent_pair.png")
    crop_frac(RES / "flux_regime.png",      (0.733, 0.075, 1.00, 1.00), "s4_flux_bars.png")

    # Slide 5: 2D ADI corner mode & 2D Hot Cross plate
    crop_frac(RES / "corner_mode_2d.png", (0.505, 0.085, 1.00, 1.00), "s5_corner_diag.png")
    crop_frac(RES / "plate_2d.png",       (0.00, 0.048, 1.00, 1.00), "s5_plate_2d_clean.png")

    # Slide 6: 2D control & 21.5x speedup
    crop_frac(RES / "cost_2d.png", (0.00, 0.072, 1.00, 1.00), "s6_cost_2d_clean.png")


if __name__ == "__main__":
    main()
