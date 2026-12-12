"""Phase 4 figures: OTF curves, original/blur/noise/combined example, and a blur x noise grid for one image."""
import _bootstrap  # noqa: F401
import argparse
from pathlib import Path

from src.data.preprocessing import load_image, center_crop, to_tensor
from src.utils import visualization as viz


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--image", required=True)
    ap.add_argument("--color", default="grayscale")
    ap.add_argument("--crop", type=int, default=256)
    ap.add_argument("--sigma-b", type=float, default=2.0)
    ap.add_argument("--sigma-n", type=float, default=0.05)
    ap.add_argument("--out", default="results/figures/degradation")
    a = ap.parse_args()
    x = to_tensor(center_crop(load_image(a.image, a.color), a.crop))
    out = Path(a.out)
    viz.plot_otf([0.5, 1.0, 2.0, 3.0], out / "otf_gaussian_psf.png")
    viz.plot_degradation_examples(x, a.sigma_b, a.sigma_n, out / "degradation_example.png")
    viz.plot_degradation_grid(x, [0.0, 1.0, 2.0, 3.0], [0.0, 0.03, 0.08], out / "degradation_grid.png")
    print("saved figures to", out)


if __name__ == "__main__":
    main()
