"""Reconstruct one image with a trained model.

  --simulate SIGMA_B SIGMA_N   degrade a clean image first (and report PSNR/SSIM against it)
  (without --simulate the input is treated as an already degraded image)
"""
import _bootstrap  # noqa: F401
import argparse
from pathlib import Path

import numpy as np
import torch
from PIL import Image

from src.data.preprocessing import load_image, to_numpy_image, to_tensor
from src.degradation.optical_degradation import degrade
from src.evaluation.evaluate import load_model
from src.evaluation.metrics import psnr, ssim
from src.utils.reproducibility import get_device, make_generator


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--input", required=True)
    ap.add_argument("--output", default="results/reconstruction.png")
    ap.add_argument("--simulate", nargs=2, type=float, metavar=("SIGMA_B", "SIGMA_N"), default=None)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--device", default="auto")
    args = ap.parse_args()

    dev = get_device(args.device)
    model, ckpt = load_model(args.ckpt, dev)
    color = "grayscale" if ckpt["model_config"]["in_channels"] == 1 else "rgb"
    x = to_tensor(load_image(args.input, color))[None]
    if args.simulate:
        y = degrade(x, args.simulate[0], args.simulate[1], generator=make_generator(args.seed))
    else:
        y = x
    with torch.no_grad():
        out = model(y.to(dev)).cpu().clamp(0, 1)
    if args.simulate:
        print(f"degraded: PSNR {float(psnr(y, x)):.2f} dB, SSIM {float(ssim(y, x)):.4f}")
        print(f"restored: PSNR {float(psnr(out, x)):.2f} dB, SSIM {float(ssim(out, x)):.4f}")
    panels = [to_numpy_image(t[0]) for t in ((x, y, out) if args.simulate else (y, out))]
    img = (np.concatenate(panels, axis=1) * 255).round().astype(np.uint8)
    img = img[..., 0] if img.shape[-1] == 1 else img
    Path(args.output).parent.mkdir(parents=True, exist_ok=True)
    Image.fromarray(img).save(args.output)
    print("saved", args.output, "(panels: " + ("clean | degraded | restored)" if args.simulate else "input | restored)"))


if __name__ == "__main__":
    main()
