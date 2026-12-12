"""Plotting helpers. All functions save a PNG and close the figure (no GUI needed)."""
from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import torch  # noqa: E402

from src.data.preprocessing import load_image, to_numpy_image  # noqa: E402
from src.degradation.optical_degradation import add_gaussian_noise, gaussian_blur  # noqa: E402
from src.utils.reproducibility import make_generator  # noqa: E402


def _save(fig, out) -> str:
    out = Path(out)
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, dpi=140, bbox_inches="tight")
    plt.close(fig)
    return str(out)


def _show(ax, img, title="", vmin=0.0, vmax=1.0, cmap=None):
    img = np.squeeze(img) if img.shape[-1] == 1 else img
    ax.imshow(img, cmap="gray" if img.ndim == 2 and cmap is None else cmap, vmin=vmin, vmax=vmax)
    ax.set_title(title, fontsize=8)
    ax.axis("off")


def plot_dataset_samples(paths, color, out, n=8, seed=0):
    rng = np.random.default_rng(seed)
    pick = [paths[i] for i in rng.choice(len(paths), size=min(n, len(paths)), replace=False)]
    cols = min(4, len(pick))
    rows = int(np.ceil(len(pick) / cols))
    fig, axes = plt.subplots(rows, cols, figsize=(3 * cols, 3 * rows), squeeze=False)
    for ax in axes.ravel():
        ax.axis("off")
    for ax, p in zip(axes.ravel(), pick):
        _show(ax, load_image(p, color), Path(p).name)
    return _save(fig, out)


def plot_dataset_stats(stats: pd.DataFrame, freqs, mean_spectrum, out_dir):
    out_dir = Path(out_dir)
    fig, axes = plt.subplots(2, 3, figsize=(14, 7))
    axes[0, 0].hist(stats["mean"], bins=30); axes[0, 0].set_title("Per-image mean intensity")
    axes[0, 1].hist(stats["std"], bins=30); axes[0, 1].set_title("Per-image std (RMS contrast)")
    axes[0, 2].hist(stats["mean_gradient"], bins=30); axes[0, 2].set_title("Mean gradient magnitude (edge content)")
    axes[1, 0].scatter(stats["width"], stats["height"], s=8); axes[1, 0].set_title("Image dimensions")
    axes[1, 0].set_xlabel("width (px)"); axes[1, 0].set_ylabel("height (px)")
    axes[1, 1].hist(stats["edge_fraction"], bins=30); axes[1, 1].set_title("Fraction of edge pixels (|grad| > 0.05)")
    axes[1, 2].loglog(freqs[1:], mean_spectrum[1:]); axes[1, 2].set_title("Mean radial power spectrum")
    axes[1, 2].set_xlabel("spatial frequency (cycles/pixel)"); axes[1, 2].set_ylabel("power")
    fig.tight_layout()
    return _save(fig, out_dir / "dataset_statistics.png")


def plot_otf(sigmas, out):
    f = np.linspace(0, 0.5, 200)
    fig, ax = plt.subplots(figsize=(5, 3.5))
    for s in sigmas:
        ax.plot(f, np.exp(-2 * np.pi ** 2 * s ** 2 * f ** 2), label=f"sigma_b = {s}")
    ax.set_xlabel("spatial frequency (cycles/pixel)"); ax.set_ylabel("|OTF|")
    ax.set_title("Gaussian PSF: transfer function"); ax.legend(); ax.grid(alpha=0.3)
    return _save(fig, out)


def plot_degradation_examples(x: torch.Tensor, sigma_b: float, sigma_n: float, out, seed=0):
    """x: (C, H, W). Shows original, blurred, noisy (no blur) and combined versions."""
    xb = x[None]
    g = make_generator(seed)
    blurred = gaussian_blur(xb, sigma_b)
    noisy = add_gaussian_noise(xb, sigma_n, g).clamp(0, 1)
    combined = add_gaussian_noise(blurred, sigma_n, g).clamp(0, 1)
    fig, axes = plt.subplots(1, 4, figsize=(14, 3.6))
    for ax, im, t in zip(axes, [xb, blurred, noisy, combined],
                         ["Original x", f"Blur only (sigma_b={sigma_b})", f"Noise only (sigma_n={sigma_n})",
                          "Blur + noise: y"]):
        _show(ax, to_numpy_image(im[0]), t)
    return _save(fig, out)


def plot_degradation_grid(x: torch.Tensor, blur_list, noise_list, out, seed=0):
    g = make_generator(seed)
    fig, axes = plt.subplots(len(blur_list), len(noise_list), figsize=(3 * len(noise_list), 3 * len(blur_list)),
                             squeeze=False)
    for i, sb in enumerate(blur_list):
        for j, sn in enumerate(noise_list):
            y = add_gaussian_noise(gaussian_blur(x[None], sb), sn, g).clamp(0, 1)
            _show(axes[i, j], to_numpy_image(y[0]), f"sigma_b={sb}, sigma_n={sn}")
    return _save(fig, out)


def plot_training_curves(history: pd.DataFrame, out, title=""):
    fig, axes = plt.subplots(1, 3, figsize=(15, 3.8))
    axes[0].plot(history["epoch"], history["train_loss"], label="train total loss")
    axes[0].plot(history["epoch"], history["train_rec"], "--", label="train reconstruction term")
    axes[0].plot(history["epoch"], history["val_mae"], label="validation MAE (vs clean)")
    axes[0].set_xlabel("epoch"); axes[0].set_title("Loss"); axes[0].legend(fontsize=7)
    axes[1].plot(history["epoch"], history["val_psnr"], label="val PSNR (dB)")
    axes[1].set_xlabel("epoch"); axes[1].set_title("Validation PSNR"); axes[1].grid(alpha=0.3)
    axes[2].plot(history["epoch"], history["lr"]); axes[2].set_xlabel("epoch"); axes[2].set_title("Learning rate")
    axes[2].set_yscale("log")
    fig.suptitle(title, fontsize=10)
    return _save(fig, out)


def plot_metric_by_level(summary: pd.DataFrame, metric: str, out, order=None):
    """Grouped bars: one group per degradation level, one bar per method; error bar = std over images."""
    levels = order or list(dict.fromkeys(summary["level"]))
    methods = list(dict.fromkeys(summary["method"]))
    fig, ax = plt.subplots(figsize=(1.3 * len(levels) + 3, 4.2))
    w = 0.8 / len(methods)
    for k, m in enumerate(methods):
        d = summary[summary["method"] == m].set_index("level").reindex(levels)
        ax.bar(np.arange(len(levels)) + k * w, d[f"{metric}_mean"], w, yerr=d[f"{metric}_std"], capsize=2, label=m)
    seen = summary.drop_duplicates("level").set_index("level")["seen"].reindex(levels)
    ax.set_xticks(np.arange(len(levels)) + 0.4 - w / 2)
    ax.set_xticklabels([l + ("" if s else "\n(unseen)") for l, s in zip(levels, seen)], rotation=30, ha="right",
                       fontsize=8)
    ax.set_ylabel(metric.upper()); ax.legend(fontsize=7); ax.grid(axis="y", alpha=0.3)
    ax.set_title(f"{metric.upper()} by degradation level (mean +- std over test images)")
    return _save(fig, out)


def plot_lambda_sweep(df: pd.DataFrame, out):
    """df columns: lam, val_psnr (mean), val_psnr_std. lam == 0 is Model A."""
    fig, ax = plt.subplots(figsize=(5, 3.6))
    d = df.sort_values("lam")
    ax.errorbar(range(len(d)), d["val_psnr"], yerr=d["val_psnr_std"], marker="o", capsize=3)
    ax.set_xticks(range(len(d))); ax.set_xticklabels([("A (0)" if l == 0 else str(l)) for l in d["lam"]])
    ax.set_xlabel("lambda (0 = Model A)"); ax.set_ylabel("best validation PSNR (dB)")
    ax.set_title("Effect of the data-consistency weight"); ax.grid(alpha=0.3)
    return _save(fig, out)


def plot_reconstruction_comparison(gt: torch.Tensor, outputs: dict, out, title=""):
    """gt: (C,H,W); outputs: name -> (C,H,W). Top row images, bottom row |error| maps with a shared scale."""
    names = ["ground truth"] + list(outputs)
    imgs = [gt] + [outputs[k] for k in outputs]
    errs = [(o - gt).abs().mean(0) for o in imgs[1:]]
    vmax = max(float(e.max()) for e in errs) or 1.0
    fig, axes = plt.subplots(2, len(imgs), figsize=(2.6 * len(imgs), 5.6), squeeze=False)
    for j, (n, im) in enumerate(zip(names, imgs)):
        _show(axes[0, j], to_numpy_image(im), n)
        if j == 0:
            axes[1, j].axis("off")
        else:
            axes[1, j].imshow(errs[j - 1].numpy(), cmap="magma", vmin=0, vmax=vmax)
            axes[1, j].set_title("|error|", fontsize=8); axes[1, j].axis("off")
    fig.suptitle(title, fontsize=9)
    return _save(fig, out)
