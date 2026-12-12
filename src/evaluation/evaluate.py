"""Final evaluation on the held-out TEST images (or validation images for model selection).

Methods compared on identical degraded inputs (same noise realisation for every method):
  degraded            the observation y itself (no reconstruction)
  wiener              Wiener deconvolution, K tuned on VALIDATION images per degradation level
  richardson_lucy     RL deconvolution, iteration count tuned on VALIDATION images per level
  <model names>       trained networks (e.g. unet, physics)
Classical methods are given the TRUE blur sigma, which favours them; the networks are blind.
"""
from __future__ import annotations

import json
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from src.classical.deconvolution import richardson_lucy, wiener_deconvolve
from src.data.dataset import FixedCropDataset
from src.degradation.optical_degradation import DegradationSampler, degrade
from src.evaluation.metrics import all_metrics, psnr
from src.models.unet import UNet, count_parameters
from src.utils import visualization as viz
from src.utils.reproducibility import make_generator


def load_model(ckpt_path, device) -> tuple[UNet, dict]:
    """Load a checkpoint of Model A or B. Both have identical weights layout, so a plain UNet is built."""
    ckpt = torch.load(ckpt_path, map_location=device, weights_only=True)
    model = UNet(**ckpt["model_config"]).to(device)
    model.load_state_dict(ckpt["model_state"])
    return model.eval(), ckpt


def _sync(device):
    if device.type == "cuda":
        torch.cuda.synchronize()


def _make_y(x, level, cfg, seed, radius):
    return degrade(x, level["blur_sigma"], level["noise_sigma"], generator=make_generator(seed),
                   clip=cfg["degradation"]["clip"], radius=radius)


def tune_classical(cfg: dict, val_paths, level: dict, radius: int) -> dict:
    """Pick Wiener K and RL iterations by mean PSNR on validation images (never on test images)."""
    e, d = cfg["evaluation"], cfg["data"]
    ds = FixedCropDataset(val_paths[: e["tune_max_images"]], d["val_crop"], d["color"])
    sb = level["blur_sigma"]
    if sb <= 1e-3:
        return {"wiener_K": None, "rl_iterations": None}
    xs = [ds[i][None] for i in range(len(ds))]
    ys = [_make_y(x, level, cfg, e["val_seed"] + i, radius) for i, x in enumerate(xs)]
    best_k = max(e["wiener_K"], key=lambda K: np.mean([float(psnr(wiener_deconvolve(y, sb, K), x)) for x, y in zip(xs, ys)]))
    best_it = max(e["rl_iterations"], key=lambda n: np.mean([float(psnr(richardson_lucy(y, sb, n), x)) for x, y in zip(xs, ys)]))
    return {"wiener_K": best_k, "rl_iterations": best_it}


def bootstrap_ci(diff: np.ndarray, n: int, seed: int = 0) -> tuple[float, float]:
    rng = np.random.default_rng(seed)
    means = rng.choice(diff, size=(n, len(diff)), replace=True).mean(axis=1)
    return float(np.percentile(means, 2.5)), float(np.percentile(means, 97.5))


def paired_comparison(per_image: pd.DataFrame, a: str, b: str, n_boot: int) -> pd.DataFrame:
    """Per-level and overall paired difference (b - a) with a 95% bootstrap CI over test images."""
    rows = []
    groups = [(lv, g) for lv, g in per_image.groupby("level", sort=False)] + [("ALL", per_image)]
    for lv, g in groups:
        pa = g[g.method == a].set_index(["level", "image"])
        pb = g[g.method == b].set_index(["level", "image"])
        for metric in ("psnr", "ssim"):
            diff = (pb[metric] - pa[metric]).to_numpy()
            lo, hi = bootstrap_ci(diff, n_boot)
            rows.append({"level": lv, "metric": metric, f"{b}_minus_{a}_mean": diff.mean(), "ci95_low": lo,
                         "ci95_high": hi, "frac_images_improved": float((diff > 0).mean()), "n_images": len(diff)})
    return pd.DataFrame(rows)


def summarize(per_image: pd.DataFrame) -> pd.DataFrame:
    g = per_image.groupby(["level", "seen", "sigma_b", "sigma_n", "method"], sort=False)
    out = g.agg(psnr_mean=("psnr", "mean"), psnr_std=("psnr", "std"), psnr_median=("psnr", "median"),
                ssim_mean=("ssim", "mean"), ssim_std=("ssim", "std"), mae_mean=("mae", "mean"),
                mae_std=("mae", "std"), mse_mean=("mse", "mean"), time_ms_mean=("time_ms", "mean")).reset_index()
    return out


def run_evaluation(cfg: dict, splits: dict, models: dict[str, str], device: torch.device, out_dir, fig_dir=None,
                   split: str = "test", n_examples: int = 2) -> dict:
    """Evaluate every method at every level in cfg['evaluation']['levels'] and write CSV/JSON/figures."""
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    fig_dir = Path(fig_dir) if fig_dir else None
    e, d = cfg["evaluation"], cfg["data"]
    sampler = DegradationSampler.from_config(cfg)
    radius = max(sampler.max_radius, max(1, int(np.ceil(3 * max(l["blur_sigma"] for l in e["levels"])))))
    loaded = {name: load_model(p, device)[0] for name, p in models.items()}
    info = {name: {"checkpoint": str(p), "parameters": count_parameters(loaded[name])} for name, p in models.items()}
    crop = d["test_crop"] if split == "test" else d["val_crop"]
    ds = FixedCropDataset(splits[split], crop, d["color"])
    base_seed = e["test_seed"] if split == "test" else e["val_seed"] + 10_000
    rows, tuned = [], {}

    # warm-up so first-call overhead does not distort timing
    with torch.no_grad():
        for m in loaded.values():
            m(ds[0][None].to(device))

    for li, level in enumerate(e["levels"]):
        sb, sn = level["blur_sigma"], level["noise_sigma"]
        seen = sampler.is_seen(sb, sn)
        tuned[level["name"]] = tune_classical(cfg, splits["val"], level, radius)
        K, n_it = tuned[level["name"]]["wiener_K"], tuned[level["name"]]["rl_iterations"]
        methods = {"degraded": lambda y: y,
                   "wiener": (lambda y: wiener_deconvolve(y, sb, K)) if K else (lambda y: y),
                   "richardson_lucy": (lambda y: richardson_lucy(y, sb, n_it)) if n_it else (lambda y: y)}
        for name, model in loaded.items():
            methods[name] = (lambda m: lambda y: m(y.to(device)).cpu())(model)
        for i in range(len(ds)):
            x = ds[i][None]
            y = _make_y(x, level, cfg, base_seed + 1000 * li + i, radius)
            outputs = {}
            for mname, fn in methods.items():
                with torch.no_grad():
                    _sync(device)
                    t0 = time.perf_counter()
                    out = fn(y)
                    _sync(device)
                    dt = (time.perf_counter() - t0) * 1000
                outputs[mname] = out.clamp(0, 1)
                m = all_metrics(outputs[mname], x)
                rows.append({"level": level["name"], "seen": seen, "sigma_b": sb, "sigma_n": sn,
                             "image": Path(splits[split][i]).name, "method": mname, "time_ms": dt,
                             **{k: float(v[0]) for k, v in m.items()}})
            if fig_dir and i < n_examples:
                viz.plot_reconstruction_comparison(
                    x[0], {k: v[0] for k, v in outputs.items()}, fig_dir / f"examples_{level['name']}_{i}.png",
                    title=f"{level['name']} (sigma_b={sb}, sigma_n={sn}), {Path(splits[split][i]).name}")

    per_image = pd.DataFrame(rows)
    summary = summarize(per_image)
    per_image.to_csv(out_dir / "per_image.csv", index=False)
    summary.to_csv(out_dir / "summary.csv", index=False)
    seen_summary = per_image.groupby(["seen", "method"], sort=False).agg(
        psnr_mean=("psnr", "mean"), ssim_mean=("ssim", "mean"), mae_mean=("mae", "mean")).reset_index()
    seen_summary.to_csv(out_dir / "summary_seen_vs_unseen.csv", index=False)
    with open(out_dir / "classical_tuning.json", "w") as f:
        json.dump(tuned, f, indent=2)
    with open(out_dir / "models.json", "w") as f:
        json.dump(info, f, indent=2)
    paired = None
    if "unet" in loaded and "physics" in loaded:
        paired = paired_comparison(per_image, "unet", "physics", e["bootstrap_samples"])
        paired.to_csv(out_dir / "paired_unet_vs_physics.csv", index=False)
    if fig_dir:
        for metric in ("psnr", "ssim"):
            viz.plot_metric_by_level(summary, metric, fig_dir / f"{metric}_by_level.png")
    return {"per_image": per_image, "summary": summary, "paired": paired, "tuned": tuned, "models": info}
