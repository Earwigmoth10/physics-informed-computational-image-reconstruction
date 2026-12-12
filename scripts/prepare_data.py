"""Phase 2 + 3: verify the dataset, analyse it, and create image-level train/val/test splits.

Usage: python scripts/prepare_data.py --config configs/config.yaml [--raw-dir PATH]
Outputs: data/processed/splits.json, results/metrics/dataset_report.json, results/figures/dataset/*.png
"""
import _bootstrap  # noqa: F401
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from src.data.analysis import image_statistics, radial_power_spectrum
from src.data.dataset import assert_no_leakage, save_splits, split_paths
from src.data.integrity import find_duplicates, find_images, verify_images
from src.data.preprocessing import load_image
from src.utils import visualization as viz
from src.utils.reproducibility import load_config


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/config.yaml")
    ap.add_argument("--raw-dir", default=None, help="override data.raw_dir")
    ap.add_argument("--no-duplicates", action="store_true", help="skip the (slower) duplicate check")
    args = ap.parse_args()
    cfg = load_config(args.config)
    d = cfg["data"]
    raw = Path(args.raw_dir or d["raw_dir"])

    paths = find_images(raw, d["extensions"])
    print(f"found {len(paths)} image files under {raw}")
    ver = verify_images(paths)
    good = [Path(r["path"]) for r in ver["records"]]
    print(f"readable: {len(good)}, corrupted: {len(ver['corrupted'])}, formats: {ver['formats']}, modes: {ver['modes']}")
    if ver["corrupted"]:
        print("WARNING corrupted files are excluded:", [c["path"] for c in ver["corrupted"]])
    dims = pd.DataFrame(ver["records"])
    dup = {"exact_duplicates": [], "near_duplicates": []} if args.no_duplicates else find_duplicates(good)
    print(f"exact duplicates: {len(dup['exact_duplicates'])}, near-duplicate pairs: {len(dup['near_duplicates'])}")
    # exact duplicates: keep the first copy only, so identical images cannot land in different splits
    drop = {p for grp in dup["exact_duplicates"] for p in grp[1:]}
    usable = [str(p) for p in good if str(p) not in drop]

    # ---- split FIRST, before any patching or degradation ----
    sp = d["split"]
    splits = split_paths(usable, sp["train"], sp["val"], cfg["seed"])
    assert_no_leakage(splits)
    save_splits(splits, Path(d["processed_dir"]) / "splits.json",
                meta={"seed": cfg["seed"], "raw_dir": str(raw), "n_usable": len(usable),
                      "split_fractions": sp, "excluded_exact_duplicates": sorted(drop)})
    print({k: len(v) for k, v in splits.items()}, "-> saved to", Path(d["processed_dir"]) / "splits.json")

    # ---- statistics on (up to) analysis_images images, computed on the TRAIN split only ----
    rng = np.random.default_rng(cfg["seed"])
    sample = list(rng.choice(splits["train"], size=min(d["analysis_images"], len(splits["train"])), replace=False))
    stats, spectra, freqs = [], [], None
    for p in sample:
        arr = load_image(p, d["color"])
        s = image_statistics(arr)
        s["image"] = Path(p).name
        stats.append(s)
        gray = arr.mean(axis=2)
        side = min(gray.shape)
        crop = gray[:side, :side][: min(side, 1024), : min(side, 1024)]
        freqs, spec = radial_power_spectrum(crop)
        spectra.append(spec)
    stats = pd.DataFrame(stats)
    fig_dir = Path("results/figures/dataset")
    viz.plot_dataset_stats(stats, freqs, np.nanmean(spectra, axis=0), fig_dir)
    viz.plot_dataset_samples(splits["train"], d["color"], fig_dir / "samples.png")
    viz.plot_otf([0.5, 1.0, 2.0, 3.0], fig_dir / "otf_gaussian_psf.png")
    stats.to_csv("results/metrics/dataset_image_statistics.csv", index=False)

    report = {
        "raw_dir": str(raw), "n_files": len(paths), "n_readable": len(good), "corrupted": ver["corrupted"],
        "formats": ver["formats"], "modes": ver["modes"],
        "width": dims["width"].describe().to_dict(), "height": dims["height"].describe().to_dict(),
        "exact_duplicates": dup["exact_duplicates"], "near_duplicates": dup["near_duplicates"],
        "split_sizes": {k: len(v) for k, v in splits.items()},
        "stats_summary_train_sample": stats.drop(columns="image").describe().loc[["mean", "std", "min", "max"]].to_dict(),
    }
    Path("results/metrics").mkdir(parents=True, exist_ok=True)
    with open("results/metrics/dataset_report.json", "w") as f:
        json.dump(report, f, indent=2, default=float)
    print("report: results/metrics/dataset_report.json ; figures: results/figures/dataset/")


if __name__ == "__main__":
    main()
