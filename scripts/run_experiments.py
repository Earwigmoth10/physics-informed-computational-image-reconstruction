"""Phase 8/10 experiment driver: lambda sweep (ablation), model selection on VALIDATION, final TEST evaluation.

  python scripts/run_experiments.py --stage train     # train Model A and Model B for every lambda x seed
  python scripts/run_experiments.py --stage select    # choose lambda by mean best-validation PSNR (no test data used)
  python scripts/run_experiments.py --stage test      # evaluate A vs B(selected lambda) on the test set, once per seed
Stages are separate so a long `train` stage can be resumed (finished runs are skipped).
"""
import _bootstrap  # noqa: F401
import argparse
import json
from pathlib import Path

import pandas as pd

from src.data.dataset import load_splits
from src.evaluation.evaluate import run_evaluation
from src.training.trainer import Trainer
from src.utils import visualization as viz
from src.utils.reproducibility import get_device, load_config

RUNS = Path("results/runs")


def _summary(run: str):
    p = RUNS / run / "summary.json"
    return json.loads(p.read_text()) if p.is_file() else None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/config.yaml")
    ap.add_argument("--stage", choices=["train", "select", "test"], required=True)
    ap.add_argument("--device", default="auto")
    args = ap.parse_args()
    cfg = load_config(args.config)
    ex = cfg["experiments"]
    splits = load_splits(Path(cfg["data"]["processed_dir"]) / "splits.json")
    device = get_device(args.device)

    if args.stage == "train":
        for seed in ex["seeds"]:
            jobs = [("unet", None, f"unet_s{seed}")] + [("physics", lam, f"physics_lam{lam}_s{seed}") for lam in ex["lambdas"]]
            for mode, lam, name in jobs:
                if _summary(name):
                    print("skip (finished):", name)
                    continue
                Trainer(cfg, mode, RUNS / name, splits, device, lam=lam, seed=seed).fit()

    elif args.stage == "select":
        rows = []
        for seed in ex["seeds"]:
            for mode, lam, name in [("unet", 0.0, f"unet_s{seed}")] + [("physics", l, f"physics_lam{l}_s{seed}") for l in ex["lambdas"]]:
                s = _summary(name)
                if s:
                    rows.append({"lam": lam, "seed": seed, "run": name, "val_psnr": s["val_psnr"], "val_ssim": s["val_ssim"], "val_mae": s["val_mae"]})
        df = pd.DataFrame(rows)
        agg = df.groupby("lam").agg(val_psnr=("val_psnr", "mean"), val_psnr_std=("val_psnr", "std"),
                                    val_ssim=("val_ssim", "mean"), n_seeds=("seed", "count")).reset_index().fillna(0.0)
        Path("results/metrics").mkdir(parents=True, exist_ok=True)
        df.to_csv("results/metrics/lambda_sweep_runs_val.csv", index=False)
        agg.to_csv("results/metrics/lambda_sweep_val.csv", index=False)
        viz.plot_lambda_sweep(agg, "results/figures/lambda_sweep.png")
        phys = agg[agg.lam > 0]
        best = float(phys.loc[phys.val_psnr.idxmax(), "lam"])
        Path("results/metrics/selected_lambda.json").write_text(json.dumps({"selected_lambda": best, "criterion": "mean best validation PSNR"}))
        print(agg.to_string(index=False)); print("selected lambda (validation only):", best)

    else:
        best = json.loads(Path("results/metrics/selected_lambda.json").read_text())["selected_lambda"]
        for seed in ex["seeds"]:
            models = {"unet": str(RUNS / f"unet_s{seed}/checkpoints/best.pt"),
                      "physics": str(RUNS / f"physics_lam{best}_s{seed}/checkpoints/best.pt")}
            run_evaluation(cfg, splits, models, device, Path("results/metrics/final") / f"seed{seed}",
                           Path("results/figures/final") / f"seed{seed}")
        print("test evaluation written to results/metrics/final/seed*/ (see paired_unet_vs_physics.csv)")


if __name__ == "__main__":
    main()
