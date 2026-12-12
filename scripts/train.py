"""Train Model A (--mode unet) or Model B (--mode physics).

Examples:
  python scripts/train.py --mode unet
  python scripts/train.py --mode physics --lam 0.1
"""
import _bootstrap  # noqa: F401
import argparse
from pathlib import Path

import pandas as pd

from src.data.dataset import load_splits
from src.training.trainer import Trainer
from src.utils import visualization as viz
from src.utils.reproducibility import get_device, load_config


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/config.yaml")
    ap.add_argument("--mode", choices=["unet", "physics"], required=True)
    ap.add_argument("--lam", type=float, default=None, help="data-consistency weight (physics mode)")
    ap.add_argument("--seed", type=int, default=None)
    ap.add_argument("--epochs", type=int, default=None)
    ap.add_argument("--device", default="auto")
    ap.add_argument("--run-name", default=None)
    ap.add_argument("--runs-dir", default="results/runs")
    args = ap.parse_args()

    cfg = load_config(args.config)
    if args.epochs:
        cfg["training"]["epochs"] = args.epochs
    seed = cfg["seed"] if args.seed is None else args.seed
    lam = None if args.mode == "unet" else (cfg["loss"]["physics"]["lambda"] if args.lam is None else args.lam)
    name = args.run_name or (f"unet_s{seed}" if args.mode == "unet" else f"physics_lam{lam}_s{seed}")
    run_dir = Path(args.runs_dir) / name
    splits = load_splits(Path(cfg["data"]["processed_dir"]) / "splits.json")
    trainer = Trainer(cfg, args.mode, run_dir, splits, get_device(args.device), lam=lam, seed=seed)
    summary = trainer.fit()
    viz.plot_training_curves(pd.read_csv(run_dir / "history.csv"), Path("results/figures/training") / f"{name}.png", name)
    print("best validation:", summary)
    print("best checkpoint:", run_dir / "checkpoints" / "best.pt")


if __name__ == "__main__":
    main()
