"""Evaluate trained models and baselines on the TEST split (run this once, after model selection).

Example:
  python scripts/evaluate.py --models unet=results/runs/unet_s42/checkpoints/best.pt \
                                      physics=results/runs/physics_lam0.1_s42/checkpoints/best.pt --tag final
"""
import _bootstrap  # noqa: F401
import argparse
from pathlib import Path

from src.data.dataset import load_splits
from src.evaluation.evaluate import run_evaluation
from src.utils.reproducibility import get_device, load_config


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/config.yaml")
    ap.add_argument("--models", nargs="+", required=True, help="name=checkpoint pairs, e.g. unet=path physics=path")
    ap.add_argument("--split", choices=["test", "val"], default="test")
    ap.add_argument("--tag", default="eval")
    ap.add_argument("--device", default="auto")
    args = ap.parse_args()
    cfg = load_config(args.config)
    models = dict(m.split("=", 1) for m in args.models)
    splits = load_splits(Path(cfg["data"]["processed_dir"]) / "splits.json")
    res = run_evaluation(cfg, splits, models, get_device(args.device), Path("results/metrics") / args.tag,
                         Path("results/figures") / args.tag, split=args.split)
    print(res["summary"].to_string(index=False, float_format=lambda v: f"{v:.4f}"))
    if res["paired"] is not None:
        print(res["paired"].to_string(index=False, float_format=lambda v: f"{v:.4f}"))
    print(f"\nfiles written to results/metrics/{args.tag} and results/figures/{args.tag}")


if __name__ == "__main__":
    main()
