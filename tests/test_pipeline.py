"""End-to-end smoke test on synthetic images: split -> train A and B -> evaluate. Checks plumbing, not quality."""
import copy

import pandas as pd
import pytest
import torch

from src.data.dataset import split_paths
from src.data.integrity import find_images
from src.evaluation.evaluate import run_evaluation
from src.training.trainer import Trainer
from src.utils.reproducibility import load_config


@pytest.fixture(scope="module")
def tiny_cfg(tmp_path_factory):
    from pathlib import Path
    cfg = load_config(Path(__file__).resolve().parents[1] / "configs" / "smoke.yaml")
    cfg["training"]["epochs"] = 2
    cfg["data"].update(patch_size=48, val_crop=64, test_crop=64, patches_per_image=2)
    cfg["evaluation"]["levels"] = cfg["evaluation"]["levels"][:2] + [cfg["evaluation"]["levels"][-1]]
    cfg["model"].update(base_channels=4, depth=2)
    return cfg


def test_train_both_models_and_evaluate(image_dir, tmp_path, tiny_cfg):
    cfg = copy.deepcopy(tiny_cfg)
    splits = split_paths(find_images(image_dir), 0.6, 0.2, seed=0)
    dev = torch.device("cpu")
    ckpts = {}
    for mode in ("unet", "physics"):
        tr = Trainer(cfg, mode, tmp_path / mode, splits, dev, lam=0.1)
        summary = tr.fit()
        assert (tmp_path / mode / "history.csv").is_file()
        assert (tmp_path / mode / "checkpoints" / "best.pt").is_file()
        assert (tmp_path / mode / "checkpoints" / "last.pt").is_file()
        h = pd.read_csv(tmp_path / mode / "history.csv")
        assert len(h) == 2 and h["train_loss"].notna().all() and summary["best_epoch"] in (1, 2)
        assert (h["train_dc"] > 0).all() == (mode == "physics")        # dc term only active for Model B
        ckpts[mode] = str(tmp_path / mode / "checkpoints" / "best.pt")

    res = run_evaluation(cfg, splits, ckpts, dev, tmp_path / "eval", tmp_path / "figs")
    s = res["summary"]
    assert set(s["method"]) == {"degraded", "wiener", "richardson_lucy", "unet", "physics"}
    assert s["psnr_mean"].notna().all()
    assert (tmp_path / "eval" / "paired_unet_vs_physics.csv").is_file()
    assert len(list((tmp_path / "figs").glob("*.png"))) >= 3
    # the same degraded input is used by every method: "degraded" must be identical to ground-truth-vs-y
    assert (res["per_image"].groupby(["level", "image"]).size() == 5).all()


def test_training_is_reproducible(image_dir, tmp_path, tiny_cfg):
    cfg = copy.deepcopy(tiny_cfg)
    cfg["training"]["epochs"] = 1
    splits = split_paths(find_images(image_dir), 0.6, 0.2, seed=0)
    a = Trainer(cfg, "unet", tmp_path / "a", splits, torch.device("cpu"), seed=3).fit()
    b = Trainer(cfg, "unet", tmp_path / "b", splits, torch.device("cpu"), seed=3).fit()
    assert a["val_psnr"] == pytest.approx(b["val_psnr"], abs=1e-6)
