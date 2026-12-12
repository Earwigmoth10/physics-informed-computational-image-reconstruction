"""Training / validation loops, checkpointing, early stopping and logging."""
from __future__ import annotations

import copy
import logging
import time
from pathlib import Path

import pandas as pd
import torch
import yaml
from torch.utils.data import DataLoader

from src.data.dataset import FixedCropDataset, PatchDataset
from src.degradation.optical_degradation import DegradationSampler, degrade
from src.evaluation.metrics import all_metrics
from src.losses.reconstruction_loss import CombinedLoss
from src.models.physics_informed import build_model
from src.models.unet import count_parameters
from src.utils.reproducibility import in_channels, make_generator, seed_worker, set_seed

MAX_MONITORS = {"val_psnr", "val_ssim"}  # higher is better; everything else (val_mae) lower is better


def _get_logger(run_dir: Path) -> logging.Logger:
    log = logging.getLogger(f"trainer.{run_dir}")
    log.setLevel(logging.INFO)
    log.handlers.clear()
    log.propagate = False
    fmt = logging.Formatter("%(asctime)s | %(message)s", "%H:%M:%S")
    for h in (logging.FileHandler(run_dir / "train.log"), logging.StreamHandler()):
        h.setFormatter(fmt)
        log.addHandler(h)
    return log


class Trainer:
    """mode='unet' trains Model A (reconstruction loss only); mode='physics' trains Model B
    (reconstruction + lambda * data-consistency). Everything else is identical, so differences in
    results come from the objective alone."""

    def __init__(self, cfg: dict, mode: str, run_dir, splits: dict, device: torch.device,
                 lam: float | None = None, seed: int | None = None):
        self.cfg, self.mode, self.device = copy.deepcopy(cfg), mode, device
        self.seed = cfg["seed"] if seed is None else seed
        self.run_dir = Path(run_dir)
        (self.run_dir / "checkpoints").mkdir(parents=True, exist_ok=True)
        self.log = _get_logger(self.run_dir)
        set_seed(self.seed, cfg["training"]["deterministic"])

        t, d = cfg["training"], cfg["data"]
        self.lam = 0.0 if mode == "unet" else float(cfg["loss"]["physics"]["lambda"] if lam is None else lam)
        self.sampler = DegradationSampler.from_config(cfg)
        self.clip = cfg["degradation"]["clip"]
        self.in_ch = in_channels(cfg)
        self.model = build_model(cfg, self.in_ch, mode, self.sampler.max_radius).to(device)
        self.criterion = CombinedLoss(cfg["loss"]["rec_type"], cfg["loss"]["physics"]["dc_type"], self.lam)
        self.optimizer = torch.optim.AdamW(self.model.parameters(), lr=t["lr"], weight_decay=t["weight_decay"])
        self.monitor = t["monitor"]
        self.scheduler = self._make_scheduler()

        self.train_ds = PatchDataset(splits["train"], d["patch_size"], d["color"], d["patches_per_image"],
                                     d["augment"], seed=self.seed)
        self.train_loader = DataLoader(self.train_ds, batch_size=t["batch_size"], shuffle=True,
                                       drop_last=len(self.train_ds) >= t["batch_size"],
                                       num_workers=d["num_workers"], worker_init_fn=seed_worker,
                                       generator=make_generator(self.seed))
        self.val_loader = DataLoader(FixedCropDataset(splits["val"], d["val_crop"], d["color"]),
                                     batch_size=t["batch_size"], shuffle=False, num_workers=d["num_workers"])
        with open(self.run_dir / "config.yaml", "w", encoding="utf-8") as f:
            yaml.safe_dump({"mode": mode, "lambda": self.lam, "seed": self.seed, "config": cfg}, f)
        self.log.info("run=%s mode=%s lambda=%s seed=%d device=%s params=%d train_patches/epoch=%d val_images=%d",
                      self.run_dir.name, mode, self.lam, self.seed, device, count_parameters(self.model),
                      len(self.train_ds), len(self.val_loader.dataset))

    def _make_scheduler(self):
        s = self.cfg["training"]["scheduler"]
        if s["name"] == "cosine":
            return torch.optim.lr_scheduler.CosineAnnealingLR(
                self.optimizer, T_max=self.cfg["training"]["epochs"], eta_min=s["min_lr"])
        if s["name"] == "plateau":
            return torch.optim.lr_scheduler.ReduceLROnPlateau(
                self.optimizer, mode="max" if self.monitor in MAX_MONITORS else "min", factor=0.5, patience=4,
                min_lr=s["min_lr"])
        raise ValueError(f"unknown scheduler {s['name']!r}")

    def _degrade(self, x, gen):
        sb, sn = self.sampler.sample(x.shape[0], gen)
        y = degrade(x, sb.to(x.device), sn.to(x.device), generator=gen, clip=self.clip, radius=self.sampler.max_radius)
        return y, sb

    def train_epoch(self, epoch: int) -> dict:
        self.model.train()
        self.train_ds.set_epoch(epoch)
        gen = make_generator(self.seed * 100003 + epoch)
        tot = rec = dc = 0.0
        n = 0
        it = self.train_loader
        if self.cfg["training"]["progress_bar"]:
            from tqdm import tqdm
            it = tqdm(it, desc=f"epoch {epoch}", leave=False)
        for x in it:
            x = x.to(self.device)
            y, sb = self._degrade(x, gen)
            x_hat = self.model(y)
            loss, parts = self.criterion(self.model, x_hat, x, y, sb)
            self.optimizer.zero_grad(set_to_none=True)
            loss.backward()
            if self.cfg["training"]["grad_clip"]:
                torch.nn.utils.clip_grad_norm_(self.model.parameters(), self.cfg["training"]["grad_clip"])
            self.optimizer.step()
            b = x.shape[0]
            tot, rec, dc, n = tot + float(loss.detach()) * b, rec + parts["rec"] * b, dc + parts["dc"] * b, n + b
        return {"train_loss": tot / n, "train_rec": rec / n, "train_dc": dc / n}

    @torch.no_grad()
    def validate(self) -> dict:
        """Same fixed degradations every epoch (seeded) so validation numbers are comparable across epochs/models."""
        self.model.eval()
        gen = make_generator(self.cfg["evaluation"]["val_seed"])
        acc = {"psnr": [], "ssim": [], "mae": []}
        for x in self.val_loader:
            x = x.to(self.device)
            y, _ = self._degrade(x, gen)
            m = all_metrics(self.model(y), x)
            for k in acc:
                acc[k].append(m[k].cpu())
        return {f"val_{k}": float(torch.cat(v).mean()) for k, v in acc.items()}

    def _checkpoint(self, epoch, metrics) -> dict:
        return {"model_state": self.model.state_dict(), "model_config": self.model.config(), "mode": self.mode,
                "lambda": self.lam, "seed": self.seed, "epoch": epoch, "metrics": metrics}

    def fit(self) -> dict:
        t = self.cfg["training"]
        es = t["early_stopping"]
        sign = 1.0 if self.monitor in MAX_MONITORS else -1.0
        best, best_epoch, bad, history = -float("inf"), 0, 0, []
        for epoch in range(1, t["epochs"] + 1):
            t0 = time.time()
            lr = self.optimizer.param_groups[0]["lr"]
            row = {"epoch": epoch, **self.train_epoch(epoch), **self.validate(), "lr": lr}
            row["seconds"] = time.time() - t0
            history.append(row)
            pd.DataFrame(history).to_csv(self.run_dir / "history.csv", index=False)
            score = sign * row[self.monitor]
            if isinstance(self.scheduler, torch.optim.lr_scheduler.ReduceLROnPlateau):
                self.scheduler.step(row[self.monitor])
            else:
                self.scheduler.step()
            torch.save({**self._checkpoint(epoch, row), "optimizer": self.optimizer.state_dict()},
                       self.run_dir / "checkpoints" / "last.pt")
            improved = score > best + es["min_delta"]
            if improved:
                best, best_epoch, bad = score, epoch, 0
                torch.save(self._checkpoint(epoch, row), self.run_dir / "checkpoints" / "best.pt")
            else:
                bad += 1
            self.log.info("epoch %3d | train %.5f (rec %.5f dc %.5f) | val PSNR %.3f SSIM %.4f MAE %.5f | lr %.2e | %.1fs%s",
                          epoch, row["train_loss"], row["train_rec"], row["train_dc"], row["val_psnr"],
                          row["val_ssim"], row["val_mae"], lr, row["seconds"], "  *best*" if improved else "")
            if bad >= es["patience"]:
                self.log.info("early stopping: no improvement for %d epochs", bad)
                break
        best_row = history[best_epoch - 1]
        summary = {"run": self.run_dir.name, "mode": self.mode, "lambda": self.lam, "seed": self.seed,
                   "best_epoch": best_epoch, "epochs_run": len(history), **{k: best_row[k] for k in best_row
                                                                          if k.startswith("val_")}}
        pd.Series(summary).to_json(self.run_dir / "summary.json")
        return summary
