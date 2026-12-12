# Project Plan

Status key: done / next / pending. Nothing beyond Phase 1 has been executed.

## Objectives and measurable outcomes

| # | Objective | Measurable outcome |
|---|---|---|
| 1 | Reproducible degradation simulator | Unit tests pass; parameters read from config; example figures saved |
| 2 | Leak-free data splits | Split done per original image before patching; test asserting no overlap |
| 3 | Meaningful classical baseline | Wiener result with tuned K (tuned on validation only) |
| 4 | Fair A vs. B comparison | Same architecture, data, optimiser, epochs, seeds; only the loss differs |
| 5 | Honest evaluation | PSNR, SSIM, MAE with mean and spread per degradation level on the test set |
| 6 | Generalisation study | Evaluation on blur/noise levels excluded from training |
| 7 | Publishable repository | README, tests, config, no datasets or large checkpoints committed |

## Experiment design (draft, to be finalised in Phases 4 and 6)

- **Degradation grid:** blur sigma_b and noise sigma_n each at several levels, plus combined settings. Exact values go in `configs/config.yaml` and are chosen after looking at example images.
- **Held-out degradation levels:** some levels never appear in training, used only for the generalisation test.
- **Conditions compared:** degraded input, Wiener, Model A, Model B (several lambda values on validation), plus ablation with lambda = 0.
- **Seeds:** repeat training with a few seeds if compute allows, so that differences can be compared against run-to-run variation. A difference smaller than seed variation will not be called an improvement.
- **Test set:** touched once for final reporting, never for tuning.

## Phase checklist

| Phase | Content | Status |
|---|---|---|
| 1 | Research framing, background, plan, references | done (references partly unverified, see file) |
| 2 | Dataset choice, licence, loading, integrity checks, splits | code done and tested; real dataset not downloaded yet |
| 3 | Preprocessing and image statistics | code done and tested; DIV2K statistics not computed yet |
| 4 | Degradation simulator and tests | done; example figures in `results/figures/degradation/` |
| 5 | Wiener and Richardson-Lucy baselines | code done and tested; real-data numbers pending |
| 6 | U-Net (Model A) and physics-informed loss (Model B) | code done and tested |
| 7 | Training pipeline | code done and tested; real training pending |
| 8 | Validation and model selection | code done (`run_experiments.py --stage select`); pending |
| 9 | Test-set evaluation | code done; pending |
| 10 | Experiments and ablations | driver done; not run |
| 11 | Figures | code done; real-data figures pending |
| 12 | Repository polish | README, configs, licence, gitignore done; fill Results after running |
| 13 | Tests and software quality | 46 tests passing; re-run after any change |
| 14 | Technical report | pending, needs real results |

## Planned repository layout

Follows the structure in the project brief. The three research documents of Phase 1 live
in `research/`. A `methodology.md` and `experiments.md` will be added when there is
something real to record. `data/raw`, checkpoints and caches go in `.gitignore`.

## Risks and how they are handled

| Risk | Handling |
|---|---|
| Little or no difference between A and B | Report it; analyse why (for example the noise-fitting effect of the data-consistency term) |
| Limited compute | Small patches, modest U-Net, fixed epoch budget, documented in config |
| Overfitting to the synthetic degradation | Held-out degradation levels; discuss the synthetic-to-real gap openly |
| Data leakage | Split by original image first; automated test |
| Metric over-interpretation | Report spread and show visual examples and error maps, not only means |
| Unverified citations | Every reference carries a verification note (see `references.md`) |

## Decision log

| Date | Decision | Reason |
|---|---|---|
| 2026-12-12 | Physics term implemented as a loss (training-time only), not as an unrolled network, for the main comparison | Keeps architecture identical for A and B, so the experiment is fair and inference cost is equal |
| 2026-12-12 | Unrolled network (USRNet-style) kept as an optional later extension | Related to the topic but a different, more complex experiment |
| 2026-12-12 | Grayscale, 128 px patches as defaults (RGB is a config switch) | Cheaper to train; intensity blur/noise analysis does not need colour |
| 2026-12-12 | Residual U-Net with zero-initialised output layer | First smoke run showed training starting from large random output; identity start fixed it |
| 2026-12-12 | No "noise-aware" data-consistency variant | Subtracting an expected-noise constant does not change gradients |

## Open decision

Compute resources (GPU or CPU only) decide patch size, model width and epoch budget; defaults assume one GPU.
