# Methodology (as implemented)

All values below are defaults in `configs/config.yaml`; change them there, not in code.

## Data
- Images: DIV2K HR (900 images with ground truth), converted to grayscale by default, scaled to [0, 1]. No mean/std standardisation, because blur, noise and metrics are defined on the [0, 1] intensity scale.
- Split: seeded random permutation of image files into train / val / test before any patching. Exact duplicates (same MD5) are dropped before splitting, so identical files cannot sit in different splits. Near-duplicates (perceptual hash) are reported for manual inspection only.
- Training input: random 128x128 patches, flips and 90-degree rotations. Validation: fixed 256 px centre crops. Test: fixed 512 px centre crops (`test_crop`).

## Degradation (`optical_degradation.py`)
y = clip( k_(sigma_b) * x + n ), n ~ N(0, sigma_n^2). Separable Gaussian kernel with radius ceil(3 sigma), reflect padding. Training sigma_b in [0.5, 3] px, sigma_n in [0.01, 0.08], each skipped with probability 0.15 so single-degradation cases are also seen. Noise comes from a seeded CPU generator, so validation and test noise are identical across methods and runs.

## Baselines (`deconvolution.py`)
Wiener deconvolution (analytic Gaussian OTF, reflect padding) and Richardson-Lucy with the true sigma_b. K and the RL iteration count are selected per level by mean PSNR on up to 20 validation images. With sigma_b = 0 (noise-only levels) both return the input unchanged, i.e. they do no denoising.

## Models
U-Net, 3 down-sampling stages, base width 32, BatchNorm + ReLU, transposed-conv up-sampling, skip connections, residual output with zero-initialised final layer (starts as identity). Inputs of any size are reflect-padded to a multiple of 8 and cropped back. Model B is the same network plus access to the blur operator for the loss.

## Objectives
Model A: L1(x_hat, x). Model B: L1(x_hat, x) + lambda * L1(D(x_hat, sigma_b), y), with sigma_b the true blur of that sample (known operator). Model selection uses validation PSNR of x_hat against x for both models, so the selection criterion is the same.

## Optimisation
AdamW (lr 1e-3, weight decay 1e-4), cosine schedule to 1e-6, gradient clipping 1.0, batch 16, 60 epochs max, early stopping on validation PSNR (patience 12), best and last checkpoints saved, seeds set for Python / NumPy / PyTorch, deterministic cuDNN.

## Statistics
Per-image metrics are paired across methods. The Model-B-minus-Model-A difference is reported with a 95% percentile bootstrap interval over test images (resampling images, 2000 times). Variation across training seeds is obtained by repeating `run_experiments.py` with several seeds and comparing the per-seed result files; this has to be done before calling a small difference real.
