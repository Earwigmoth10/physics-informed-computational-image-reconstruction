# Research Background

This document explains the problem in plain language. It is the foundation for the
degradation simulator (Phase 4) and the physics-informed loss (Phase 6).

## 1. The problem

A camera or microscope tries to record a scene `x`. What it actually records is `y`,
which is a blurred and noisy version of `x`. **Image reconstruction** means estimating `x`
from `y`. This kind of task is called an *inverse problem*: the forward direction
(sharp to blurry) is easy to compute, but the reverse direction is unstable.

## 2. How an optical system forms an image

A lens does not map each scene point to a single sensor pixel. A point of light becomes a
small spot called the **point-spread function (PSF)**. If the system is approximately
*linear and shift-invariant*, the image is the scene convolved with the PSF:

```
y_blur(u, v) = (k * x)(u, v)
```

where `k` is the PSF and `*` is 2D convolution. Typical causes of PSF broadening are
defocus, lens aberrations, and diffraction. For a perfect circular aperture the diffraction
PSF is an Airy pattern; in this project we approximate the PSF with a **Gaussian**,
because it is simple, mathematically clean, and a common approximation.

### The same thing in the frequency domain

Convolution in space is multiplication in frequency:

```
Y(f) = H(f) X(f)
```

`H(f)` is the **optical transfer function (OTF)**, the Fourier transform of the PSF.
For a Gaussian PSF with standard deviation sigma_b (in pixels), the OTF is also Gaussian:

```
H(f) = exp(-2 * pi^2 * sigma_b^2 * |f|^2)       (f in cycles per pixel)
```

This tells us what blur does: it **attenuates high spatial frequencies** (fine detail and
sharp edges) much more than low frequencies. A larger sigma_b means stronger attenuation
starting at lower frequencies.

## 3. Why noise makes reconstruction hard

A sensor adds noise. Real noise has several sources: photon shot noise (Poisson, depends on
signal level), read noise and electronic noise (approximately Gaussian). We simplify to
**additive Gaussian noise** `n ~ N(0, sigma_n^2)`, so the full model is

```
y = k * x + n
```

Noise is roughly flat across frequencies, while the image signal is concentrated at low
frequencies. At high frequencies the blurred signal can fall below the noise level.

If we try the naive inverse, `X_hat(f) = Y(f) / H(f)`, we divide by values of `H(f)` that
are almost zero at high frequencies. This multiplies the noise there by a huge factor.
That is why deblurring is **ill-posed**: a tiny change in `y` can cause a large change in
the solution, and information at the highest frequencies is effectively lost.

## 4. Classical reconstruction

**Wiener deconvolution** inserts a noise-aware regulariser:

```
X_hat(f) = conj(H(f)) / ( |H(f)|^2 + K ) * Y(f)
```

`K` relates to the noise-to-signal power ratio. Where `|H|` is large it behaves like the
inverse filter; where `|H|` is small it suppresses the output instead of amplifying noise.
Assumptions and limitations (to be tested, not just stated, in Phase 5):

- needs the PSF to be known;
- assumes shift-invariant blur and stationary noise;
- the single constant `K` has to be tuned;
- can produce ringing near edges;
- boundary handling (circular vs. reflected padding) affects the result.

**Richardson–Lucy** is an iterative method derived for Poisson noise. Our noise is
Gaussian, so it is a model mismatch. It may still be a useful second baseline, and it
amplifies noise if run for too many iterations.

## 5. Why deep learning, and why add physics

A U-Net can learn from many (degraded, clean) pairs what natural images look like and
remove blur and noise accordingly. It needs no explicit formula for the inverse. The
drawbacks: it can fail on degradation levels not seen in training, and nothing forces its
output to be consistent with the optical model.

A **physics-informed** approach uses the known `D` during training. The idea tested here:
if the network output is `x_hat`, then re-applying the degradation, `D(x_hat)`, should look
like the observation `y`. This gives a second loss term besides matching the clean image:

```
L_total = L_rec(x_hat, x)  +  lambda * L_dc(D(x_hat), y)
```

- `L_rec`: how close the reconstruction is to ground truth (L1 or MSE).
- `L_dc`: **data consistency**, how well the reconstruction explains the observation.
- `lambda`: weight, a hyperparameter chosen on the validation set.

### A subtlety to handle in Phase 6

The observation `y` contains noise. Even a perfect reconstruction `x_hat = x` gives
`D(x_hat) - y = -n`, not zero. A data-consistency term that is too strong therefore
pushes the network to reproduce noise. Planned handling: keep `lambda` small, tune it on
validation data, and include `lambda = 0` (which is Model A) as the ablation reference. We
may also compare a noise-aware variant. This is a design decision we will make with
evidence, not assume.

Another honest point: data-consistency terms and learned inverse solvers are an
established idea in the inverse-problems literature (see references). This project is a
controlled, small-scale study of that idea under optical degradation, not a claim of a new method.

## 6. Evaluation measures

| Metric | Measures | Limitation |
|---|---|---|
| MSE / MAE | average pixel error | ignores structure; same error can look very different |
| PSNR | log-scaled MSE relative to peak value | correlates only loosely with perceived quality |
| SSIM | local luminance, contrast and structure similarity | window-based, can be insensitive to some artefacts |
| Inference time | seconds per image on stated hardware | depends on hardware and batch size |

## 7. Image characteristics worth measuring (Phase 3 preview)

Only measurements that inform this problem will be computed:

- **Mean and standard deviation, intensity histograms:** to choose normalisation and detect odd images.
- **Image dimensions:** to choose patch size and detect inconsistent data.
- **Edge strength (gradient magnitude):** sharp edges are what blur destroys; this is a useful measure of how much detail there is to lose.
- **Radially averaged power spectrum:** shows how much energy lives at high frequencies, which links directly to the OTF argument in section 2.
- **Contrast:** relates to how visible noise is against the signal.

## 8. Open questions for the literature review

1. What existing work uses a re-blurring (data-consistency) loss for non-blind deblurring with CNNs?
2. How do unrolled/unfolded networks compare to loss-only physics terms?
3. What evidence exists on generalisation to unseen blur and noise levels?
