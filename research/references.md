# References

Rules for this file: no invented citations; every entry records how it was verified.

- **[W]** = bibliographic details checked against a web source on 2026-12-12.
- **[K]** = details written from my own knowledge, not re-checked today. Open the DOI or
  link and confirm title, authors, year and pages **before** citing in the final report.

This is a starting list, not a literature review. The review (open questions are listed in
`research_background.md`, section 8) has not been done.

## Computational imaging and inverse problems

1. **[W]** Barbastathis, G., Ozcan, A., Situ, G. "On the use of deep learning for computational imaging." *Optica* 6(8), 921-943, 2019. DOI: 10.1364/OPTICA.6.000921
2. **[W]** Ongie, G., Jalal, A., Metzler, C. A., Baraniuk, R. G., Dimakis, A. G., Willett, R., Soltanolkotabi, M. "Deep Learning Techniques for Inverse Problems in Imaging." *IEEE Journal on Selected Areas in Information Theory* 1(1), 39-56, 2020. DOI: 10.1109/JSAIT.2020.2991563. Preprint: arXiv:2005.06001
3. **[W]** Zhang, K., Van Gool, L., Timofte, R. "Deep Unfolding Network for Image Super-Resolution." *CVPR* 2020, 3217-3226. arXiv:2003.10428. (Combines a degradation-consistency step with a learned prior; relevant to Model B and as a possible later extension.)

## Classical deconvolution

4. **[K]** Wiener, N. *Extrapolation, Interpolation, and Smoothing of Stationary Time Series.* MIT Press / Wiley, 1949. (Book; no DOI. Page-level citation to be added when used.)
5. **[K]** Richardson, W. H. "Bayesian-Based Iterative Method of Image Restoration." *Journal of the Optical Society of America* 62(1), 55-59, 1972. DOI: 10.1364/JOSA.62.000055
6. **[K]** Lucy, L. B. "An iterative technique for the rectification of observed distributions." *The Astronomical Journal* 79, 745-754, 1974. DOI: 10.1086/111605

## Deep learning architectures and losses

7. **[K]** Ronneberger, O., Fischer, P., Brox, T. "U-Net: Convolutional Networks for Biomedical Image Segmentation." *MICCAI* 2015. arXiv:1505.04597
8. **[K]** Zhang, K., Zuo, W., Chen, Y., Meng, D., Zhang, L. "Beyond a Gaussian Denoiser: Residual Learning of Deep CNN for Image Denoising." *IEEE Transactions on Image Processing* 26(7), 3142-3155, 2017. DOI: 10.1109/TIP.2017.2662206
9. **[K]** Dong, C., Loy, C. C., He, K., Tang, X. "Image Super-Resolution Using Deep Convolutional Networks." *IEEE TPAMI* 38(2), 295-307, 2016. DOI: 10.1109/TPAMI.2015.2439281
10. **[K]** Zhao, H., Gallo, O., Frosio, I., Kautz, J. "Loss Functions for Image Restoration With Neural Networks." *IEEE Transactions on Computational Imaging* 3(1), 47-57, 2017. DOI: 10.1109/TCI.2016.2644865

## Physics-informed learning (general background)

11. **[K]** Raissi, M., Perdikaris, P., Karniadakis, G. E. "Physics-informed neural networks: A deep learning framework for solving forward and inverse problems involving nonlinear partial differential equations." *Journal of Computational Physics* 378, 686-707, 2019. DOI: 10.1016/j.jcp.2018.10.045. (Different setting, PDE residuals; cited only for the general idea of putting physical knowledge into the training objective.)

## Metrics

12. **[K]** Wang, Z., Bovik, A. C., Sheikh, H. R., Simoncelli, E. P. "Image Quality Assessment: From Error Visibility to Structural Similarity." *IEEE Transactions on Image Processing* 13(4), 600-612, 2004. DOI: 10.1109/TIP.2003.819861

## Dataset (candidate)

13. **[W]** Agustsson, E., Timofte, R. "NTIRE 2017 Challenge on Single Image Super-Resolution: Dataset and Study." *CVPR Workshops*, July 2017. Dataset page: https://data.vision.ee.ethz.ch/cvl/DIV2K/ . The dataset page asks users to cite the introductory dataset paper. Licensing note (seen on dataset mirrors and in papers that use it, to be confirmed on the official page in Phase 2): made available for academic research purposes only; image copyright stays with the original owners.
