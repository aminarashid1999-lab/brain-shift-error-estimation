# brain-shift-error-estimation
Capstone project: MRI-ultrasound registration error estimation for brain shift, with uncertainty.
# Brain-shift error estimation: MRI to intra-operative ultrasound

Capstone project (Track A, research) by Amina Rashid (582460).

This project reproduces part of **FocalErrorNet** (Salari et al., MICCAI 2023), a method that estimates how badly a pre-operative MRI and an intra-operative ultrasound (iUS) are misaligned, together with an uncertainty estimate. The paper's exact model was not reproduced; a simpler hybrid of a 3D CNN and focal modulation blocks was. The project also adds a noise-robustness test.

- Benchmark paper: https://arxiv.org/abs/2307.14520
- Data: RESECT database, DOI 10.11582/2017.00004 (CC BY 4.0)

## What was done

1. Downloaded RESECT (22 cases with MRI, pre-resection ultrasound and landmark pairs).
2. Rebuilt the paper's data pipeline: fitted a thin-plate-spline warp through each case's landmark pairs, deformed the ultrasound with random smooth fields, and cut 33x33x33 patch pairs around the landmarks (3,380 patch pairs). The label of each patch is the mean size of the applied deformation.
3. Trained a baseline 3D CNN to estimate the registration error, with Monte Carlo dropout (200 samples) for uncertainty.
4. Tried three simplified versions of FocalErrorNet. None learned (see below). A hybrid (the baseline's four convolution layers followed by two focal modulation blocks) did learn.
5. Extension: added Gaussian noise to the ultrasound test patches and measured how the error and the uncertainty change for both models.

## Results (test patients 2, 13, 18, 19, 23; split by patient 60/20/20)

| Model | Absolute error (mm) | Correlation with true error |
|---|---|---|
| Always predict the training mean | 1.70 | n/a |
| Baseline 3D CNN (this repo) | 1.26 +/- 0.95 | 0.68 |
| Hybrid CNN + focal blocks (this repo) | 1.02 +/- 0.82 | 0.76 |
| 3D CNN in the paper | 1.69 +/- 1.37 | 0.61 |
| FocalErrorNet in the paper | 0.59 +/- 0.57 | 0.82 |
| FocalErrorNet (this repo) | not reproduced | n/a |

The hybrid has a lower error than the baseline on every test patient (mean absolute error in mm, baseline / hybrid): patient 2: 1.49 / 1.14, patient 13: 1.17 / 0.84, patient 18: 1.27 / 1.00, patient 19: 1.13 / 0.89, patient 23: 1.27 / 1.23 (almost a tie). With five test patients and one trained model each, this is not a significance test. There is no control that gives the baseline the same number of extra layers, so the gain cannot be attributed to focal modulation specifically.

**Uncertainty (Monte Carlo dropout) is weak.** Correlation between uncertainty and error, per patch: 0.09 (baseline) and 0.05 (hybrid). After binning 20 patches per bin, as in the paper: about 0.3 to 0.4 (baseline) and 0.15 to 0.25 (hybrid) across repeated evaluations. The paper reports 0.34 for its baseline and 0.70 for FocalErrorNet. The hybrid's uncertainty was lower than the baseline's in every run, which is the opposite of the paper's result for its focal model. The binned values change by about 0.05 between evaluations of the same model because of dropout sampling.

**FocalErrorNet was not reproduced.** Three simplified versions (different learning rates, dropout, a convolutional stem, keeping the spatial layout before the dense head, bias set to the label mean) all stayed at a validation error of about 1.76 mm, which is what always predicting the mean gives. A diagnostic at the end of the notebook shows that the model can fit 64 training patches, but it stays on the "predict the mean" plateau for 200 to 300+ steps (the length varied between runs), while the baseline leaves it within 50 steps. A likely cause is slow optimisation at the learning rates tried, but a longer run at a higher learning rate was not tested.

### Noise extension (Gaussian noise on the ultrasound test patches)

| Noise sigma | Baseline error (mm) | Hybrid error (mm) | Baseline corr. | Hybrid corr. | Baseline mean uncertainty (mm) | Hybrid mean uncertainty (mm) |
|---|---|---|---|---|---|---|
| 0.00 | 1.26 | 1.02 | 0.68 | 0.76 | 0.39 | 0.53 |
| 0.05 | 1.27 | 1.17 | 0.65 | 0.72 | 0.50 | 0.63 |
| 0.10 | 2.49 | 2.20 | 0.43 | 0.50 | 0.77 | 0.84 |
| 0.20 | 5.69 | 2.55 | 0.12 | 0.20 | 1.21 | 0.90 |
| 0.30 | 7.89 | 2.47 | 0.06 | 0.14 | 1.50 | 0.88 |

The mean true error of the test set is 3.65 mm. From sigma 0.10 upward both models have a larger error than always predicting the mean (1.70 mm) and almost no correlation with the true error, so neither is reliable under strong noise. The baseline's predicted error keeps growing (mean 11.5 mm at sigma 0.30, beyond the largest true error of about 7.5 mm), and its uncertainty then tracks its error (correlation 0.45 at sigma 0.20 and 0.54 at sigma 0.30). The hybrid's predictions and uncertainty level off (about 6 mm and 0.9 mm), so its error stops growing, but its uncertainty no longer tracks its error (correlation near 0 or negative). A likely explanation, not tested, is that both models read the noise as misalignment.

Limitations: one random seed, five test patients, Gaussian noise rather than real ultrasound speckle, and the noise is clipped to the 0-1 intensity range.

Files: `noise_results.csv`, `noise_results.png`. Last digits can differ between runs because dropout sampling is random.

## Deviations from the paper

- Thin-plate-spline alignment instead of the paper's B-spline registration.
- Random deformations are applied per patch (control-point displacement up to 10 mm; the paper uses up to 30 mm).
- Intensities are normalised by each scan's 99th percentile.
- FocalErrorNet was simplified and did not train successfully; the hybrid is not the paper's model.
- Which triplet in the landmark files belongs to the MRI was assumed (first three numbers) and checked visually, not proven.
- Labels come from landmark-based alignment, not from a clinical ground truth.

## How to run

1. Open `FocalErrorNet_V2.ipynb` in Google Colab and switch to a GPU (Runtime > Change runtime type > T4 GPU).
2. The patch-building code is in the V1 notebook (FocalNetError_(Project).ipynb). It downloads RESECT (only the FLAIR MRI, the pre-resection ultrasound and the landmark files) and saves the patches to Google Drive as `patches_X.npy`, `patches_Y.npy` and `patches_C.npy`. Running V1 also trains and saves the baseline (`baseline_cnn.pt`).
3. Run `FocalErrorNet_V2.ipynb` top to bottom. It loads the saved patches, trains or loads the models (the hybrid is trained on first run and loaded afterwards), and produces the results above.

The patches (about 460 MB) and model weights are not stored in this repository.

## Python skills profile
Yet to be taken

## Use of AI

Claude helped with planning, code and editing. I ran all code myself and the results above come from my runs.
