# 3D U-Net for prostate zonal segmentation on BMC

MONAI 3D U-Net that segments the **central gland (CG)** and **peripheral zone (PZ)** on T2-weighted prostate MRI from the
**BMC** site (Boston Medical Center, NCI-ISBI 2013 challenge; 30 cases, as distributed in the multi-site prostate
dataset used by SAML / MS-Net). This is a reworked version of an earlier baseline notebook, with a patch-based training
pipeline, a broader set of evaluation metrics, and more diagnostic plots.

**Headline (5 held-out test cases, same split as the baseline):**

| | CG Dice | PZ Dice | Mean Dice |
|---|---|---|---|
| Baseline notebook | 0.383 | 0.504 | 0.444 |
| **This version (flip-TTA + LCC)** | **0.706** | **0.799** | **0.753** |

Whole-gland (CG ∪ PZ) Dice is **0.833**, with mean HD95 of 4.7 mm and ASSD of 1.8 mm.

## Repository layout

```
bmc_unet_v2.ipynb            the notebook (runs on Colab or locally); its outputs are saved in results/
requirements.txt
results/
  summary.json               headline metrics + run info
  test_metrics_summary.csv   mean/std per inference variant and class
  test_metrics_per_case.csv  every metric for every test case, class and variant
  comparison_with_original.csv
  training_history.json      per-epoch train loss, LR, val loss / Dice / IoU
  train_log.txt
  dataset_stats.csv          CG/PZ volume and slice count per case
  best_model.pth             weights of the best validation epoch (108)
  figures/                   all plots below
```

## Data

30 BMC volumes (`CaseXX.nii.gz` + `CaseXX_Segmentation.nii.gz`), 384 × 384 × 30–32 voxels at 0.42 × 0.42 × 3.0 mm,
labels 0 = background, 1 = CG, 2 = PZ. The data is **not** included in this repo.

Split (identical to the baseline: sorted file list, `random.seed(42)` shuffle, 20 / 5 / 5):

* Test cases: Case08, Case23, Case00, Case03, Case20

![Dataset volumes](results/figures/01_dataset_volumes.png)

## What changed from the baseline

| Area | Baseline | This version |
|---|---|---|
| Resampling | 0.5 × 0.5 × 3.6 mm (down-samples z) | 0.5 × 0.5 × 3.0 mm (native slice spacing) |
| Training input | Whole volume padded/cropped to 384×384×32 | Label-balanced 160×160×32 patches (`RandCropByPosNegLabeld`, pos:neg 2:1, 2 per volume) |
| Inference | One forward pass on the padded volume | Sliding-window (25% overlap, Gaussian blending) |
| Augmentation | Flips + random 90° rotations | LR flip, small affine (±10° in-plane, ±10% scale), intensity scale/shift, Gaussian noise |
| Model | UNet 16-32-64-128, 2 residual units | Same backbone + dropout 0.1 (1.19 M parameters) |
| Optimiser | Adam, cosine over 100 epochs | AdamW (wd 1e-4), 5-epoch warm-up + cosine, grad-norm clipping at 1.0, 150 epochs |
| Validation | Dice | Dice, IoU and val loss every 2 epochs; resumable checkpoints |
| Test metrics | Dice | Dice, IoU, HD95, ASSD, precision, sensitivity, specificity, volume error, whole-gland Dice, voxel confusion matrix |
| Post-processing | None | Raw vs largest connected component (LCC) vs flip-TTA + LCC |

The loss is unchanged (DiceCE, softmax, one-hot targets).

## Training

150 epochs on a Colab T4 took 21.5 minutes. Best validation mean Dice was **0.663 at epoch 108**; that checkpoint is used for testing.
Training loss keeps falling after about epoch 60 while validation Dice plateaus around 0.62–0.66, so longer training would not add much
with only 20 training volumes.

![Training curves](results/figures/03_training_curves.png)

Example augmented training patches:

![Training patches](results/figures/02_training_patches.png)

## Test results

Final model (flip-TTA + LCC), mean ± std over the 5 test cases:

| Metric | CG | PZ | Whole gland |
|---|---|---|---|
| Dice | 0.706 ± 0.099 | 0.799 ± 0.051 | 0.833 ± 0.045 |
| IoU | 0.553 ± 0.117 | 0.668 ± 0.072 | 0.716 ± 0.066 |
| HD95 (mm) | 5.23 ± 2.38 | 4.45 ± 1.51 | 4.69 ± 1.89 |
| ASSD (mm) | 1.72 ± 0.54 | 1.71 ± 0.55 | 1.76 ± 0.57 |
| Precision | 0.745 ± 0.180 | 0.738 ± 0.096 | 0.818 ± 0.108 |
| Sensitivity | 0.712 ± 0.121 | 0.881 ± 0.054 | 0.863 ± 0.066 |
| Specificity | 0.998 | 0.998 | 0.997 |
| Relative volume error (%) | +5.5 ± 52.2 | +21.1 ± 19.1 | +8.0 ± 24.7 |

Per-case Dice:

| Case | CG | PZ | Whole gland |
|---|---|---|---|
| Case08 | 0.765 | 0.765 | 0.849 |
| Case23 | 0.824 | 0.851 | 0.882 |
| Case00 | 0.703 | 0.754 | 0.811 |
| Case03 | 0.674 | 0.857 | 0.858 |
| Case20 | 0.563 | 0.767 | 0.766 |

![Per-case Dice](results/figures/04_test_dice_per_case.png)
![Metric distributions](results/figures/05_test_metric_distributions.png)

### Error analysis

* **PZ is over-segmented** (sensitivity 0.88, precision 0.74; volume +21% on average). In the voxel confusion matrix, 18% of predicted-PZ voxels are background, so the model extends PZ into neighbouring tissue.
* **CG is the harder class and the most variable.** Case03 under-segments CG (sensitivity 0.56, volume −35%). Case20 is the opposite: the smallest CG in the test set (8.8 mL), and the model nearly doubles it (precision 0.43, volume +96%). Case20 pulls down both the CG mean and the whole-gland volume agreement.
* Of the ground-truth CG voxels the model misses, about two thirds go to background (19.5% of CG) and one third to PZ (10.3%). So most CG error is at the outer gland boundary rather than at the CG/PZ interface.
* Accuracy drops at both ends of the gland. Slice-wise Dice is about 0.78 (CG) and 0.87 (PZ) mid-gland, but only about 0.49 / 0.53 in the inferior 20% (apex). CG also falls to about 0.52 in the superior 20% (base). This is the usual apex/base difficulty, where the zones are small and partial-volume effects are strong.

![Confusion matrix](results/figures/06_confusion_matrix.png)
![Volume agreement](results/figures/07_volume_agreement.png)
![Dice along the gland](results/figures/08_dice_along_gland.png)

Qualitative results (mid-gland prediction, plus TP/FP/FN error maps at inferior, mid and superior slices):

![Qualitative predictions](results/figures/09_qualitative_predictions.png)

### Inference variants

| Variant | CG Dice | PZ Dice | Mean |
|---|---|---|---|
| Raw argmax | 0.702 | 0.796 | 0.749 |
| + LCC | 0.702 | 0.796 | 0.749 |
| + flip-TTA + LCC | 0.706 | 0.799 | 0.753 |

LCC changed nothing on these cases (predictions were already single connected components). Flip-TTA gives a small, consistent gain.

![Ablation](results/figures/10_ablation_and_comparison.png)
![Confidence histogram](results/figures/11_confidence_histogram.png)

## Running it

**Google Colab (recommended):** open `bmc_unet_v2.ipynb` in Colab, choose a T4 GPU and put the BMC files in `MyDrive/BMC`.
Then Run all. The first code cell mounts Drive and installs MONAI. Results go to `MyDrive/bmc_unet_results`.

**Locally:**

```bash
pip install -r requirements.txt
export BMC_DIR=/path/to/BMC      # folder with CaseXX.nii.gz and CaseXX_Segmentation.nii.gz
export RESULTS_DIR=results       # optional
export EPOCHS=150                # optional
jupyter nbconvert --to notebook --execute bmc_unet_v2.ipynb
```

Extra switches: if `results/last_state.pth` exists, training resumes from it. Set `REUSE=1` to skip training and only redo
the evaluation and figures from `results/best_model.pth`.

## Limitations

* Only 5 test cases, so the standard deviations are large and differences of about 0.01 Dice between variants are not meaningful.
* Single site (BMC), single seed, no cross-validation.
* The baseline numbers are taken from the original notebook's output, not re-run here.
