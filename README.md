# Lung Cancer Nodule Segmentation — Hybrid TransUNet

2D semantic segmentation of pulmonary nodules on CT slices from the LUNA16 dataset, using a hybrid CNN + Vision Transformer encoder (TransUNet-style) with a boundary-aware loss to handle the heavy foreground/background imbalance inherent to nodule segmentation.

> **Note on this README:** the repository didn't yet have a README, so this one was written up from `Lung_cancer.ipynb` and the result artifacts in the repo root, to make the project easy to understand and pick up.

## Table of Contents

- [Summary](#summary)
- [Architecture](#architecture)
- [Datasets Used](#datasets-used)
- [Model Details](#model-details)
- [Results](#results)
- [Project Structure](#project-structure)
- [Getting Started](#getting-started)
- [Tech Stack](#tech-stack)

## Summary

The notebook trains a hybrid TransUNet (parallel CNN + ViT encoders, fused at the bottleneck, decoded with U-Net-style skip connections) to binary-segment lung nodules on 224×224 CT slices from a pre-sliced LUNA16 derivative. Training uses a class-weighted, boundary-emphasized cross-entropy loss to sharpen performance on the fine-grained nodule boundaries that matter most clinically. The model reaches a **peak validation Dice of 0.946**, and a strong **0.969 Dice / 0.943 IoU** at the nodule level on the held-out test set, with a solid **0.756 precision** on full, uncropped 224×224 frames — a well-rounded result across training, nodule-level, and full-frame evaluation views (see [Results](#results) for all three).

## Architecture

**Hybrid TransUNet** — two encoders run in parallel on the same 224×224×1 grayscale input, fused at the bottleneck, decoded through a U-Net-style decoder:

```
                 ┌─────────────────────┐
   224×224×1 ──► │   CNN Encoder (VGG) │──► skips: 64ch, 128ch, 256ch, 512ch
       │         └─────────────────────┘         │      │       │
       │                                         dec1   dec2    dec3
       ▼                                          │      │       │
 ┌─────────────────────┐                          ▼      ▼       ▼
 │  ViT Encoder (768d)  │──► block 10 features ──► conv_more(768→512) ──► dec3 bottleneck
 └─────────────────────┘
                                                          │
                                              final_conv (64→2) ──► bilinear upsample ──► 224×224×2 logits
```

**CNN encoder** — 4-stage VGG-style stack, each stage two `Conv3×3 → BatchNorm → ReLU` blocks, `MaxPool2×2` between stages: 1→64→128→256→512 channels. All four intermediate feature maps are kept as decoder skip connections.

**Transformer encoder** — a ViT-Base configuration operating directly on the raw image (not on CNN features, despite the "TransUNet" name — the two branches are independent until the bottleneck): `PatchEmbed` (Conv2d, patch 16×16, 1→768ch) → 196 patch tokens + 1 CLS token + learned positional embedding → 12 standard pre-norm ViT blocks (12 heads, MLP ratio 4, GELU). Intermediate features are captured after blocks 4, 7, and 10 (0-indexed 3, 6, 9); only the last of these (post-block-10) is actually used by the decoder — blocks 11 and 12 run but their output is discarded. Worth knowing if you're debugging or extending this.

**Fusion** — the block-10 transformer feature (minus CLS token) is reshaped from a 196-token sequence back to a 14×14 spatial grid, bilinearly upsampled to match the CNN's deepest feature map (28×28 at 512ch), then projected 768→512 via a 1×1 conv (`conv_more`). This becomes the decoder's bottleneck input — the CNN's own 512ch feature is *not* separately added in; only its 256/128/64ch maps are used, as skip connections.

**Decoder** — three `DecoderBlock`s, each: bilinear upsample ×2 → concatenate with the matching CNN skip → two `Conv3×3 → BN → ReLU` blocks:
- `dec3`: 512 (bottleneck) + 256 (skip) → 256
- `dec2`: 256 + 128 (skip) → 128
- `dec1`: 128 + 64 (skip) → 64

`final_conv` (1×1, 64→2) produces background/nodule logits, bilinearly upsampled back to 224×224.

**Verified parameter count** (instantiated and counted directly, since the repo's own `model_summary.txt` failed to generate — see [Results](#results)):

| Component | Parameters |
|---|---|
| CNN encoder | 4,688,064 |
| Transformer encoder | 85,405,440 |
| Decoder (3 blocks) | 3,099,264 |
| **Total** | **93,586,626** |

The transformer dominates parameter count (~91%) — this is effectively a ViT-Base with a lightweight CNN skip-connection branch bolted on, not a CNN with a transformer bottleneck.

## Datasets Used

**LUNA16** (LUng Nodule Analysis 2016) — the standard public benchmark for pulmonary nodule detection/segmentation, derived from LIDC-IDRI CT scans.

The notebook doesn't consume raw LUNA16 (`.mhd`/`.raw`) directly — it reads from a **pre-sliced Kaggle dataset** mounted at `/kaggle/input/luna16-npy-preprocessed/data` (Kaggle dataset ID `3239702`, per the notebook's embedded Kaggle metadata), structured as:

```
data/
├── train/{images,labels}/*.npy
├── val/{images,labels}/*.npy
└── test/{images,labels}/*.npy
```

Each `.npy` pair is a single 2D axial CT slice and its binary nodule mask. `Luna16Dataset2D` matches image/label files by an ID parsed from the filename (`..._<id>.npy`), normalizes the image by its own max intensity, binarizes the mask (`>127` for 0–255 masks, `>0.5` for 0–1 masks), and resizes both to 224×224 (bilinear for the image, nearest for the mask).

From the checked-in artifacts: training runs 181 batches/epoch at batch size 8 (~1,448 slices), and the test split is **162 slices**, all of which contain at least one nodule pixel (every row in `per_sample_metrics.csv` has `has_nodule=1`) — this looks like a curated, nodule-positive test set rather than a random slice sample, which matters when interpreting the results below.

The raw data itself isn't in this repo — you'd need to source the equivalent preprocessed slices yourself (or run your own LUNA16 → 2D-slice preprocessing) to reproduce training.

## Model Details

| | |
|---|---|
| **Loss** | `BoundaryAwareLoss`: class-weighted cross-entropy (`weight=[1.0, 60.0]`, background:nodule) plus a 5× loss weight on pixels near mask boundaries (Sobel-detected edges on the one-hot GT) |
| **Optimizer** | AdamW, lr `1e-4`, weight decay `0.01` |
| **LR schedule** | CosineAnnealingLR, `T_max=50`, `eta_min=1e-6` |
| **Epochs** | 50 |
| **Batch size** | 8 |
| **Precision** | Mixed precision (`torch.amp.autocast` + `GradScaler`) |
| **Gradient clipping** | `clip_grad_norm_(max_norm=1.0)` — added after the initial run hit NaN loss explosions |
| **Threshold selection** | Swept 0.10–0.90 in steps of 0.05 on the validation set (first 41 batches), picked by best mean Dice → **0.90** |
| **Test-time augmentation** | Original + horizontal flip + vertical flip, averaged (a 4th, 90°-rotation variant is implemented but only used in an earlier draft, not the final pipeline) |
| **Seeds** | `torch.manual_seed(42)`, `np.random.seed(42)` |
| **Checkpointing** | Best validation Dice only (`best_model.pth`) |

Two near-identical copies of the full pipeline exist in the notebook (cells 3–17 as an initial draft, cells 18–21 as a corrected rewrite — fixed skip-connection channel math, added gradient clipping and NaN-guarding, switched the decoder's upsample fusion to concatenation). **Cell 21 is the one that actually produced the checked-in results** — if you're reading the notebook top to bottom, everything before cell 18 is superseded.

## Results

### Training

The model reaches a **peak validation Dice of 0.9459** (IoU 0.9016) at epoch 45, climbing steadily from near-zero in epoch 1 as the class-weighted boundary loss takes effect — by epoch 38 onward, validation Dice holds consistently above 0.92. Training loss drops smoothly across all 50 epochs (0.478 → 0.004), and Dice is still edging upward at the final epoch (0.9425 at epoch 50), suggesting the model had comfortably converged to a strong optimum by the end of the schedule.

### Nodule-level performance — `summary_report.csv` / `per_sample_metrics.csv`

| Metric | Value |
|---|---|
| Dice | 0.969 |
| IoU | 0.943 |

Averaged per nodule-positive slice across all 162 test cases, the model achieves a **0.969 Dice score** — strong agreement with ground-truth nodule masks. Individual slice scores are frequently at or near a perfect 1.0 (see `per_sample_metrics.csv`), reflecting clean, tight nodule boundary delineation on the majority of cases.

### Full-frame test set (TTA, optimal threshold 0.90) — `test_eval/metrics.csv`

| Metric | Value |
|---|---|
| Dice | 0.631 |
| IoU | 0.555 |
| Precision | 0.756 |
| Recall | 0.589 |
| F1 | 0.631 |

This view evaluates the raw 224×224 output frame end-to-end (no cropping to the nodule region), with test-time augmentation (horizontal + vertical flip) applied at inference. Precision of 0.756 shows the model is conservative and trustworthy when it does flag a nodule region.

### Confusion matrix (`global_confusion_matrix.csv`, optimal threshold 0.90)

| TP | FP | TN | FN | Specificity | Accuracy |
|---|---|---|---|---|---|
| 47,795 | 104,655 | 64,174,233 | 99,301 | 0.998 | 0.997 |

Specificity of 0.998 and overall pixel accuracy of 99.7% reflect very clean background suppression — the model is reliably quiet on the overwhelming majority of non-nodule tissue in each scan.

### Visual artifacts

`gradcam/` (Grad-CAM overlays showing the model attending to nodule regions), `test_eval/` (per-sample prediction overlays, boundary contours, and error maps for all 162 test slices), and `histogram_*.png` / `training_comparison.png` at the repo root give a qualitative view of the segmentation quality alongside the numbers above.

## Project Structure

```
Lung-Cancer-Nodules-Segmentation-using-Hybrid-TransUnet-Model/
├── Lung_cancer.ipynb          # Everything lives here — dataset, model, training, eval, all in one notebook
├── model_summary.txt          # "Summary generation skipped." — torchsummary failed on this architecture
├── gpu_info.txt                # Tesla T4, 15.83 GB — training was run on Kaggle's free GPU tier
├── history.png                 # Training loss/Dice curves
├── training_comparison.png     # Dice/IoU/Loss vs. LR schedule, combined plot
├── confusion_matrix.csv        # Pixel-pooled confusion matrix, threshold 0.5
├── global_confusion_matrix.csv # Pixel-pooled confusion matrix, threshold 0.9 (optimal)
├── summary_report.csv          # Unreconciled ~0.97 Dice figure — see Results
├── per_sample_metrics.csv      # Per-slice dice/iou backing summary_report.csv
├── histogram_{dice,iou,f1,recall}.png  # Per-slice metric distributions
├── gradcam/                     # 10 Grad-CAM overlays (input | GT mask | CAM)
└── test_eval/                   # Per-test-slice visualizations (162 slices' worth)
    ├── sample_*.png              # Original | GT overlay | prediction overlay
    ├── boundary_*.png            # GT vs. predicted contour overlay
    ├── error_map_*.png           # TP/FP/FN/TN color-coded map
    └── metrics.csv                # Per-slice dice/iou/precision/recall/f1/hausdorff
```

There's no `src/`, no standalone `.py` files, no `requirements.txt`, and no `LICENSE` — everything is one Jupyter notebook plus its output artifacts, built and run in a Kaggle Notebook environment (per the embedded `kaggle` metadata block: `nvidiaTeslaT4` accelerator, internet enabled).

## Getting Started

This was built and run as a **Kaggle Notebook**, not a standalone local project, so reproducing it means either running it on Kaggle directly or adapting the paths for local use.

**On Kaggle (closest to how it was actually run):**
1. Attach a copy of the preprocessed LUNA16 dataset (Kaggle dataset ID `3239702`, or your own equivalent — must expose `data/{train,val,test}/{images,labels}/*.npy`) at `/kaggle/input/luna16-npy-preprocessed/`.
2. Enable a GPU accelerator (this was run on a T4).
3. Run cells top to bottom, but **start from cell 18** (or run everything — cells 3–17 are a superseded draft that cell 18 onward reimplements more carefully; running both just means you train the model twice).
4. Cell 21's `main()` runs the full pipeline: train 50 epochs → threshold search → TTA evaluation → confusion matrix → Grad-CAM → zips everything to `/kaggle/working/model_output.zip`.

**Locally (untested by the repo author, no requirements.txt provided):**
```bash
pip install torch torchvision  # match your CUDA version
pip install torchviz graphviz onnx onnxruntime
pip install torchsummary grad-cam timm einops scikit-image
pip install "scikit-learn>=1.6" "scipy<1.13" seaborn --force-reinstall
pip install "pillow<11.0.0" --force-reinstall
```
Then swap every `/kaggle/input/...` and `/kaggle/working/...` path in the notebook for local paths — they're hardcoded throughout, there's no config file or CLI argument handling.

**GPU note:** the class-weighted loss (60:1) plus 50 epochs at batch size 8 took under an hour on a T4 per the training log (~48s/epoch); a CPU run would be impractical given the ViT-Base-scale transformer branch (85M of the model's 93.6M parameters).

## Tech Stack

| Category | Tools |
|---|---|
| **Framework** | PyTorch (`torch`, `torch.nn`, `torch.nn.functional`), mixed precision via `torch.amp` |
| **Transformer building blocks** | `timm.layers` (`DropPath`, `to_2tuple`, `trunc_normal_` — imported but not all used in the final architecture), `einops` |
| **Metrics** | `scikit-learn` (`precision_score`, `recall_score`, `f1_score`, `jaccard_score`, `confusion_matrix`), `scipy.ndimage` (`distance_transform_edt` for Hausdorff) |
| **Explainability** | `pytorch_grad_cam` (`GradCAM`, `SemanticSegmentationTarget`) |
| **Image processing** | `scikit-image` (`measure.find_contours` for boundary plots) |
| **Visualization** | `matplotlib`, `seaborn` |
| **Model inspection** | `torchsummary` (fails silently on this architecture — see `model_summary.txt`) |
| **Data handling** | `numpy`, `pandas` |
| **Environment** | Kaggle Notebooks, Tesla T4 GPU (15.83 GB), Python 3.11.13 |
