<div align="center">

# DiffusionOOD

**Conditional Diffusion Models for Out-of-Distribution Detection**

[![CI](https://github.com/ahmed-3m/DiffusionOOD/actions/workflows/ci.yml/badge.svg)](https://github.com/ahmed-3m/DiffusionOOD/actions/workflows/ci.yml)
[![Python 3.10+](https://img.shields.io/badge/python-3.10+-blue.svg)](https://www.python.org/downloads/)
[![PyTorch 2.0+](https://img.shields.io/badge/pytorch-2.0+-ee4c2c.svg)](https://pytorch.org/)
[![Lightning](https://img.shields.io/badge/lightning-2.0+-792ee5.svg)](https://lightning.ai/)
[![License: MIT](https://img.shields.io/badge/License-MIT-green.svg)](LICENSE)

Code for the binary CIFAR-10 (airplane-vs-rest) track of my Master's thesis at JKU Linz.

[Hugging Face Weights](https://huggingface.co/ahmed-3m/DiffusionOOD) · [JKU Library Record](https://epub.jku.at/obvulihs/content/titleinfo/14374221) · [Case Study](https://ahmed-3m.github.io/case-studies/diffusion-ood/) · [Thesis PDF](https://ahmed-3m.github.io/Mohammed_Ahmed_Thesis_Diffusion_OOD_Detection.pdf)

[Overview](#overview) · [Separation Loss](#key-innovation-separation-loss) · [Method](#method) · [Results](#results) · [Ablations](#ablation-studies) · [Quick Start](#quick-start) · [Citation](#citation)

</div>

<p align="center">
  <img src="assets/method_pipeline.png" width="92%" alt="DiffusionOOD training and inference schematic"/>
</p>

---

## Overview

This repository implements a binary conditional diffusion model for out-of-distribution (OOD) detection
on a **binary airplane-vs-rest (single ID class)** CIFAR-10 split (`id_class = 0` vs. the remaining nine
classes as OOD-proxy). Because this is a binary single-ID-class formulation, these results are **not
comparable to multi-class CIFAR-10 OOD leaderboards**. The core idea is simple: train a UNet to denoise
images under two competing class conditions — one for in-distribution (ID) samples and one for
OOD-proxy samples — then use the difference in reconstruction error at inference to score new inputs.

**Highlights** (each line says how the number was measured):

- **99.03% ± 0.07% AUROC** within-CIFAR (binary airplane-vs-rest, single ID class, λ=0.02): the mean of the best
  validation AUROC that each of three seeds reached during training (K=15), not a separate final test
- With the separation loss, the three-seed mean is **+6.5 pp** higher (92.52% ± 11.07% → 99.03% ± 0.07%) and the seed
  spread falls from **±11.07% to ±0.07%**. The two sides were not measured the same way: the λ=0 runs were scored
  separately after training
- Separate evaluation after training, from saved raw scores: **98.98% AUROC, 4.7% FPR@95, 99.87% AUPR**
  (seed 42, λ=0.01, K=50, final training checkpoint)
- **Zero-shot** transfer of that same λ=0.01 model to five external OOD datasets: **90.50–96.97% AUROC** (mean 94.17%)
- K=10 scoring runs ~5× faster than K=50 while still reaching **98.19% AUROC** (seed 42, λ=0.01)

The same conditional-diffusion scoring idea was also applied to an industrial inkjet print
quality-control task; that second track lives in the companion repository
[InkjetOOD](https://github.com/ahmed-3m/InkjetOOD).

---

## Key Innovation: Separation Loss

<p align="center">
  <img src="assets/lambda_sweep.png" width="88%" alt="Separation loss weight sweep: Within-CIFAR and SVHN AUROC plus best epochs"/>
</p>

Standard conditional diffusion models often learn class-conditional representations that are not
well-separated — both conditions produce similar reconstruction errors, which limits OOD
discrimination.

The separation loss adds an explicit training signal that pushes the two class conditions apart:

```
L_total = L_MSE + λ · L_sep
```

where `L_sep = -MSE(pred_c0, pred_c1)` maximises the prediction divergence between conditions
during training.

**λ sweep (Within-CIFAR AUROC, three-seed mean ± std for λ ∈ {0, 0.01, 0.02}, seed-42 otherwise):**

| λ | Within-CIFAR AUROC | Best epoch (seed 42) | SVHN AUROC |
|---|---|---|---|
| 0 (no separation) | 92.52% ± 11.07% | 79 | 100.0% † |
| 0.001 | 97.32% | 19 | 92.0% |
| 0.01 | 98.82% ± 0.06% | 19 | 90.5% |
| **0.02** | **99.03% ± 0.07%** | 29 | 96.6% |
| 0.05 | 98.51% | 19 | 97.3% |
| 0.10 | 96.67% | 149 | 86.9% † |

For λ > 0, the Within-CIFAR values are the best validation AUROC recorded during training: K=15, mid-focus
timesteps, on class-balanced images resampled from the CIFAR-10 test set. The λ=0 seeds were scored separately
after training.

† Documented artefact points kept for traceability: the λ=0 SVHN value (100%) stems from a
scoring-direction artefact on degenerate near-zero difference scores.

The stability story is the point. Without separation, the three seeds land at 79.73%, 98.81% and
99.01% — conditioning alone works for some seeds and fails for others. With λ=0.02 the seeds land at
99.11%, 98.95% and 99.04% (best validation AUROC in training): the mean is +6.5 pp higher and the spread between
seeds nearly disappears.
At λ=0.10 the separation objective starts to dominate the denoising loss (96.67%, unusually late
convergence at epoch 149).

---

## Method

The OOD score for a test image **x** is computed as follows:

1. **Sample** *K* random timesteps `t₁ … t_K` and add Gaussian noise to **x** at each level.
2. **Denoise** each noisy image under both class conditions: `c=0` (ID) and `c=1` (OOD-proxy).
   Record the per-condition reconstruction MSE.
3. **Score**: `OOD_score(x) = mean_k [ MSE(c=0, k) − MSE(c=1, k) ]`

A higher score means the model reconstructs **x** better under the OOD condition than under the ID
condition — indicating the image is likely out-of-distribution.

<p align="center">
  <img src="assets/per_timestep_error.png" width="82%" alt="Mean reconstruction error per timestep for ID and OOD samples under both conditions"/>
</p>

The per-timestep view shows where the signal lives: mean reconstruction error as a function of
timestep *t* for ID and OOD samples under both conditions (shaded bands: one standard deviation).
The gap between the `c=0` and `c=1` curves is what the score aggregates across timesteps.

No test-time fine-tuning, no density estimation, no external features — just forward passes
through the denoiser.

---

## Results

### CIFAR-10 OOD Detection

*Scope: all CIFAR-10 results use a **binary airplane-vs-rest (single ID class)** split and are **not
comparable to multi-class CIFAR-10 OOD leaderboards**.*

<p align="center">
  <img src="assets/val_auroc_seeds.png" width="47%" alt="Validation AUROC across seeds 42/123/456"/>
  &nbsp;&nbsp;
  <img src="assets/score_threshold_calibration.png" width="47%" alt="Within-CIFAR score distribution with TPR-95 operating threshold"/>
</p>

*Left: best validation AUROC of the λ=0.02 runs (seeds 42/123/456, K=15), from checkpoint metadata. These are
the three values behind 99.03%.
Right: Within-CIFAR score distribution of the separate seed-42 evaluation (λ=0.01, K=50), with the
operating threshold selected at TPR = 95%
(FPR@95 = 4.7%).*

| Dataset | Type | AUROC | FPR@95 | AUPR |
|---|---|---|---|---|
| Within-CIFAR (binary airplane-vs-rest, single ID class; best validation AUROC in training, three seeds, λ=0.02, K=15) | — | **99.03% ± 0.07%** | — | — |
| Within-CIFAR (binary airplane-vs-rest, single ID class; separate evaluation, seed 42, λ=0.01, K=50) | Within | **98.98%** | 4.7% | 99.87% |
| CIFAR-100 | Near OOD | 96.97% | 14.8% | 99.65% |
| Places365 | Far OOD | 96.50% | 15.4% | 99.57% |
| FashionMNIST | Far OOD | 94.03% | 20.5% | 99.16% |
| Textures (DTD) | Far OOD | 92.84% | 30.1% | 95.97% |
| SVHN | Far OOD | 90.50% | 27.0% | 99.38% |

*External datasets are evaluated zero-shot against the full CIFAR-10 test reference pool
with the same model and settings as the separate within-CIFAR evaluation (seed 42, λ=0.01, K=50,
difference scoring, `mid_focus` timesteps). The three-seed row is the mean of the best validation AUROC
of the λ=0.02 runs (seeds 42/123/456, K=15). That validation used class-balanced images resampled from
the CIFAR-10 test set, and the same score selected the checkpoint. All CIFAR-10 rows follow the binary
airplane-vs-rest (single ID class) split and are not comparable to multi-class CIFAR-10 OOD
leaderboards.*

### Comparison with One-Class Baselines (CIFAR-10, airplane class)

| Method | Type | AUROC |
|---|---|---|
| OC-SVM (raw pixels) | One-class | 63.0% |
| Deep SVDD | One-class | 61.7% |
| DROCC | One-class | 81.7% |
| CSI | Contrastive | 89.8% |
| PANDA | Pretrained + OC | 95.4% |
| Mean-Shifted C.L. | Contrastive | 97.5% |
| Binary CDM (λ=0, ours) | Generative | 92.52% ± 11.07% |
| **Binary CDM (λ=0.02, ours)** | Generative + sep. loss | **99.03% ± 0.07%** |

*Baseline values are the numbers published by the original papers (or as reproduced by the PANDA
paper) under the same one-vs-rest protocol. The comparison is asymmetric: the CDM is trained with
an OOD-proxy class, whereas the one-class baselines see only ID samples. The λ=0.02 value is the best
validation AUROC during training; the λ=0 value was scored separately after training.*

### Industrial application

The same scoring idea was applied to industrial inkjet print quality control: a `YOLOv8m` detector
localises eight print features on experimental prints, and a crop-level conditional diffusion model
scores each crop under stratified 5-fold cross-validation on the `FTI_Zer0P` dataset from
PROFACTOR GmbH, reaching **0.8673 ± 0.0230 AUROC** at the λ=0 baseline (separation loss yielded no
statistically significant improvement after Holm correction, *p* > 0.05). Code, dataset
documentation and results for that track — including the cross-domain analysis of where separation
loss does and does not help — live in the companion repository
**[InkjetOOD](https://github.com/ahmed-3m/InkjetOOD)**.

---

## Installation

```bash
git clone https://github.com/ahmed-3m/DiffusionOOD.git
cd DiffusionOOD
pip install -e .
```

For development (lint + tests):

```bash
pip install -e ".[dev]"
```

CIFAR-10 data is downloaded automatically on first run.

---

## Quick Start

### Training

Single seed:

```bash
python scripts/train.py \
    --separation_loss_weight 0.02 \
    --scoring_method difference \
    --max_epochs 200 \
    --seed 42
```

Full 3-seed study (`λ=0.02`, seeds `42`/`123`/`456`; the script uses `K=10` for in-training validation, then evaluates the three checkpoints on the test set at `K=50`. The published 99.03% is not the output of that last step: it is the mean best validation AUROC of the original runs, at `K=15`):

```bash
bash scripts/run_three_seeds.sh
```

To disable W&B logging on a single run:

```bash
python scripts/train.py --wandb_mode disabled
```

### Evaluation

Single checkpoint (within-CIFAR test set; `K=50` with the default `mid_focus` timesteps, as in the published seed-42 evaluation, which scored that run's `last.ckpt`):

```bash
python scripts/evaluate.py \
    --checkpoint_path outputs/run_name/last.ckpt \
    --num_trials 50 \
    --id_class 0
```

Multi-seed within-CIFAR and external OOD evaluation from a 3-seed training directory (reports the mean ± std over the seeds. The published external results are a different run: seed 42, λ=0.01, `--timestep_mode mid_focus`. This command on λ=0.02 checkpoints will not reproduce them):

```bash
python scripts/evaluate_external_ood.py \
    --results_dir outputs/three_seeds \
    --num_trials 50 \
    --scoring_method difference \
    --timestep_mode uniform
```

### Python API

```python
import torch
from src.lightning_module import DiffusionClassifierOOD
from src.scoring import diffusion_classifier_score

model = DiffusionClassifierOOD.load_from_checkpoint("best.ckpt")
model.eval()

# images: torch.Tensor [B, 3, 32, 32], normalised to [-1, 1]
with torch.no_grad():
    scores, predictions = diffusion_classifier_score(
        model.model, model.scheduler, images, num_trials=50
    )
# scores > 0  →  likely OOD
```

---

## Configuration

<details>
<summary>Key hyperparameters</summary>

| Parameter | Default | Description |
|-----------|---------|-------------|
| `separation_loss_weight` | 0.01 | λ in L_total. Use 0.02 for best AUROC. |
| `num_trials` | 10 | Monte Carlo timestep samples *K* for in-training validation (`train.py`). At λ=0.01, K=10 is ~5× faster than K=50 with 0.45 pp AUROC difference (98.19% vs. 98.64%). The published three-seed validation scores used K=15, and the separate seed-42 evaluation used K=50. |
| `scoring_method` | `difference` | `difference` or `ratio`. Difference has lower FPR@95 within-CIFAR. |
| `timestep_mode` | `mid_focus` | Timestep sampling. `uniform` gives marginally higher AUROC. |
| `learning_rate` | 1e-4 | AdamW LR with cosine decay. |
| `max_epochs` | 200 | Early stopping patience = 30 epochs. |
| `id_class` | 0 | CIFAR-10 class to treat as ID (0 = airplane). |

</details>

<details>
<summary>Project structure</summary>

```
DiffusionOOD/
├── assets/                  # Figures for this README
├── configs/
│   └── default.py           # Dataclass configs
├── src/
│   ├── model.py             # ConditionalUNet
│   ├── data.py              # CIFAR10BinaryDataModule
│   ├── lightning_module.py  # Training loop + separation loss
│   ├── scoring.py           # diffusion_classifier_score (Algorithm 1)
│   ├── metrics.py           # AUROC, FPR@95, AUPR
│   ├── plotting.py          # Evaluation plots
│   └── utils.py             # Callbacks, checkpointing
├── scripts/
│   ├── train.py
│   ├── evaluate.py
│   ├── run_ablations.py
│   └── evaluate_external_ood.py
├── tests/
├── download_weights.py
├── pyproject.toml
└── requirements.txt
```

</details>

---

## Ablation Studies

The ablation figures come from separate scoring runs of a seed-42, λ=0.01 model. Compare them with each other, not with
the 98.98% evaluation, which used the final training checkpoint.

### Monte Carlo trials (K)

<p align="center">
  <img src="assets/k_ablation.png" width="72%" alt="K trials vs AUROC and inference time"/>
</p>

Accuracy saturates quickly — K=10 achieves 98.19% AUROC at 5× the throughput of K=50, and the curve
flattens after K=25. Even K=1 reaches 91.00% AUROC in under 2 minutes per 10K images (seed 42, λ=0.01).

### Timestep sampling strategy

<p align="center">
  <img src="assets/timestep_strategies.png" width="72%" alt="AUROC for uniform, stratified and mid-focus timestep sampling"/>
</p>

Uniform sampling is best (Within-CIFAR 98.87%, SVHN 95.44%), stratified sampling is close
(98.81% / 94.98%), and mid-focus underperforms on both datasets (98.55% / 93.80%) — suggesting the
OOD signal is distributed across noise levels rather than concentrated in the mid-range (seed 42,
λ=0.01, K=50).

### Scoring method

<p align="center">
  <img src="assets/scoring_methods.png" width="72%" alt="AUROC for difference, ratio and ID-error-only scoring"/>
</p>

Difference and ratio scoring both perform well, while ID-error-only scoring degrades severely:
78.30% AUROC within-CIFAR and a collapse on SVHN (20.23% AUROC; seed 42, λ=0.01, K=50). Contrastive
conditioning — scoring against *both* conditions — is essential.

---

## Citation

```bibtex
@mastersthesis{mohammed2026diffusionood,
  author  = {Mohammed, Ahmed},
  title   = {Conditional Diffusion Models as Generative Classifiers for
             Out-of-Distribution Detection in Inkjet Print Quality Control},
  school  = {Johannes Kepler University Linz},
  year    = {2026},
  type    = {Master's Thesis},
  url     = {https://epub.jku.at/obvulihs/content/titleinfo/14374221},
}
```

---

## Acknowledgments

This work was conducted at the Institute for Machine Learning, Johannes Kepler University Linz,
supervised by Prof. Sepp Hochreiter, with Claus Hofmann, MSc as assistant supervisor, and in
cooperation with PROFACTOR GmbH (Steyr, Austria). Supported by the Government of Upper Austria
(project Zer0P).

---

## License

MIT — see [LICENSE](LICENSE).

---

**By Ahmed Mohammed** — AI/ML engineer, Linz · [OOD case study](https://ahmed-3m.github.io/case-studies/diffusion-ood/) · [Hugging Face](https://huggingface.co/ahmed-3m/DiffusionOOD) · [JKU Record](https://epub.jku.at/obvulihs/content/titleinfo/14374221) · [Thesis PDF](https://ahmed-3m.github.io/Mohammed_Ahmed_Thesis_Diffusion_OOD_Detection.pdf) · [Portfolio](https://ahmed-3m.github.io) · [LinkedIn](https://www.linkedin.com/in/ahmed-3m/)
