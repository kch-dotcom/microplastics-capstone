# Phase 2: Transfer-Learning Strategies with a Unified Bilinear Input

**Revised:** 2026-11-03  
**Scope:** 3 backbones × 3 training strategies = 9 configurations, 27 seed runs.  
**Input:** Bilinear only; this revision summarizes retained results without retraining.

## Abstract

This phase compares ResNet-18, EfficientNet-B0 and MobileViT-Small under frozen-backbone, full-fine-tuning and sequential freeze–fine-tune training. With a unified Bilinear input, MobileViT-Small / Freeze_then_Fine-tune has the highest mean validation macro-F1 (0.8860 ± 0.0142). ResNet-18 / Freeze achieves 0.8806 ± 0.0066 with a shorter runtime. EfficientNet-B0 / Freeze_then_Fine-tune achieves 0.8797 ± 0.0078, close to its Freeze baseline (0.8779 ± 0.0069). These are exploratory results on one fixed split.

## 1. Input policy and experimental scope

All subsequent model comparisons use RGB images, central square padding with median border color and Bilinear resizing to 224 × 224. Training reads the prepared images without another resize. Bilinear is the project's chosen common input; this report does not claim it is the highest-scoring interpolation method. The earlier interpolation comparison and initial screening remain historical records of input selection. Their multi-method results are outside the scope of this report.

## 2. Experimental protocol

The dataset contains 4,795 images. All 9 phase-2 and 36 retained phase-3 split manifests were verified to be byte-identical, and their recorded source groups are disjoint across partitions.

| Split | hard | line | pellet | foam | Total |
| --- | --- | --- | --- | --- | --- |
| train | 2441 | 477 | 317 | 114 | 3349 |
| validation | 472 | 88 | 76 | 38 | 674 |
| test | 574 | 94 | 76 | 28 | 772 |

Each configuration uses ImageNet-pretrained weights, Adam, batch size 32, 15 epochs, and seeds 42, 43 and 44. Freeze trains the head at learning rate 0.001. Fine-tune trains the complete network at 0.0001. Freeze_then_Fine-tune trains the head for 5 epochs at 0.001, then the complete network for 10 epochs at 0.0001, recreating the optimizer at the transition. Frozen backbones remain in evaluation mode to preserve statistics. ResNet-18 and EfficientNet-B0 use ImageNet normalization; MobileViT-Small uses identity normalization after conversion to [0, 1]. These are comparisons of the implemented recipes.

All phase-2 runs use training-class-weighted cross-entropy, with weight N_train / (4 × class_count), plus random horizontal and vertical flips. The checkpoint with highest validation macro-F1 is selected; the earliest epoch breaks ties. Test evaluation follows checkpoint selection.

## 3. Complete retained results

Ranked by mean validation macro-F1. Each mean and sample standard deviation is calculated from three seed runs. Runtime is recorded all-seed elapsed time in minutes, including evaluation and excluding earlier preprocessing and final artifact export.

| Rank | Backbone | Strategy | Validation macro-F1 | Test macro-F1 | Test balanced accuracy | Minutes (3 seeds) | Evidence |
| --- | --- | --- | --- | --- | --- | --- | --- |
| 1 | MobileViT-Small | Freeze_then_Fine-tune | 0.8860 ± 0.0142 | 0.8564 ± 0.0221 | 0.9038 ± 0.0037 | 15.69 | [REPORT](Bilinear/MobileViT-Small/Freeze_then_Fine-tune/REPORT.md) |
| 2 | ResNet-18 | Freeze | 0.8806 ± 0.0066 | 0.8398 ± 0.0038 | 0.8835 ± 0.0098 | 8.44 | [REPORT](Bilinear/ResNet-18/Freeze/REPORT.md) |
| 3 | EfficientNet-B0 | Freeze_then_Fine-tune | 0.8797 ± 0.0078 | 0.8586 ± 0.0168 | 0.8963 ± 0.0053 | 11.18 | [REPORT](Bilinear/EfficientNet-B0/Freeze_then_Fine-tune/REPORT.md) |
| 4 | EfficientNet-B0 | Freeze | 0.8779 ± 0.0069 | 0.8551 ± 0.0123 | 0.8978 ± 0.0048 | 8.47 | [REPORT](Bilinear/EfficientNet-B0/Freeze/REPORT.md) |
| 5 | ResNet-18 | Freeze_then_Fine-tune | 0.8771 ± 0.0048 | 0.8449 ± 0.0076 | 0.8815 ± 0.0117 | 9.24 | [REPORT](Bilinear/ResNet-18/Freeze_then_Fine-tune/REPORT.md) |
| 6 | ResNet-18 | Fine-tune | 0.8730 ± 0.0285 | 0.8533 ± 0.0150 | 0.8960 ± 0.0157 | 9.91 | [REPORT](Bilinear/ResNet-18/Fine-tune/REPORT.md) |
| 7 | MobileViT-Small | Fine-tune | 0.8533 ± 0.0189 | 0.8628 ± 0.0065 | 0.9063 ± 0.0063 | 17.31 | [REPORT](Bilinear/MobileViT-Small/Fine-tune/REPORT.md) |
| 8 | EfficientNet-B0 | Fine-tune | 0.8516 ± 0.0334 | 0.8451 ± 0.0181 | 0.8861 ± 0.0058 | 12.56 | [REPORT](Bilinear/EfficientNet-B0/Fine-tune/REPORT.md) |
| 9 | MobileViT-Small | Freeze | 0.8456 ± 0.0091 | 0.8256 ± 0.0110 | 0.8936 ± 0.0047 | 10.34 | [REPORT](Bilinear/MobileViT-Small/Freeze/REPORT.md) |

## 4. Interpretation and phase-3 candidates

- **ResNet-18:** Freeze has the highest validation mean among its three strategies and takes 8.44 minutes. Retain Freeze for the next phase.
- **EfficientNet-B0:** Freeze_then_Fine-tune improves mean validation macro-F1 by only 0.0018 over Freeze and takes 11.18 versus 8.47 minutes. Retain both to inspect whether imbalance interventions change this tradeoff.
- **MobileViT-Small:** Freeze_then_Fine-tune has the highest validation mean among its three strategies. Retain this strategy.

These choices yield four Bilinear configurations in phase 3: ResNet-18 / Freeze, EfficientNet-B0 / Freeze, EfficientNet-B0 / Freeze_then_Fine-tune and MobileViT-Small / Freeze_then_Fine-tune. This phase does not establish a final overall winner: the following phase changes loss, sampling or augmentation.

## 5. Limits and traceability

All comparisons use one fixed source-group split and three training seeds. Mean ± sample standard deviation measures training variability, not uncertainty across data partitions. Recorded source groups are disjoint; source annotation and fallback grouping accuracy were not re-audited in this revision. Select configurations using validation macro-F1; test scores are descriptive only. Repeated comparisons on this split do not establish statistical superiority or independent generalization.

Phase-2 weighted loss plus random flips is not the clean control for phase-3 isolated interventions. Use each phase-3 No_weighting_alpha_0 experiment as its baseline. Timing comparisons use recorded runs on NVIDIA GeForce RTX 5070 Ti Laptop GPU; warmup, caches and workload can affect elapsed time. Test throughput includes data loading, device transfers and metrics, and is not model-only inference speed.

Each evidence link opens the retained configuration report with its configuration, seed results, per-class metrics and confusion matrix. Summaries were recalculated from outputs/results.csv and cross-checked against outputs/experiment_results.json. Original notebooks, results, checkpoints and per-configuration reports were preserved. Split-manifest SHA-256: `c70f8c9b1a659c22bf9e636cd079ead99a1bbd37512356f7a3badfd33e1a5d86`.
