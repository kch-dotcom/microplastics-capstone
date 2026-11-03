# Phase 3: Class-Imbalance Interventions with a Unified Bilinear Input

**Revised:** 2026-11-03  
**Scope:** 4 configurations × 9 interventions = 36 experiments, 108 seed runs, 15 epochs per run.  
**Source:** Retained Bilinear experiments; this is a summary revision without retraining.

## 1. Main findings

The recommended working configuration is **Bilinear → EfficientNet-B0 → Freeze → unweighted cross-entropy, ordinary sampling, no augmentation**. Validation macro-F1 is **0.9356 ± 0.0048**, test macro-F1 is **0.9168 ± 0.0056**, and elapsed time for three seeds is **8.44 minutes**. Its validation mean is tied for highest among the 36 retained experiments. The matching Freeze_then_Fine-tune experiment takes 11.37 minutes; all three selected checkpoints occur at epoch 5, with identical per-seed validation and test metrics. Weight tensors were not rechecked in this revision, so identical metrics are not presented as verified weight identity.

For all four configurations, the unweighted control has a higher validation mean than light or full weighting. In seed-matched comparisons, no weighting exceeds full weighting in **11/12** pairs. These pairs are not independent and this count is not a significance test.

## 2. Input policy and retained configurations

All subsequent experiments use RGB images, central square padding with median border color, and Bilinear resizing to 224 × 224. Bilinear is the selected common input, not a claim that it ranked first in the earlier interpolation screening. Historical interpolation comparisons and screening records remain outside this report's ranking scope.

| ID | Input | Backbone | Strategy |
| --- | --- | --- | --- |
| C1 | Bilinear | ResNet-18 | Freeze |
| C2 | Bilinear | EfficientNet-B0 | Freeze |
| C3 | Bilinear | EfficientNet-B0 | Freeze_then_Fine-tune |
| C4 | Bilinear | MobileViT-Small | Freeze_then_Fine-tune |

Each configuration includes no weighting, light weighting, full weighting, random oversampling, rotations of 90°, 180° and 270°, horizontal flip and vertical flip.

## 3. Protocol and comparison rules

| Split | hard | line | pellet | foam | Total |
| --- | --- | --- | --- | --- | --- |
| train | 2441 | 477 | 317 | 114 | 3349 |
| validation | 472 | 88 | 76 | 38 | 674 |
| test | 574 | 94 | 76 | 28 | 772 |

All 45 retained phase-2/phase-3 split manifests are byte-identical and recorded source groups are disjoint across partitions. Training uses Adam, batch size 32, seeds 42/43/44, and 15 epochs. Freeze trains the head at 0.001. Freeze_then_Fine-tune trains the head for 5 epochs at 0.001, then the entire network for 10 epochs at 0.0001. Frozen backbones stay in evaluation mode. ResNet-18 and EfficientNet-B0 use ImageNet normalization; MobileViT-Small uses identity normalization after conversion to [0, 1]. The highest validation macro-F1 selects the checkpoint; earliest epoch resolves ties.

- **Control:** unweighted cross-entropy, ordinary shuffled sampling, no augmentation.
- **Weighting:** weights from original training counts; full weight N_train / (4 × n_c), light weight its square root; no oversampling or augmentation.
- **Oversampling:** unweighted loss; exactly 2,441 reads per class per epoch, retaining every original and sampling additional minority instances with replacement; no duplicate image files.
- **Augmentation:** unweighted loss; originals plus one specified deterministic view per minority image (line, pellet, foam), with hard unchanged. Rotations are counterclockwise, and each transformation is a separate experiment.

Controls and weighting use 3,349 reads per epoch, augmentation 4,257, and oversampling 9,764. Validation and test sets are not expanded or resampled. Equal epochs do not imply equal optimizer updates. Phase-2 weighted loss plus random flips is not the clean baseline for these isolated interventions.

## 4. All retained results

Mean ± sample standard deviation across three seeds. Δ is the validation-mean difference from the matching unweighted control. Runtime is recorded all-seed elapsed time including evaluation, excluding earlier preprocessing and final artifact export.

### C1: ResNet-18 / Freeze

| Intervention | Validation macro-F1 | Δ vs no weighting | Test macro-F1 | Minutes (3 seeds) | Evidence |
| --- | --- | --- | --- | --- | --- |
| No weighting | 0.9086 ± 0.0028 | +0.0000 | 0.8730 ± 0.0094 | 7.77 | [REPORT](Bilinear/ResNet-18/Freeze/1_class_weighting/No_weighting_alpha_0/REPORT.md) |
| Light weighting α=0.5 | 0.8955 ± 0.0045 | -0.0131 | 0.8624 ± 0.0072 | 7.70 | [REPORT](Bilinear/ResNet-18/Freeze/1_class_weighting/Light_weighting_alpha_0.5/REPORT.md) |
| Full weighting α=1 | 0.8842 ± 0.0041 | -0.0244 | 0.8593 ± 0.0015 | 7.73 | [REPORT](Bilinear/ResNet-18/Freeze/1_class_weighting/Current_weighting_alpha_1/REPORT.md) |
| Random oversampling | 0.8729 ± 0.0056 | -0.0357 | 0.8320 ± 0.0057 | 20.07 | [REPORT](Bilinear/ResNet-18/Freeze/2_random_oversampling/Balance_to_majority/REPORT.md) |
| Rotation 90° | 0.9097 ± 0.0015 | +0.0011 | 0.8785 ± 0.0027 | 9.46 | [REPORT](Bilinear/ResNet-18/Freeze/3_data_augmentation/Rotation_90/REPORT.md) |
| Rotation 180° | 0.9086 ± 0.0057 | +0.0001 | 0.8803 ± 0.0154 | 9.43 | [REPORT](Bilinear/ResNet-18/Freeze/3_data_augmentation/Rotation_180/REPORT.md) |
| Rotation 270° | 0.9112 ± 0.0019 | +0.0026 | 0.8694 ± 0.0164 | 9.46 | [REPORT](Bilinear/ResNet-18/Freeze/3_data_augmentation/Rotation_270/REPORT.md) |
| Horizontal flip | 0.9037 ± 0.0038 | -0.0049 | 0.8668 ± 0.0056 | 9.45 | [REPORT](Bilinear/ResNet-18/Freeze/3_data_augmentation/Horizontal_flip/REPORT.md) |
| Vertical flip | 0.9117 ± 0.0039 | +0.0031 | 0.8799 ± 0.0029 | 9.43 | [REPORT](Bilinear/ResNet-18/Freeze/3_data_augmentation/Vertical_flip/REPORT.md) |

### C2: EfficientNet-B0 / Freeze

| Intervention | Validation macro-F1 | Δ vs no weighting | Test macro-F1 | Minutes (3 seeds) | Evidence |
| --- | --- | --- | --- | --- | --- |
| No weighting | 0.9356 ± 0.0048 | +0.0000 | 0.9168 ± 0.0056 | 8.44 | [REPORT](Bilinear/EfficientNet-B0/Freeze/1_class_weighting/No_weighting_alpha_0/REPORT.md) |
| Light weighting α=0.5 | 0.9110 ± 0.0127 | -0.0246 | 0.8800 ± 0.0100 | 8.52 | [REPORT](Bilinear/EfficientNet-B0/Freeze/1_class_weighting/Light_weighting_alpha_0.5/REPORT.md) |
| Full weighting α=1 | 0.8859 ± 0.0032 | -0.0498 | 0.8538 ± 0.0052 | 8.51 | [REPORT](Bilinear/EfficientNet-B0/Freeze/1_class_weighting/Current_weighting_alpha_1/REPORT.md) |
| Random oversampling | 0.8744 ± 0.0052 | -0.0613 | 0.8515 ± 0.0028 | 22.09 | [REPORT](Bilinear/EfficientNet-B0/Freeze/2_random_oversampling/Balance_to_majority/REPORT.md) |
| Rotation 90° | 0.9308 ± 0.0102 | -0.0048 | 0.9104 ± 0.0021 | 10.46 | [REPORT](Bilinear/EfficientNet-B0/Freeze/3_data_augmentation/Rotation_90/REPORT.md) |
| Rotation 180° | 0.9279 ± 0.0072 | -0.0078 | 0.9158 ± 0.0121 | 10.43 | [REPORT](Bilinear/EfficientNet-B0/Freeze/3_data_augmentation/Rotation_180/REPORT.md) |
| Rotation 270° | 0.9312 ± 0.0073 | -0.0045 | 0.9132 ± 0.0133 | 10.93 | [REPORT](Bilinear/EfficientNet-B0/Freeze/3_data_augmentation/Rotation_270/REPORT.md) |
| Horizontal flip | 0.9345 ± 0.0068 | -0.0011 | 0.9132 ± 0.0086 | 10.46 | [REPORT](Bilinear/EfficientNet-B0/Freeze/3_data_augmentation/Horizontal_flip/REPORT.md) |
| Vertical flip | 0.9331 ± 0.0066 | -0.0025 | 0.9181 ± 0.0106 | 10.44 | [REPORT](Bilinear/EfficientNet-B0/Freeze/3_data_augmentation/Vertical_flip/REPORT.md) |

### C3: EfficientNet-B0 / Freeze_then_Fine-tune

| Intervention | Validation macro-F1 | Δ vs no weighting | Test macro-F1 | Minutes (3 seeds) | Evidence |
| --- | --- | --- | --- | --- | --- |
| No weighting | 0.9356 ± 0.0048 | +0.0000 | 0.9168 ± 0.0056 | 11.37 | [REPORT](Bilinear/EfficientNet-B0/Freeze_then_Fine-tune/1_class_weighting/No_weighting_alpha_0/REPORT.md) |
| Light weighting α=0.5 | 0.9110 ± 0.0127 | -0.0246 | 0.8800 ± 0.0100 | 11.44 | [REPORT](Bilinear/EfficientNet-B0/Freeze_then_Fine-tune/1_class_weighting/Light_weighting_alpha_0.5/REPORT.md) |
| Full weighting α=1 | 0.8694 ± 0.0035 | -0.0662 | 0.8423 ± 0.0211 | 11.59 | [REPORT](Bilinear/EfficientNet-B0/Freeze_then_Fine-tune/1_class_weighting/Current_weighting_alpha_1/REPORT.md) |
| Random oversampling | 0.9039 ± 0.0012 | -0.0317 | 0.8592 ± 0.0054 | 30.95 | [REPORT](Bilinear/EfficientNet-B0/Freeze_then_Fine-tune/2_random_oversampling/Balance_to_majority/REPORT.md) |
| Rotation 90° | 0.9308 ± 0.0102 | -0.0048 | 0.9104 ± 0.0021 | 14.31 | [REPORT](Bilinear/EfficientNet-B0/Freeze_then_Fine-tune/3_data_augmentation/Rotation_90/REPORT.md) |
| Rotation 180° | 0.9279 ± 0.0072 | -0.0078 | 0.9158 ± 0.0121 | 14.31 | [REPORT](Bilinear/EfficientNet-B0/Freeze_then_Fine-tune/3_data_augmentation/Rotation_180/REPORT.md) |
| Rotation 270° | 0.9312 ± 0.0073 | -0.0045 | 0.9132 ± 0.0133 | 14.32 | [REPORT](Bilinear/EfficientNet-B0/Freeze_then_Fine-tune/3_data_augmentation/Rotation_270/REPORT.md) |
| Horizontal flip | 0.9345 ± 0.0068 | -0.0011 | 0.9132 ± 0.0086 | 14.28 | [REPORT](Bilinear/EfficientNet-B0/Freeze_then_Fine-tune/3_data_augmentation/Horizontal_flip/REPORT.md) |
| Vertical flip | 0.9331 ± 0.0066 | -0.0025 | 0.9181 ± 0.0106 | 14.23 | [REPORT](Bilinear/EfficientNet-B0/Freeze_then_Fine-tune/3_data_augmentation/Vertical_flip/REPORT.md) |

### C4: MobileViT-Small / Freeze_then_Fine-tune

| Intervention | Validation macro-F1 | Δ vs no weighting | Test macro-F1 | Minutes (3 seeds) | Evidence |
| --- | --- | --- | --- | --- | --- |
| No weighting | 0.9090 ± 0.0107 | +0.0000 | 0.8671 ± 0.0076 | 15.10 | [REPORT](Bilinear/MobileViT-Small/Freeze_then_Fine-tune/1_class_weighting/No_weighting_alpha_0/REPORT.md) |
| Light weighting α=0.5 | 0.8699 ± 0.0274 | -0.0391 | 0.8223 ± 0.0706 | 15.20 | [REPORT](Bilinear/MobileViT-Small/Freeze_then_Fine-tune/1_class_weighting/Light_weighting_alpha_0.5/REPORT.md) |
| Full weighting α=1 | 0.8740 ± 0.0424 | -0.0350 | 0.8153 ± 0.0118 | 15.72 | [REPORT](Bilinear/MobileViT-Small/Freeze_then_Fine-tune/1_class_weighting/Current_weighting_alpha_1/REPORT.md) |
| Random oversampling | 0.9256 ± 0.0202 | +0.0166 | 0.8583 ± 0.0197 | 40.76 | [REPORT](Bilinear/MobileViT-Small/Freeze_then_Fine-tune/2_random_oversampling/Balance_to_majority/REPORT.md) |
| Rotation 90° | 0.9166 ± 0.0182 | +0.0076 | 0.8434 ± 0.0367 | 18.68 | [REPORT](Bilinear/MobileViT-Small/Freeze_then_Fine-tune/3_data_augmentation/Rotation_90/REPORT.md) |
| Rotation 180° | 0.9016 ± 0.0162 | -0.0074 | 0.8763 ± 0.0109 | 18.59 | [REPORT](Bilinear/MobileViT-Small/Freeze_then_Fine-tune/3_data_augmentation/Rotation_180/REPORT.md) |
| Rotation 270° | 0.9073 ± 0.0061 | -0.0018 | 0.8488 ± 0.0258 | 18.59 | [REPORT](Bilinear/MobileViT-Small/Freeze_then_Fine-tune/3_data_augmentation/Rotation_270/REPORT.md) |
| Horizontal flip | 0.9005 ± 0.0081 | -0.0086 | 0.8543 ± 0.0282 | 18.61 | [REPORT](Bilinear/MobileViT-Small/Freeze_then_Fine-tune/3_data_augmentation/Horizontal_flip/REPORT.md) |
| Vertical flip | 0.9204 ± 0.0058 | +0.0114 | 0.8678 ± 0.0214 | 18.66 | [REPORT](Bilinear/MobileViT-Small/Freeze_then_Fine-tune/3_data_augmentation/Vertical_flip/REPORT.md) |

## 5. Configuration-specific interpretation

- **EfficientNet-B0:** retain Freeze with no weighting. Every augmentation and oversampling validation mean is lower than its control. Vertical flip's slightly higher test mean is not a reason to change the selection. Sequential training does not improve selected epochs or metrics for the unweighted setting and takes longer.
- **ResNet-18:** vertical flip achieves validation macro-F1 0.9117 versus 0.9086 for its control, approximately +0.0031. This is a small candidate improvement, not established superiority. Oversampling reduces the mean to 0.8729.
- **MobileViT-Small:** oversampling achieves validation macro-F1 0.9256 versus 0.9090, approximately +0.0166, but takes 40.76 versus 15.10 minutes and has a lower descriptive test mean. Vertical flip achieves 0.9204 with standard deviation 0.0058 and remains an augmentation candidate for evaluation on independent partitions.

Weighting, oversampling and augmentation should not be universal defaults. The working recommendation is limited to retained experiments and has not been confirmed on independent external data.

## 6. Recommended configuration: class-level test results

EfficientNet-B0 / Freeze / no weighting, across three seeds:

| Class | Precision | Recall | F1 |
| --- | --- | --- | --- |
| hard | 0.9737 ± 0.0017 | 0.9657 ± 0.0050 | 0.9697 ± 0.0027 |
| line | 0.9894 ± 0.0001 | 0.9965 ± 0.0061 | 0.9929 ± 0.0031 |
| pellet | 0.7920 ± 0.0283 | 0.8816 ± 0.0000 | 0.8342 ± 0.0158 |
| foam | 0.9588 ± 0.0401 | 0.7976 ± 0.0206 | 0.8702 ± 0.0089 |

Pellet precision and foam recall remain weaknesses. See [REPORT](Bilinear/EfficientNet-B0/Freeze/1_class_weighting/No_weighting_alpha_0/REPORT.md) for per-seed results and the pooled confusion matrix. These test observations must not be used for further tuning.

## 7. Traceability and limits

All comparisons use one fixed source-group split and three training seeds. Mean ± sample standard deviation measures training variability, not uncertainty across data partitions. Recorded source groups are disjoint; source annotation and fallback grouping accuracy were not re-audited in this revision. Select configurations using validation macro-F1; test scores are descriptive only. Repeated comparisons on this split do not establish statistical superiority or independent generalization.

This revision verified the presence of 36 result sets and 108 checkpoint files, Bilinear configurations and seed lists, CSV/JSON metric agreement, split hashes and recorded group disjointness. It did not retrain models, rerun predictions or inspect weight tensors. Evidence links lead to original per-experiment reports; outputs retains metrics and checkpoints retains saved models.

Elapsed times come from original NVIDIA GeForce RTX 5070 Ti Laptop GPU runs and may be affected by warmup, caches and workload. Test throughput includes loading, transfers and metric calculation. Split-manifest SHA-256: `c70f8c9b1a659c22bf9e636cd079ead99a1bbd37512356f7a3badfd33e1a5d86`. All scope counts, rankings and conclusions above refer to the retained Bilinear experiments; original experimental records and historical screening were preserved.
