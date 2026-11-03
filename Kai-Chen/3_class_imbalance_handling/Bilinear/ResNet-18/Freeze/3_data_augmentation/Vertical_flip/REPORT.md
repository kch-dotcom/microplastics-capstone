# Bilinear / ResNet-18 / Freeze / 3_data_augmentation / Vertical_flip

## Configuration

```json

{
  "image_method": "Bilinear",
  "backbone": "ResNet-18",
  "strategy": "Freeze",
  "data_dir": "E:\\Microplastics-capstone\\1_image_preprocessing\\1.3_image_dataset\\Bilinear",
  "classes": [
    "hard",
    "line",
    "pellet",
    "foam"
  ],
  "seeds": [
    42,
    43,
    44
  ],
  "batch_size": 32,
  "epochs": 15,
  "schedule": {
    "learning_rate": 0.001
  },
  "loss": "unweighted cross entropy",
  "weight_alpha": 0.0,
  "class_weights": {
    "hard": 1.0,
    "line": 1.0,
    "pellet": 1.0,
    "foam": 1.0
  },
  "method_family": "3_data_augmentation",
  "method_variant": "Vertical_flip",
  "oversampling": false,
  "augmentation": "Vertical_flip",
  "minority_classes": [
    "line",
    "pellet",
    "foam"
  ],
  "sampling": "ordinary shuffled sampling",
  "expected_training_reads_per_epoch": {
    "hard": 2441,
    "line": 954,
    "pellet": 634,
    "foam": 228
  },
  "fixed_split_reference": "E:\\Microplastics-capstone\\2_method_exploration\\Bilinear\\ResNet-18\\Freeze\\outputs\\split_manifest.csv",
  "fixed_split_sha256": "c70f8c9b1a659c22bf9e636cd079ead99a1bbd37512356f7a3badfd33e1a5d86",
  "optimizer": "Adam",
  "checkpoint_selection": "validation macro-F1; earliest epoch breaks ties",
  "frozen_backbone_statistics": "fixed (eval mode)",
  "normalization": "ImageNet",
  "augmentation_policy": "originals plus one specified view per minority training image",
  "split": "group-aware approximately 70/15/15; fixed split seeds 42 and 43",
  "python": "3.12.14",
  "torch": "2.14.0+cu130",
  "completed_at": "2026-10-27T05:49:45.989258+00:00",
  "device": "cuda",
  "device_name": "NVIDIA GeForce RTX 5070 Ti Laptop GPU",
  "cuda_version": "13.0",
  "torch_threads": 24,
  "num_workers": 0,
  "all_seeds_seconds": 565.9052946000011,
  "notebook_compute_seconds": 574.205669899995
}

```

## Split counts

| split | hard | line | pellet | foam |
| --- | --- | --- | --- | --- |
| test | 574 | 94 | 76 | 28 |
| train | 2441 | 477 | 317 | 114 |
| validation | 472 | 88 | 76 | 38 |

## Original training counts and class weights

| class | original_count | weight |
| --- | --- | --- |
| hard | 2441 | 1.0000 |
| line | 477 | 1.0000 |
| pellet | 317 | 1.0000 |
| foam | 114 | 1.0000 |

## Training exposure per epoch

| class | reads |
| --- | --- |
| hard | 2441 |
| line | 954 |
| pellet | 634 |
| foam | 228 |

## Per-seed results

| seed | best_epoch | validation_macro_f1 | test_accuracy | test_balanced_accuracy | test_macro_f1 | hard_to_pellet_rate | train_reads_per_epoch | train_batches_per_epoch | total_train_reads | setup_seconds | model_setup_seconds | train_seconds | validation_seconds | training_loop_seconds | test_seconds | test_samples | test_samples_per_second | checkpoint_seconds | seed_total_seconds |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 42 | 13 | 0.9089 | 0.9313 | 0.8923 | 0.8819 | 0.0488 | 4257 | 134 | 63855 | 0.1651 | 0.1575 | 162.5350 | 25.7525 | 188.3283 | 1.9042 | 772 | 405.4171 | 0.0623 | 190.4659 |
| 43 | 7 | 0.9101 | 0.9262 | 0.8899 | 0.8766 | 0.0505 | 4257 | 134 | 63855 | 0.1331 | 0.1294 | 160.1227 | 25.3467 | 185.4929 | 1.9195 | 772 | 402.1787 | 0.0758 | 187.6254 |
| 44 | 11 | 0.9162 | 0.9313 | 0.9031 | 0.8811 | 0.0488 | 4257 | 134 | 63855 | 0.1425 | 0.1389 | 160.3706 | 25.2676 | 185.6890 | 1.9226 | 772 | 401.5419 | 0.0508 | 187.8093 |

## Mean and sample standard deviation

| metric | mean | std |
| --- | --- | --- |
| validation_macro_f1 | 0.9117 | 0.0039 |
| test_accuracy | 0.9296 | 0.0030 |
| test_balanced_accuracy | 0.8951 | 0.0070 |
| test_macro_f1 | 0.8799 | 0.0029 |

## Runtime (seconds)

| seed | setup_seconds | model_setup_seconds | train_seconds | validation_seconds | training_loop_seconds | test_seconds | test_samples_per_second | checkpoint_seconds | seed_total_seconds |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 42 | 0.1651 | 0.1575 | 162.5350 | 25.7525 | 188.3283 | 1.9042 | 405.4171 | 0.0623 | 190.4659 |
| 43 | 0.1331 | 0.1294 | 160.1227 | 25.3467 | 185.4929 | 1.9195 | 402.1787 | 0.0758 | 187.6254 |
| 44 | 0.1425 | 0.1389 | 160.3706 | 25.2676 | 185.6890 | 1.9226 | 401.5419 | 0.0508 | 187.8093 |

## Runtime mean and sample standard deviation

| measurement | mean | std |
| --- | --- | --- |
| setup_seconds | 0.1469 | 0.0164 |
| model_setup_seconds | 0.1419 | 0.0143 |
| train_seconds | 161.0094 | 1.3270 |
| validation_seconds | 25.4556 | 0.2602 |
| training_loop_seconds | 186.5034 | 1.5834 |
| test_seconds | 1.9154 | 0.0098 |
| test_samples_per_second | 403.0459 | 2.0780 |
| checkpoint_seconds | 0.0630 | 0.0125 |
| seed_total_seconds | 188.6335 | 1.5896 |

## Runtime by training stage

| seed | stage | train_seconds | validation_seconds | epoch_seconds |
| --- | --- | --- | --- | --- |
| 42 | freeze_only | 162.5350 | 25.7525 | 188.2881 |
| 43 | freeze_only | 160.1227 | 25.3467 | 185.4700 |
| 44 | freeze_only | 160.3706 | 25.2676 | 185.6387 |

Three-seed elapsed time: 9.43 min. Notebook elapsed time before artifact export: 9.57 min.

Timing uses a monotonic wall clock and synchronizes CUDA at measurement boundaries. Training and validation include data loading and device transfers. Test time includes loading, transfers, forward passes and metric calculation; samples/second is end-to-end evaluation throughput, not model-only inference throughput. Model setup is part of seed setup and may include a first-run weight download. Training-loop time includes validation and best-state copies. Notebook elapsed time includes imports, splitting, plotting and any manual pauses, but excludes final artifact export and the earlier image preprocessing stage. Compare timings on the same hardware, without concurrent training; first-run warmup/download and caches can affect results.

## Per-class test metrics across seeds

| class | precision_mean | precision_std | recall_mean | recall_std | f1-score_mean | f1-score_std |
| --- | --- | --- | --- | --- | --- | --- |
| foam | 0.8737 | 0.0189 | 0.8214 | 0.0000 | 0.8467 | 0.0089 |
| hard | 0.9694 | 0.0046 | 0.9379 | 0.0040 | 0.9534 | 0.0025 |
| line | 0.9432 | 0.0143 | 0.9965 | 0.0061 | 0.9690 | 0.0049 |
| pellet | 0.6885 | 0.0106 | 0.8246 | 0.0274 | 0.7504 | 0.0174 |

## Pooled test confusion matrix

| true / predicted | hard | line | pellet | foam |
| --- | --- | --- | --- | --- |
| hard | 1615 | 17 | 85 | 5 |
| line | 1 | 281 | 0 | 0 |
| pellet | 35 | 0 | 188 | 5 |
| foam | 15 | 0 | 0 | 69 |

![Pooled test confusion matrix](outputs/confusion_matrix.png)

## Interpretation limits

Use validation macro-F1 to compare experimental combinations. Test metrics are descriptive and must not be used to tune or select combinations. These results cover three seeds on one fixed group-aware split; they do not establish statistical superiority.

Each run activates only its classified imbalance intervention. The no-weighting run is the shared control: unweighted loss, ordinary sampling, no augmentation. All weights are calculated from original training counts; validation/test images are neither duplicated nor transformed.

Sampling balances each class exactly to the original majority count by keeping originals and sampling additional minority instances with replacement, without creating image files. Augmentation retains originals and adds one specified deterministic view for each minority training image. These methods increase reads/optimizer steps per epoch; fixed-epoch results must be interpreted together with exposure and runtime.

Phase-2 results used weighted loss AND random flips and are not the clean control for these isolated experiments. Use the matching phase-3 No_weighting_alpha_0 notebook as the comparison baseline.
