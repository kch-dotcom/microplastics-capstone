# Bilinear / EfficientNet-B0 / Freeze / 2_random_oversampling / Balance_to_majority

## Configuration

```json

{
  "image_method": "Bilinear",
  "backbone": "EfficientNet-B0",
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
  "method_family": "2_random_oversampling",
  "method_variant": "Balance_to_majority",
  "oversampling": true,
  "augmentation": null,
  "minority_classes": [
    "line",
    "pellet",
    "foam"
  ],
  "sampling": "exact balance to original majority count",
  "expected_training_reads_per_epoch": {
    "hard": 2441,
    "line": 2441,
    "pellet": 2441,
    "foam": 2441
  },
  "fixed_split_reference": "E:\\Microplastics-capstone\\2_method_exploration\\Bilinear\\EfficientNet-B0\\Freeze\\outputs\\split_manifest.csv",
  "fixed_split_sha256": "c70f8c9b1a659c22bf9e636cd079ead99a1bbd37512356f7a3badfd33e1a5d86",
  "optimizer": "Adam",
  "checkpoint_selection": "validation macro-F1; earliest epoch breaks ties",
  "frozen_backbone_statistics": "fixed (eval mode)",
  "normalization": "ImageNet",
  "augmentation_policy": "none",
  "split": "group-aware approximately 70/15/15; fixed split seeds 42 and 43",
  "python": "3.12.14",
  "torch": "2.14.0+cu130",
  "completed_at": "2026-10-27T06:38:04.436988+00:00",
  "device": "cuda",
  "device_name": "NVIDIA GeForce RTX 5070 Ti Laptop GPU",
  "cuda_version": "13.0",
  "torch_threads": 24,
  "num_workers": 0,
  "all_seeds_seconds": 1325.6916664000018,
  "notebook_compute_seconds": 1332.8971603999962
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
| line | 2441 |
| pellet | 2441 |
| foam | 2441 |

## Per-seed results

| seed | best_epoch | validation_macro_f1 | test_accuracy | test_balanced_accuracy | test_macro_f1 | hard_to_pellet_rate | train_reads_per_epoch | train_batches_per_epoch | total_train_reads | setup_seconds | model_setup_seconds | train_seconds | validation_seconds | training_loop_seconds | test_seconds | test_samples | test_samples_per_second | checkpoint_seconds | seed_total_seconds |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 42 | 3 | 0.8797 | 0.9184 | 0.8958 | 0.8515 | 0.0749 | 9764 | 306 | 146460 | 0.1251 | 0.1179 | 414.4622 | 28.0826 | 442.6111 | 2.1650 | 772 | 356.5880 | 0.0400 | 444.9549 |
| 43 | 14 | 0.8694 | 0.9301 | 0.8912 | 0.8543 | 0.0592 | 9764 | 306 | 146460 | 0.0978 | 0.0924 | 410.4623 | 28.2419 | 438.7987 | 2.1360 | 772 | 361.4253 | 0.0369 | 441.0765 |
| 44 | 1 | 0.8740 | 0.9106 | 0.9047 | 0.8487 | 0.0819 | 9764 | 306 | 146460 | 0.0978 | 0.0927 | 409.4636 | 27.9118 | 437.4126 | 2.0949 | 772 | 368.5061 | 0.0396 | 439.6543 |

## Mean and sample standard deviation

| metric | mean | std |
| --- | --- | --- |
| validation_macro_f1 | 0.8744 | 0.0052 |
| test_accuracy | 0.9197 | 0.0098 |
| test_balanced_accuracy | 0.8972 | 0.0068 |
| test_macro_f1 | 0.8515 | 0.0028 |

## Runtime (seconds)

| seed | setup_seconds | model_setup_seconds | train_seconds | validation_seconds | training_loop_seconds | test_seconds | test_samples_per_second | checkpoint_seconds | seed_total_seconds |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 42 | 0.1251 | 0.1179 | 414.4622 | 28.0826 | 442.6111 | 2.1650 | 356.5880 | 0.0400 | 444.9549 |
| 43 | 0.0978 | 0.0924 | 410.4623 | 28.2419 | 438.7987 | 2.1360 | 361.4253 | 0.0369 | 441.0765 |
| 44 | 0.0978 | 0.0927 | 409.4636 | 27.9118 | 437.4126 | 2.0949 | 368.5061 | 0.0396 | 439.6543 |

## Runtime mean and sample standard deviation

| measurement | mean | std |
| --- | --- | --- |
| setup_seconds | 0.1069 | 0.0158 |
| model_setup_seconds | 0.1010 | 0.0146 |
| train_seconds | 411.4627 | 2.6452 |
| validation_seconds | 28.0788 | 0.1651 |
| training_loop_seconds | 439.6075 | 2.6919 |
| test_seconds | 2.1320 | 0.0352 |
| test_samples_per_second | 362.1731 | 5.9942 |
| checkpoint_seconds | 0.0388 | 0.0017 |
| seed_total_seconds | 441.8952 | 2.7435 |

## Runtime by training stage

| seed | stage | train_seconds | validation_seconds | epoch_seconds |
| --- | --- | --- | --- | --- |
| 42 | freeze_only | 414.4622 | 28.0826 | 442.5453 |
| 43 | freeze_only | 410.4623 | 28.2419 | 438.7046 |
| 44 | freeze_only | 409.4636 | 27.9118 | 437.3759 |

Three-seed elapsed time: 22.09 min. Notebook elapsed time before artifact export: 22.21 min.

Timing uses a monotonic wall clock and synchronizes CUDA at measurement boundaries. Training and validation include data loading and device transfers. Test time includes loading, transfers, forward passes and metric calculation; samples/second is end-to-end evaluation throughput, not model-only inference throughput. Model setup is part of seed setup and may include a first-run weight download. Training-loop time includes validation and best-state copies. Notebook elapsed time includes imports, splitting, plotting and any manual pauses, but excludes final artifact export and the earlier image preprocessing stage. Compare timings on the same hardware, without concurrent training; first-run warmup/download and caches can affect results.

## Per-class test metrics across seeds

| class | precision_mean | precision_std | recall_mean | recall_std | f1-score_mean | f1-score_std |
| --- | --- | --- | --- | --- | --- | --- |
| foam | 0.7047 | 0.0244 | 0.8214 | 0.0000 | 0.7584 | 0.0143 |
| hard | 0.9839 | 0.0008 | 0.9210 | 0.0192 | 0.9513 | 0.0100 |
| line | 0.9762 | 0.0254 | 1.0000 | 0.0000 | 0.9879 | 0.0130 |
| pellet | 0.6105 | 0.0276 | 0.8465 | 0.0462 | 0.7083 | 0.0077 |

## Pooled test confusion matrix

| true / predicted | hard | line | pellet | foam |
| --- | --- | --- | --- | --- |
| hard | 1586 | 7 | 124 | 5 |
| line | 0 | 282 | 0 | 0 |
| pellet | 11 | 0 | 193 | 24 |
| foam | 15 | 0 | 0 | 69 |

![Pooled test confusion matrix](outputs/confusion_matrix.png)

## Interpretation limits

Use validation macro-F1 to compare experimental combinations. Test metrics are descriptive and must not be used to tune or select combinations. These results cover three seeds on one fixed group-aware split; they do not establish statistical superiority.

Each run activates only its classified imbalance intervention. The no-weighting run is the shared control: unweighted loss, ordinary sampling, no augmentation. All weights are calculated from original training counts; validation/test images are neither duplicated nor transformed.

Sampling balances each class exactly to the original majority count by keeping originals and sampling additional minority instances with replacement, without creating image files. Augmentation retains originals and adds one specified deterministic view for each minority training image. These methods increase reads/optimizer steps per epoch; fixed-epoch results must be interpreted together with exposure and runtime.

Phase-2 results used weighted loss AND random flips and are not the clean control for these isolated experiments. Use the matching phase-3 No_weighting_alpha_0 notebook as the comparison baseline.
