# Bilinear / ResNet-18 / Freeze / 1_class_weighting / No_weighting_alpha_0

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
  "method_family": "1_class_weighting",
  "method_variant": "No_weighting_alpha_0",
  "oversampling": false,
  "augmentation": null,
  "minority_classes": [
    "line",
    "pellet",
    "foam"
  ],
  "sampling": "ordinary shuffled sampling",
  "expected_training_reads_per_epoch": {
    "hard": 2441,
    "line": 477,
    "pellet": 317,
    "foam": 114
  },
  "fixed_split_reference": "E:\\Microplastics-capstone\\2_method_exploration\\Bilinear\\ResNet-18\\Freeze\\outputs\\split_manifest.csv",
  "fixed_split_sha256": "c70f8c9b1a659c22bf9e636cd079ead99a1bbd37512356f7a3badfd33e1a5d86",
  "optimizer": "Adam",
  "checkpoint_selection": "validation macro-F1; earliest epoch breaks ties",
  "frozen_backbone_statistics": "fixed (eval mode)",
  "normalization": "ImageNet",
  "augmentation_policy": "none",
  "split": "group-aware approximately 70/15/15; fixed split seeds 42 and 43",
  "python": "3.12.14",
  "torch": "2.14.0+cu130",
  "completed_at": "2026-10-27T04:25:34.127910+00:00",
  "device": "cuda",
  "device_name": "NVIDIA GeForce RTX 5070 Ti Laptop GPU",
  "cuda_version": "13.0",
  "torch_threads": 24,
  "num_workers": 0,
  "all_seeds_seconds": 466.25914660000126,
  "notebook_compute_seconds": 473.7692668999953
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
| line | 477 |
| pellet | 317 |
| foam | 114 |

## Per-seed results

| seed | best_epoch | validation_macro_f1 | test_accuracy | test_balanced_accuracy | test_macro_f1 | hard_to_pellet_rate | train_reads_per_epoch | train_batches_per_epoch | total_train_reads | setup_seconds | model_setup_seconds | train_seconds | validation_seconds | training_loop_seconds | test_seconds | test_samples | test_samples_per_second | checkpoint_seconds | seed_total_seconds |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 42 | 15 | 0.9116 | 0.9339 | 0.8754 | 0.8820 | 0.0366 | 3349 | 105 | 50235 | 0.1400 | 0.1344 | 131.2640 | 26.1769 | 157.4948 | 1.9226 | 772 | 401.5311 | 0.0515 | 159.6110 |
| 43 | 8 | 0.9062 | 0.9275 | 0.8767 | 0.8738 | 0.0453 | 3349 | 105 | 50235 | 0.1317 | 0.1275 | 125.9457 | 25.3725 | 151.3747 | 1.9284 | 772 | 400.3395 | 0.0619 | 153.4992 |
| 44 | 6 | 0.9080 | 0.9236 | 0.8640 | 0.8632 | 0.0418 | 3349 | 105 | 50235 | 0.1344 | 0.1306 | 125.4370 | 25.5572 | 151.0252 | 1.9171 | 772 | 402.6987 | 0.0626 | 153.1446 |

## Mean and sample standard deviation

| metric | mean | std |
| --- | --- | --- |
| validation_macro_f1 | 0.9086 | 0.0028 |
| test_accuracy | 0.9283 | 0.0052 |
| test_balanced_accuracy | 0.8720 | 0.0070 |
| test_macro_f1 | 0.8730 | 0.0094 |

## Runtime (seconds)

| seed | setup_seconds | model_setup_seconds | train_seconds | validation_seconds | training_loop_seconds | test_seconds | test_samples_per_second | checkpoint_seconds | seed_total_seconds |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 42 | 0.1400 | 0.1344 | 131.2640 | 26.1769 | 157.4948 | 1.9226 | 401.5311 | 0.0515 | 159.6110 |
| 43 | 0.1317 | 0.1275 | 125.9457 | 25.3725 | 151.3747 | 1.9284 | 400.3395 | 0.0619 | 153.4992 |
| 44 | 0.1344 | 0.1306 | 125.4370 | 25.5572 | 151.0252 | 1.9171 | 402.6987 | 0.0626 | 153.1446 |

## Runtime mean and sample standard deviation

| measurement | mean | std |
| --- | --- | --- |
| setup_seconds | 0.1354 | 0.0042 |
| model_setup_seconds | 0.1309 | 0.0035 |
| train_seconds | 127.5489 | 3.2274 |
| validation_seconds | 25.7022 | 0.4214 |
| training_loop_seconds | 153.2982 | 3.6385 |
| test_seconds | 1.9227 | 0.0056 |
| test_samples_per_second | 401.5231 | 1.1796 |
| checkpoint_seconds | 0.0587 | 0.0062 |
| seed_total_seconds | 155.4183 | 3.6353 |

## Runtime by training stage

| seed | stage | train_seconds | validation_seconds | epoch_seconds |
| --- | --- | --- | --- | --- |
| 42 | freeze_only | 131.2640 | 26.1769 | 157.4415 |
| 43 | freeze_only | 125.9457 | 25.3725 | 151.3188 |
| 44 | freeze_only | 125.4370 | 25.5572 | 150.9948 |

Three-seed elapsed time: 7.77 min. Notebook elapsed time before artifact export: 7.90 min.

Timing uses a monotonic wall clock and synchronizes CUDA at measurement boundaries. Training and validation include data loading and device transfers. Test time includes loading, transfers, forward passes and metric calculation; samples/second is end-to-end evaluation throughput, not model-only inference throughput. Model setup is part of seed setup and may include a first-run weight download. Training-loop time includes validation and best-state copies. Notebook elapsed time includes imports, splitting, plotting and any manual pauses, but excludes final artifact export and the earlier image preprocessing stage. Compare timings on the same hardware, without concurrent training; first-run warmup/download and caches can affect results.

## Per-class test metrics across seeds

| class | precision_mean | precision_std | recall_mean | recall_std | f1-score_mean | f1-score_std |
| --- | --- | --- | --- | --- | --- | --- |
| foam | 0.8949 | 0.0219 | 0.8095 | 0.0206 | 0.8500 | 0.0189 |
| hard | 0.9584 | 0.0009 | 0.9489 | 0.0066 | 0.9536 | 0.0033 |
| line | 0.9462 | 0.0220 | 0.9929 | 0.0061 | 0.9689 | 0.0133 |
| pellet | 0.7035 | 0.0187 | 0.7368 | 0.0132 | 0.7195 | 0.0036 |

## Pooled test confusion matrix

| true / predicted | hard | line | pellet | foam |
| --- | --- | --- | --- | --- |
| hard | 1634 | 15 | 71 | 2 |
| line | 2 | 280 | 0 | 0 |
| pellet | 54 | 0 | 168 | 6 |
| foam | 15 | 1 | 0 | 68 |

![Pooled test confusion matrix](outputs/confusion_matrix.png)

## Interpretation limits

Use validation macro-F1 to compare experimental combinations. Test metrics are descriptive and must not be used to tune or select combinations. These results cover three seeds on one fixed group-aware split; they do not establish statistical superiority.

Each run activates only its classified imbalance intervention. The no-weighting run is the shared control: unweighted loss, ordinary sampling, no augmentation. All weights are calculated from original training counts; validation/test images are neither duplicated nor transformed.

Sampling balances each class exactly to the original majority count by keeping originals and sampling additional minority instances with replacement, without creating image files. Augmentation retains originals and adds one specified deterministic view for each minority training image. These methods increase reads/optimizer steps per epoch; fixed-epoch results must be interpreted together with exposure and runtime.

Phase-2 results used weighted loss AND random flips and are not the clean control for these isolated experiments. Use the matching phase-3 No_weighting_alpha_0 notebook as the comparison baseline.
