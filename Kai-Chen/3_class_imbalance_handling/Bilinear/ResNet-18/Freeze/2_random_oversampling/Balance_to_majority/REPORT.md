# Bilinear / ResNet-18 / Freeze / 2_random_oversampling / Balance_to_majority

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
  "completed_at": "2026-10-27T05:01:36.816406+00:00",
  "device": "cuda",
  "device_name": "NVIDIA GeForce RTX 5070 Ti Laptop GPU",
  "cuda_version": "13.0",
  "torch_threads": 24,
  "num_workers": 0,
  "all_seeds_seconds": 1204.4557222000149,
  "notebook_compute_seconds": 1212.6274366000143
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
| 42 | 3 | 0.8779 | 0.8886 | 0.8944 | 0.8357 | 0.1063 | 9764 | 306 | 146460 | 0.1315 | 0.1246 | 375.0375 | 25.2713 | 400.3379 | 1.8925 | 772 | 407.9310 | 0.0535 | 402.4219 |
| 43 | 11 | 0.8739 | 0.9003 | 0.8840 | 0.8350 | 0.0871 | 9764 | 306 | 146460 | 0.1270 | 0.1216 | 373.1746 | 25.5169 | 398.7260 | 1.8982 | 772 | 406.6932 | 0.0678 | 400.8251 |
| 44 | 10 | 0.8668 | 0.8886 | 0.8830 | 0.8254 | 0.1063 | 9764 | 306 | 146460 | 0.1343 | 0.1288 | 373.7644 | 25.3116 | 399.1003 | 1.9032 | 772 | 405.6384 | 0.0603 | 401.2042 |

## Mean and sample standard deviation

| metric | mean | std |
| --- | --- | --- |
| validation_macro_f1 | 0.8729 | 0.0056 |
| test_accuracy | 0.8925 | 0.0067 |
| test_balanced_accuracy | 0.8871 | 0.0063 |
| test_macro_f1 | 0.8320 | 0.0057 |

## Runtime (seconds)

| seed | setup_seconds | model_setup_seconds | train_seconds | validation_seconds | training_loop_seconds | test_seconds | test_samples_per_second | checkpoint_seconds | seed_total_seconds |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 42 | 0.1315 | 0.1246 | 375.0375 | 25.2713 | 400.3379 | 1.8925 | 407.9310 | 0.0535 | 402.4219 |
| 43 | 0.1270 | 0.1216 | 373.1746 | 25.5169 | 398.7260 | 1.8982 | 406.6932 | 0.0678 | 400.8251 |
| 44 | 0.1343 | 0.1288 | 373.7644 | 25.3116 | 399.1003 | 1.9032 | 405.6384 | 0.0603 | 401.2042 |

## Runtime mean and sample standard deviation

| measurement | mean | std |
| --- | --- | --- |
| setup_seconds | 0.1310 | 0.0037 |
| model_setup_seconds | 0.1250 | 0.0036 |
| train_seconds | 373.9922 | 0.9521 |
| validation_seconds | 25.3666 | 0.1317 |
| training_loop_seconds | 399.3881 | 0.8436 |
| test_seconds | 1.8980 | 0.0054 |
| test_samples_per_second | 406.7542 | 1.1475 |
| checkpoint_seconds | 0.0605 | 0.0072 |
| seed_total_seconds | 401.4837 | 0.8343 |

## Runtime by training stage

| seed | stage | train_seconds | validation_seconds | epoch_seconds |
| --- | --- | --- | --- | --- |
| 42 | freeze_only | 375.0375 | 25.2713 | 400.3092 |
| 43 | freeze_only | 373.1746 | 25.5169 | 398.6922 |
| 44 | freeze_only | 373.7644 | 25.3116 | 399.0765 |

Three-seed elapsed time: 20.07 min. Notebook elapsed time before artifact export: 20.21 min.

Timing uses a monotonic wall clock and synchronizes CUDA at measurement boundaries. Training and validation include data loading and device transfers. Test time includes loading, transfers, forward passes and metric calculation; samples/second is end-to-end evaluation throughput, not model-only inference throughput. Model setup is part of seed setup and may include a first-run weight download. Training-loop time includes validation and best-state copies. Notebook elapsed time includes imports, splitting, plotting and any manual pauses, but excludes final artifact export and the earlier image preprocessing stage. Compare timings on the same hardware, without concurrent training; first-run warmup/download and caches can affect results.

## Per-class test metrics across seeds

| class | precision_mean | precision_std | recall_mean | recall_std | f1-score_mean | f1-score_std |
| --- | --- | --- | --- | --- | --- | --- |
| foam | 0.7590 | 0.0295 | 0.8214 | 0.0000 | 0.7888 | 0.0158 |
| hard | 0.9801 | 0.0026 | 0.8850 | 0.0126 | 0.9301 | 0.0060 |
| line | 0.9278 | 0.0139 | 1.0000 | 0.0000 | 0.9625 | 0.0075 |
| pellet | 0.5257 | 0.0269 | 0.8421 | 0.0348 | 0.6467 | 0.0199 |

## Pooled test confusion matrix

| true / predicted | hard | line | pellet | foam |
| --- | --- | --- | --- | --- |
| hard | 1524 | 22 | 172 | 4 |
| line | 0 | 282 | 0 | 0 |
| pellet | 18 | 0 | 192 | 18 |
| foam | 13 | 0 | 2 | 69 |

![Pooled test confusion matrix](outputs/confusion_matrix.png)

## Interpretation limits

Use validation macro-F1 to compare experimental combinations. Test metrics are descriptive and must not be used to tune or select combinations. These results cover three seeds on one fixed group-aware split; they do not establish statistical superiority.

Each run activates only its classified imbalance intervention. The no-weighting run is the shared control: unweighted loss, ordinary sampling, no augmentation. All weights are calculated from original training counts; validation/test images are neither duplicated nor transformed.

Sampling balances each class exactly to the original majority count by keeping originals and sampling additional minority instances with replacement, without creating image files. Augmentation retains originals and adds one specified deterministic view for each minority training image. These methods increase reads/optimizer steps per epoch; fixed-epoch results must be interpreted together with exposure and runtime.

Phase-2 results used weighted loss AND random flips and are not the clean control for these isolated experiments. Use the matching phase-3 No_weighting_alpha_0 notebook as the comparison baseline.
