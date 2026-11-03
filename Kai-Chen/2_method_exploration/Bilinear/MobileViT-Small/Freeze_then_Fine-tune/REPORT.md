# Bilinear / MobileViT-Small / Freeze_then_Fine-tune

## Configuration

```json

{
  "image_method": "Bilinear",
  "backbone": "MobileViT-Small",
  "strategy": "Freeze_then_Fine-tune",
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
    "head_epochs": 5,
    "finetune_epochs": 10,
    "head_lr": 0.001,
    "finetune_lr": 0.0001
  },
  "loss": "training-class-weighted cross entropy",
  "optimizer": "Adam",
  "checkpoint_selection": "validation macro-F1; earliest epoch breaks ties",
  "frozen_backbone_statistics": "fixed (eval mode)",
  "normalization": "identity",
  "augmentation": [
    "random horizontal flip",
    "random vertical flip"
  ],
  "split": "group-aware approximately 70/15/15; fixed split seeds 42 and 43",
  "python": "3.12.14",
  "torch": "2.14.0+cu130",
  "completed_at": "2026-10-26T23:23:13.334584+00:00",
  "device": "cuda",
  "device_name": "NVIDIA GeForce RTX 5070 Ti Laptop GPU",
  "cuda_version": "13.0",
  "torch_threads": 24,
  "num_workers": 0,
  "all_seeds_seconds": 941.5645920000097,
  "notebook_compute_seconds": 960.36989490001
}

```

## Split counts

| split | hard | line | pellet | foam |
| --- | --- | --- | --- | --- |
| test | 574 | 94 | 76 | 28 |
| train | 2441 | 477 | 317 | 114 |
| validation | 472 | 88 | 76 | 38 |

## Per-seed results

| seed | best_epoch | validation_macro_f1 | test_accuracy | test_balanced_accuracy | test_macro_f1 | setup_seconds | model_setup_seconds | train_seconds | validation_seconds | training_loop_seconds | test_seconds | test_samples | test_samples_per_second | checkpoint_seconds | seed_total_seconds |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 42 | 9 | 0.8740 | 0.8860 | 0.9021 | 0.8335 | 0.2917 | 0.2826 | 272.7317 | 38.4291 | 311.2847 | 3.2770 | 772 | 235.5779 | 0.0592 | 314.9214 |
| 43 | 13 | 0.8824 | 0.9443 | 0.9080 | 0.8776 | 0.2597 | 0.2517 | 277.9808 | 38.6145 | 316.7577 | 3.1151 | 772 | 247.8228 | 0.0445 | 320.1861 |
| 44 | 9 | 0.9018 | 0.9262 | 0.9013 | 0.8580 | 0.2262 | 0.2199 | 265.5975 | 37.5591 | 303.2890 | 2.8777 | 772 | 268.2702 | 0.0435 | 306.4454 |

## Mean and sample standard deviation

| metric | mean | std |
| --- | --- | --- |
| validation_macro_f1 | 0.8860 | 0.0142 |
| test_accuracy | 0.9188 | 0.0298 |
| test_balanced_accuracy | 0.9038 | 0.0037 |
| test_macro_f1 | 0.8564 | 0.0221 |

## Runtime (seconds)

| seed | setup_seconds | model_setup_seconds | train_seconds | validation_seconds | training_loop_seconds | test_seconds | test_samples | test_samples_per_second | checkpoint_seconds | seed_total_seconds |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 42 | 0.2917 | 0.2826 | 272.7317 | 38.4291 | 311.2847 | 3.2770 | 772 | 235.5779 | 0.0592 | 314.9214 |
| 43 | 0.2597 | 0.2517 | 277.9808 | 38.6145 | 316.7577 | 3.1151 | 772 | 247.8228 | 0.0445 | 320.1861 |
| 44 | 0.2262 | 0.2199 | 265.5975 | 37.5591 | 303.2890 | 2.8777 | 772 | 268.2702 | 0.0435 | 306.4454 |

## Runtime mean and sample standard deviation

| measurement | mean | std |
| --- | --- | --- |
| setup_seconds | 0.2592 | 0.0327 |
| model_setup_seconds | 0.2514 | 0.0314 |
| train_seconds | 272.1034 | 6.2155 |
| validation_seconds | 38.2009 | 0.5635 |
| training_loop_seconds | 310.4438 | 6.7736 |
| test_seconds | 3.0900 | 0.2009 |
| test_samples | 772.0000 | 0.0000 |
| test_samples_per_second | 250.5570 | 16.5167 |
| checkpoint_seconds | 0.0491 | 0.0088 |
| seed_total_seconds | 313.8510 | 6.9326 |

## Runtime by training stage

| seed | stage | train_seconds | validation_seconds | epoch_seconds |
| --- | --- | --- | --- | --- |
| 42 | classifier_head | 65.0296 | 12.9045 | 77.9345 |
| 42 | fine_tuning | 207.7021 | 25.5246 | 233.2271 |
| 43 | classifier_head | 65.4989 | 12.9247 | 78.4238 |
| 43 | fine_tuning | 212.4819 | 25.6898 | 238.1721 |
| 44 | classifier_head | 62.3883 | 12.3533 | 74.7418 |
| 44 | fine_tuning | 203.2093 | 25.2058 | 228.4155 |

Three-seed elapsed time: 15.69 min. Notebook elapsed time before artifact export: 16.01 min.

Timing uses a monotonic wall clock and synchronizes CUDA at measurement boundaries. Training and validation include data loading and device transfers. Test time includes loading, transfers, forward passes and metric calculation; samples/second is end-to-end evaluation throughput, not model-only inference throughput. Model setup is part of seed setup and may include a first-run weight download. Training-loop time includes validation and best-state copies. Notebook elapsed time includes imports, splitting, plotting and any manual pauses, but excludes final artifact export and the earlier image preprocessing stage. Compare timings on the same hardware, without concurrent training; first-run warmup/download and caches can affect results.

## Per-class test metrics across seeds

| class | precision_mean | precision_std | recall_mean | recall_std | f1-score_mean | f1-score_std |
| --- | --- | --- | --- | --- | --- | --- |
| foam | 0.7347 | 0.0277 | 0.8214 | 0.0000 | 0.7755 | 0.0153 |
| hard | 0.9881 | 0.0016 | 0.9158 | 0.0449 | 0.9502 | 0.0238 |
| line | 0.9494 | 0.0094 | 0.9965 | 0.0061 | 0.9723 | 0.0028 |
| pellet | 0.6284 | 0.1215 | 0.8816 | 0.0348 | 0.7275 | 0.0762 |

## Pooled test confusion matrix

| true / predicted | hard | line | pellet | foam |
| --- | --- | --- | --- | --- |
| hard | 1577 | 15 | 128 | 2 |
| line | 0 | 281 | 0 | 1 |
| pellet | 5 | 0 | 201 | 22 |
| foam | 14 | 0 | 1 | 69 |

![Pooled test confusion matrix](outputs/confusion_matrix.png)

## Interpretation limits

Use validation macro-F1 to compare experimental combinations. Test metrics are descriptive and must not be used to tune or select combinations. These results cover three seeds on one fixed group-aware split; they do not establish statistical superiority.

The loss uses training-class weights, matching the earlier notebooks. Class-imbalance methods are not varied in this experiment.
