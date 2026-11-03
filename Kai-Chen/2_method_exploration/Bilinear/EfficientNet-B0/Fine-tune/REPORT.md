# Bilinear / EfficientNet-B0 / Fine-tune

## Configuration

```json

{
  "image_method": "Bilinear",
  "backbone": "EfficientNet-B0",
  "strategy": "Fine-tune",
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
    "learning_rate": 0.0001
  },
  "loss": "training-class-weighted cross entropy",
  "optimizer": "Adam",
  "checkpoint_selection": "validation macro-F1; earliest epoch breaks ties",
  "frozen_backbone_statistics": "fixed (eval mode)",
  "normalization": "ImageNet",
  "augmentation": [
    "random horizontal flip",
    "random vertical flip"
  ],
  "split": "group-aware approximately 70/15/15; fixed split seeds 42 and 43",
  "python": "3.12.14",
  "torch": "2.14.0+cu130",
  "completed_at": "2026-10-26T22:27:27.543831+00:00",
  "device": "cuda",
  "device_name": "NVIDIA GeForce RTX 5070 Ti Laptop GPU",
  "cuda_version": "13.0",
  "torch_threads": 24,
  "num_workers": 0,
  "all_seeds_seconds": 753.5003802000138,
  "notebook_compute_seconds": 766.4147921999975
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
| 42 | 12 | 0.8784 | 0.9262 | 0.8905 | 0.8477 | 0.2448 | 0.2366 | 220.1656 | 27.9567 | 248.1860 | 2.3441 | 772 | 329.3379 | 0.0413 | 250.8250 |
| 43 | 3 | 0.8142 | 0.9171 | 0.8795 | 0.8259 | 0.1048 | 0.0971 | 221.4941 | 27.9062 | 249.4533 | 2.1099 | 772 | 365.8877 | 0.0561 | 251.7372 |
| 44 | 8 | 0.8621 | 0.9469 | 0.8883 | 0.8617 | 0.1001 | 0.0930 | 220.6032 | 27.9501 | 248.6312 | 2.1472 | 772 | 359.5373 | 0.0395 | 250.9279 |

## Mean and sample standard deviation

| metric | mean | std |
| --- | --- | --- |
| validation_macro_f1 | 0.8516 | 0.0334 |
| test_accuracy | 0.9301 | 0.0153 |
| test_balanced_accuracy | 0.8861 | 0.0058 |
| test_macro_f1 | 0.8451 | 0.0181 |

## Runtime (seconds)

| seed | setup_seconds | model_setup_seconds | train_seconds | validation_seconds | training_loop_seconds | test_seconds | test_samples | test_samples_per_second | checkpoint_seconds | seed_total_seconds |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 42 | 0.2448 | 0.2366 | 220.1656 | 27.9567 | 248.1860 | 2.3441 | 772 | 329.3379 | 0.0413 | 250.8250 |
| 43 | 0.1048 | 0.0971 | 221.4941 | 27.9062 | 249.4533 | 2.1099 | 772 | 365.8877 | 0.0561 | 251.7372 |
| 44 | 0.1001 | 0.0930 | 220.6032 | 27.9501 | 248.6312 | 2.1472 | 772 | 359.5373 | 0.0395 | 250.9279 |

## Runtime mean and sample standard deviation

| measurement | mean | std |
| --- | --- | --- |
| setup_seconds | 0.1499 | 0.0822 |
| model_setup_seconds | 0.1422 | 0.0817 |
| train_seconds | 220.7543 | 0.6770 |
| validation_seconds | 27.9377 | 0.0274 |
| training_loop_seconds | 248.7568 | 0.6429 |
| test_seconds | 2.2004 | 0.1258 |
| test_samples | 772.0000 | 0.0000 |
| test_samples_per_second | 351.5877 | 19.5287 |
| checkpoint_seconds | 0.0456 | 0.0091 |
| seed_total_seconds | 251.1634 | 0.4996 |

## Runtime by training stage

| seed | stage | train_seconds | validation_seconds | epoch_seconds |
| --- | --- | --- | --- | --- |
| 42 | fine_tune_only | 220.1656 | 27.9567 | 248.1228 |
| 43 | fine_tune_only | 221.4941 | 27.9062 | 249.4008 |
| 44 | fine_tune_only | 220.6032 | 27.9501 | 248.5538 |

Three-seed elapsed time: 12.56 min. Notebook elapsed time before artifact export: 12.77 min.

Timing uses a monotonic wall clock and synchronizes CUDA at measurement boundaries. Training and validation include data loading and device transfers. Test time includes loading, transfers, forward passes and metric calculation; samples/second is end-to-end evaluation throughput, not model-only inference throughput. Model setup is part of seed setup and may include a first-run weight download. Training-loop time includes validation and best-state copies. Notebook elapsed time includes imports, splitting, plotting and any manual pauses, but excludes final artifact export and the earlier image preprocessing stage. Compare timings on the same hardware, without concurrent training; first-run warmup/download and caches can affect results.

## Per-class test metrics across seeds

| class | precision_mean | precision_std | recall_mean | recall_std | f1-score_mean | f1-score_std |
| --- | --- | --- | --- | --- | --- | --- |
| foam | 0.6228 | 0.0337 | 0.8214 | 0.0000 | 0.7081 | 0.0218 |
| hard | 0.9855 | 0.0015 | 0.9443 | 0.0214 | 0.9643 | 0.0105 |
| line | 0.9691 | 0.0268 | 0.9894 | 0.0106 | 0.9791 | 0.0187 |
| pellet | 0.6814 | 0.0797 | 0.7895 | 0.0263 | 0.7289 | 0.0349 |

## Pooled test confusion matrix

| true / predicted | hard | line | pellet | foam |
| --- | --- | --- | --- | --- |
| hard | 1626 | 9 | 87 | 0 |
| line | 1 | 279 | 0 | 2 |
| pellet | 8 | 0 | 180 | 40 |
| foam | 15 | 0 | 0 | 69 |

![Pooled test confusion matrix](outputs/confusion_matrix.png)

## Interpretation limits

Use validation macro-F1 to compare experimental combinations. Test metrics are descriptive and must not be used to tune or select combinations. These results cover three seeds on one fixed group-aware split; they do not establish statistical superiority.

The loss uses training-class weights, matching the earlier notebooks. Class-imbalance methods are not varied in this experiment.
