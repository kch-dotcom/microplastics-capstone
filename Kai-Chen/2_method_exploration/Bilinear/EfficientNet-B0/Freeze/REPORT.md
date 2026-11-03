# Bilinear / EfficientNet-B0 / Freeze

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
  "completed_at": "2026-10-26T22:14:37.292132+00:00",
  "device": "cuda",
  "device_name": "NVIDIA GeForce RTX 5070 Ti Laptop GPU",
  "cuda_version": "13.0",
  "torch_threads": 24,
  "num_workers": 0,
  "all_seeds_seconds": 507.9218938999984,
  "notebook_compute_seconds": 521.5463462999905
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
| 42 | 6 | 0.8784 | 0.9171 | 0.8983 | 0.8640 | 0.3065 | 0.2968 | 139.3336 | 27.9621 | 167.3953 | 2.1905 | 772 | 352.4280 | 0.0376 | 169.9375 |
| 43 | 5 | 0.8707 | 0.9093 | 0.8928 | 0.8411 | 0.0824 | 0.0768 | 138.8890 | 27.6851 | 166.6459 | 2.1002 | 772 | 367.5907 | 0.0470 | 168.8831 |
| 44 | 5 | 0.8846 | 0.9210 | 0.9024 | 0.8602 | 0.0933 | 0.0877 | 138.8207 | 27.7211 | 166.6401 | 2.3039 | 772 | 335.0785 | 0.0498 | 169.0954 |

## Mean and sample standard deviation

| metric | mean | std |
| --- | --- | --- |
| validation_macro_f1 | 0.8779 | 0.0069 |
| test_accuracy | 0.9158 | 0.0059 |
| test_balanced_accuracy | 0.8978 | 0.0048 |
| test_macro_f1 | 0.8551 | 0.0123 |

## Runtime (seconds)

| seed | setup_seconds | model_setup_seconds | train_seconds | validation_seconds | training_loop_seconds | test_seconds | test_samples | test_samples_per_second | checkpoint_seconds | seed_total_seconds |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 42 | 0.3065 | 0.2968 | 139.3336 | 27.9621 | 167.3953 | 2.1905 | 772 | 352.4280 | 0.0376 | 169.9375 |
| 43 | 0.0824 | 0.0768 | 138.8890 | 27.6851 | 166.6459 | 2.1002 | 772 | 367.5907 | 0.0470 | 168.8831 |
| 44 | 0.0933 | 0.0877 | 138.8207 | 27.7211 | 166.6401 | 2.3039 | 772 | 335.0785 | 0.0498 | 169.0954 |

## Runtime mean and sample standard deviation

| measurement | mean | std |
| --- | --- | --- |
| setup_seconds | 0.1607 | 0.1264 |
| model_setup_seconds | 0.1538 | 0.1240 |
| train_seconds | 139.0144 | 0.2785 |
| validation_seconds | 27.7894 | 0.1506 |
| training_loop_seconds | 166.8938 | 0.4344 |
| test_seconds | 2.1982 | 0.1021 |
| test_samples | 772.0000 | 0.0000 |
| test_samples_per_second | 351.6991 | 16.2683 |
| checkpoint_seconds | 0.0448 | 0.0064 |
| seed_total_seconds | 169.3053 | 0.5576 |

## Runtime by training stage

| seed | stage | train_seconds | validation_seconds | epoch_seconds |
| --- | --- | --- | --- | --- |
| 42 | freeze_only | 139.3336 | 27.9621 | 167.2962 |
| 43 | freeze_only | 138.8890 | 27.6851 | 166.5745 |
| 44 | freeze_only | 138.8207 | 27.7211 | 166.5422 |

Three-seed elapsed time: 8.47 min. Notebook elapsed time before artifact export: 8.69 min.

Timing uses a monotonic wall clock and synchronizes CUDA at measurement boundaries. Training and validation include data loading and device transfers. Test time includes loading, transfers, forward passes and metric calculation; samples/second is end-to-end evaluation throughput, not model-only inference throughput. Model setup is part of seed setup and may include a first-run weight download. Training-loop time includes validation and best-state copies. Notebook elapsed time includes imports, splitting, plotting and any manual pauses, but excludes final artifact export and the earlier image preprocessing stage. Compare timings on the same hardware, without concurrent training; first-run warmup/download and caches can affect results.

## Per-class test metrics across seeds

| class | precision_mean | precision_std | recall_mean | recall_std | f1-score_mean | f1-score_std |
| --- | --- | --- | --- | --- | --- | --- |
| foam | 0.7534 | 0.0630 | 0.8214 | 0.0000 | 0.7851 | 0.0340 |
| hard | 0.9795 | 0.0017 | 0.9146 | 0.0063 | 0.9459 | 0.0029 |
| line | 0.9658 | 0.0115 | 1.0000 | 0.0000 | 0.9826 | 0.0060 |
| pellet | 0.6024 | 0.0282 | 0.8553 | 0.0132 | 0.7068 | 0.0236 |

## Pooled test confusion matrix

| true / predicted | hard | line | pellet | foam |
| --- | --- | --- | --- | --- |
| hard | 1575 | 10 | 129 | 8 |
| line | 0 | 282 | 0 | 0 |
| pellet | 18 | 0 | 195 | 15 |
| foam | 15 | 0 | 0 | 69 |

![Pooled test confusion matrix](outputs/confusion_matrix.png)

## Interpretation limits

Use validation macro-F1 to compare experimental combinations. Test metrics are descriptive and must not be used to tune or select combinations. These results cover three seeds on one fixed group-aware split; they do not establish statistical superiority.

The loss uses training-class weights, matching the earlier notebooks. Class-imbalance methods are not varied in this experiment.
