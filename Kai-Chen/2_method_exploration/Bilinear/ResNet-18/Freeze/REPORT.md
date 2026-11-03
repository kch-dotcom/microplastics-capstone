# Bilinear / ResNet-18 / Freeze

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
  "completed_at": "2026-10-26T21:42:08.771246+00:00",
  "device": "cuda",
  "device_name": "NVIDIA GeForce RTX 5070 Ti Laptop GPU",
  "cuda_version": "13.0",
  "torch_threads": 24,
  "num_workers": 0,
  "all_seeds_seconds": 506.2049509000208,
  "notebook_compute_seconds": 527.9203052000084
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
| 42 | 4 | 0.8815 | 0.9158 | 0.8733 | 0.8441 | 0.1995 | 0.1362 | 152.2094 | 29.9039 | 182.1526 | 6.8009 | 772 | 113.5151 | 0.0479 | 189.2034 |
| 43 | 11 | 0.8868 | 0.9145 | 0.8844 | 0.8386 | 0.1351 | 0.1293 | 131.6331 | 25.5131 | 157.1887 | 1.9411 | 772 | 397.7062 | 0.0499 | 159.3180 |
| 44 | 14 | 0.8736 | 0.9093 | 0.8928 | 0.8368 | 0.1305 | 0.1248 | 130.3107 | 25.2737 | 155.6406 | 1.8603 | 772 | 414.9891 | 0.0459 | 157.6796 |

## Mean and sample standard deviation

| metric | mean | std |
| --- | --- | --- |
| validation_macro_f1 | 0.8806 | 0.0066 |
| test_accuracy | 0.9132 | 0.0034 |
| test_balanced_accuracy | 0.8835 | 0.0098 |
| test_macro_f1 | 0.8398 | 0.0038 |

## Runtime (seconds)

| seed | setup_seconds | model_setup_seconds | train_seconds | validation_seconds | training_loop_seconds | test_seconds | test_samples | test_samples_per_second | checkpoint_seconds | seed_total_seconds |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 42 | 0.1995 | 0.1362 | 152.2094 | 29.9039 | 182.1526 | 6.8009 | 772 | 113.5151 | 0.0479 | 189.2034 |
| 43 | 0.1351 | 0.1293 | 131.6331 | 25.5131 | 157.1887 | 1.9411 | 772 | 397.7062 | 0.0499 | 159.3180 |
| 44 | 0.1305 | 0.1248 | 130.3107 | 25.2737 | 155.6406 | 1.8603 | 772 | 414.9891 | 0.0459 | 157.6796 |

## Runtime mean and sample standard deviation

| measurement | mean | std |
| --- | --- | --- |
| setup_seconds | 0.1551 | 0.0386 |
| model_setup_seconds | 0.1301 | 0.0057 |
| train_seconds | 138.0511 | 12.2793 |
| validation_seconds | 26.8969 | 2.6069 |
| training_loop_seconds | 164.9940 | 14.8799 |
| test_seconds | 3.5341 | 2.8294 |
| test_samples | 772.0000 | 0.0000 |
| test_samples_per_second | 308.7368 | 169.2877 |
| checkpoint_seconds | 0.0479 | 0.0020 |
| seed_total_seconds | 168.7336 | 17.7463 |

## Runtime by training stage

| seed | stage | train_seconds | validation_seconds | epoch_seconds |
| --- | --- | --- | --- | --- |
| 42 | freeze_only | 152.2094 | 29.9039 | 182.1138 |
| 43 | freeze_only | 131.6331 | 25.5131 | 157.1467 |
| 44 | freeze_only | 130.3107 | 25.2737 | 155.5848 |

Three-seed elapsed time: 8.44 min. Notebook elapsed time before artifact export: 8.80 min.

Timing uses a monotonic wall clock and synchronizes CUDA at measurement boundaries. Training and validation include data loading and device transfers. Test time includes loading, transfers, forward passes and metric calculation; samples/second is end-to-end evaluation throughput, not model-only inference throughput. Model setup is part of seed setup and may include a first-run weight download. Training-loop time includes validation and best-state copies. Notebook elapsed time includes imports, splitting, plotting and any manual pauses, but excludes final artifact export and the earlier image preprocessing stage. Compare timings on the same hardware, without concurrent training; first-run warmup/download and caches can affect results.

## Per-class test metrics across seeds

| class | precision_mean | precision_std | recall_mean | recall_std | f1-score_mean | f1-score_std |
| --- | --- | --- | --- | --- | --- | --- |
| foam | 0.6673 | 0.0346 | 0.8333 | 0.0206 | 0.7410 | 0.0293 |
| hard | 0.9702 | 0.0087 | 0.9210 | 0.0131 | 0.9449 | 0.0031 |
| line | 0.9312 | 0.0388 | 0.9858 | 0.0123 | 0.9573 | 0.0152 |
| pellet | 0.6538 | 0.0084 | 0.7939 | 0.0622 | 0.7161 | 0.0223 |

## Pooled test confusion matrix

| true / predicted | hard | line | pellet | foam |
| --- | --- | --- | --- | --- |
| hard | 1586 | 21 | 96 | 19 |
| line | 1 | 278 | 0 | 3 |
| pellet | 34 | 0 | 181 | 13 |
| foam | 14 | 0 | 0 | 70 |

![Pooled test confusion matrix](outputs/confusion_matrix.png)

## Interpretation limits

Use validation macro-F1 to compare experimental combinations. Test metrics are descriptive and must not be used to tune or select combinations. These results cover three seeds on one fixed group-aware split; they do not establish statistical superiority.

The loss uses training-class weights, matching the earlier notebooks. Class-imbalance methods are not varied in this experiment.
