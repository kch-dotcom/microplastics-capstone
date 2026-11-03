# Bilinear / ResNet-18 / Fine-tune

## Configuration

```json

{
  "image_method": "Bilinear",
  "backbone": "ResNet-18",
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
  "completed_at": "2026-10-26T21:56:20.177473+00:00",
  "device": "cuda",
  "device_name": "NVIDIA GeForce RTX 5070 Ti Laptop GPU",
  "cuda_version": "13.0",
  "torch_threads": 24,
  "num_workers": 0,
  "all_seeds_seconds": 594.8060369000013,
  "notebook_compute_seconds": 607.0361562999897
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
| 42 | 7 | 0.8896 | 0.9197 | 0.9077 | 0.8620 | 0.1331 | 0.1264 | 170.5908 | 25.9369 | 196.5811 | 1.9219 | 772 | 401.6877 | 0.0600 | 198.6984 |
| 43 | 6 | 0.8401 | 0.9339 | 0.8782 | 0.8360 | 0.1451 | 0.1394 | 168.6564 | 26.4957 | 195.1873 | 1.9453 | 772 | 396.8592 | 0.0508 | 197.3344 |
| 44 | 4 | 0.8893 | 0.9288 | 0.9022 | 0.8619 | 0.1538 | 0.1472 | 170.5387 | 26.0418 | 196.6180 | 1.9387 | 772 | 398.1980 | 0.0514 | 198.7676 |

## Mean and sample standard deviation

| metric | mean | std |
| --- | --- | --- |
| validation_macro_f1 | 0.8730 | 0.0285 |
| test_accuracy | 0.9275 | 0.0072 |
| test_balanced_accuracy | 0.8960 | 0.0157 |
| test_macro_f1 | 0.8533 | 0.0150 |

## Runtime (seconds)

| seed | setup_seconds | model_setup_seconds | train_seconds | validation_seconds | training_loop_seconds | test_seconds | test_samples | test_samples_per_second | checkpoint_seconds | seed_total_seconds |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 42 | 0.1331 | 0.1264 | 170.5908 | 25.9369 | 196.5811 | 1.9219 | 772 | 401.6877 | 0.0600 | 198.6984 |
| 43 | 0.1451 | 0.1394 | 168.6564 | 26.4957 | 195.1873 | 1.9453 | 772 | 396.8592 | 0.0508 | 197.3344 |
| 44 | 0.1538 | 0.1472 | 170.5387 | 26.0418 | 196.6180 | 1.9387 | 772 | 398.1980 | 0.0514 | 198.7676 |

## Runtime mean and sample standard deviation

| measurement | mean | std |
| --- | --- | --- |
| setup_seconds | 0.1440 | 0.0104 |
| model_setup_seconds | 0.1376 | 0.0105 |
| train_seconds | 169.9286 | 1.1021 |
| validation_seconds | 26.1581 | 0.2970 |
| training_loop_seconds | 196.1288 | 0.8156 |
| test_seconds | 1.9353 | 0.0121 |
| test_samples | 772.0000 | 0.0000 |
| test_samples_per_second | 398.9149 | 2.4928 |
| checkpoint_seconds | 0.0541 | 0.0051 |
| seed_total_seconds | 198.2668 | 0.8082 |

## Runtime by training stage

| seed | stage | train_seconds | validation_seconds | epoch_seconds |
| --- | --- | --- | --- | --- |
| 42 | fine_tune_only | 170.5908 | 25.9369 | 196.5281 |
| 43 | fine_tune_only | 168.6564 | 26.4957 | 195.1525 |
| 44 | fine_tune_only | 170.5387 | 26.0418 | 196.5810 |

Three-seed elapsed time: 9.91 min. Notebook elapsed time before artifact export: 10.12 min.

Timing uses a monotonic wall clock and synchronizes CUDA at measurement boundaries. Training and validation include data loading and device transfers. Test time includes loading, transfers, forward passes and metric calculation; samples/second is end-to-end evaluation throughput, not model-only inference throughput. Model setup is part of seed setup and may include a first-run weight download. Training-loop time includes validation and best-state copies. Notebook elapsed time includes imports, splitting, plotting and any manual pauses, but excludes final artifact export and the earlier image preprocessing stage. Compare timings on the same hardware, without concurrent training; first-run warmup/download and caches can affect results.

## Per-class test metrics across seeds

| class | precision_mean | precision_std | recall_mean | recall_std | f1-score_mean | f1-score_std |
| --- | --- | --- | --- | --- | --- | --- |
| foam | 0.6777 | 0.1152 | 0.8214 | 0.0000 | 0.7390 | 0.0721 |
| hard | 0.9871 | 0.0015 | 0.9338 | 0.0201 | 0.9596 | 0.0099 |
| line | 0.9931 | 0.0120 | 1.0000 | 0.0000 | 0.9965 | 0.0061 |
| pellet | 0.6414 | 0.0698 | 0.8289 | 0.0822 | 0.7181 | 0.0119 |

## Pooled test confusion matrix

| true / predicted | hard | line | pellet | foam |
| --- | --- | --- | --- | --- |
| hard | 1608 | 2 | 110 | 2 |
| line | 0 | 282 | 0 | 0 |
| pellet | 6 | 0 | 189 | 33 |
| foam | 15 | 0 | 0 | 69 |

![Pooled test confusion matrix](outputs/confusion_matrix.png)

## Interpretation limits

Use validation macro-F1 to compare experimental combinations. Test metrics are descriptive and must not be used to tune or select combinations. These results cover three seeds on one fixed group-aware split; they do not establish statistical superiority.

The loss uses training-class weights, matching the earlier notebooks. Class-imbalance methods are not varied in this experiment.
