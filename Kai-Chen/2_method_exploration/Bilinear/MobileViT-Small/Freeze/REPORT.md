# Bilinear / MobileViT-Small / Freeze

## Configuration

```json

{
  "image_method": "Bilinear",
  "backbone": "MobileViT-Small",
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
  "normalization": "identity",
  "augmentation": [
    "random horizontal flip",
    "random vertical flip"
  ],
  "split": "group-aware approximately 70/15/15; fixed split seeds 42 and 43",
  "python": "3.12.14",
  "torch": "2.14.0+cu130",
  "completed_at": "2026-10-26T22:49:32.357891+00:00",
  "device": "cuda",
  "device_name": "NVIDIA GeForce RTX 5070 Ti Laptop GPU",
  "cuda_version": "13.0",
  "torch_threads": 24,
  "num_workers": 0,
  "all_seeds_seconds": 620.4610575999832,
  "notebook_compute_seconds": 634.0632674999943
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
| 42 | 15 | 0.8555 | 0.9067 | 0.8919 | 0.8317 | 0.4175 | 0.4095 | 170.0450 | 33.5428 | 203.7070 | 2.6840 | 772 | 287.6253 | 0.0443 | 206.8596 |
| 43 | 9 | 0.8377 | 0.9003 | 0.8989 | 0.8323 | 0.1977 | 0.1917 | 169.7918 | 33.5086 | 203.4273 | 2.5198 | 772 | 306.3732 | 0.0410 | 206.2020 |
| 44 | 8 | 0.8436 | 0.8925 | 0.8900 | 0.8129 | 0.2057 | 0.1998 | 170.7389 | 33.7543 | 204.6109 | 2.5190 | 772 | 306.4672 | 0.0387 | 207.3925 |

## Mean and sample standard deviation

| metric | mean | std |
| --- | --- | --- |
| validation_macro_f1 | 0.8456 | 0.0091 |
| test_accuracy | 0.8998 | 0.0071 |
| test_balanced_accuracy | 0.8936 | 0.0047 |
| test_macro_f1 | 0.8256 | 0.0110 |

## Runtime (seconds)

| seed | setup_seconds | model_setup_seconds | train_seconds | validation_seconds | training_loop_seconds | test_seconds | test_samples | test_samples_per_second | checkpoint_seconds | seed_total_seconds |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 42 | 0.4175 | 0.4095 | 170.0450 | 33.5428 | 203.7070 | 2.6840 | 772 | 287.6253 | 0.0443 | 206.8596 |
| 43 | 0.1977 | 0.1917 | 169.7918 | 33.5086 | 203.4273 | 2.5198 | 772 | 306.3732 | 0.0410 | 206.2020 |
| 44 | 0.2057 | 0.1998 | 170.7389 | 33.7543 | 204.6109 | 2.5190 | 772 | 306.4672 | 0.0387 | 207.3925 |

## Runtime mean and sample standard deviation

| measurement | mean | std |
| --- | --- | --- |
| setup_seconds | 0.2736 | 0.1246 |
| model_setup_seconds | 0.2670 | 0.1235 |
| train_seconds | 170.1919 | 0.4904 |
| validation_seconds | 33.6019 | 0.1331 |
| training_loop_seconds | 203.9151 | 0.6186 |
| test_seconds | 2.5743 | 0.0951 |
| test_samples | 772.0000 | 0.0000 |
| test_samples_per_second | 300.1552 | 10.8513 |
| checkpoint_seconds | 0.0413 | 0.0028 |
| seed_total_seconds | 206.8180 | 0.5963 |

## Runtime by training stage

| seed | stage | train_seconds | validation_seconds | epoch_seconds |
| --- | --- | --- | --- | --- |
| 42 | freeze_only | 170.0450 | 33.5428 | 203.5882 |
| 43 | freeze_only | 169.7918 | 33.5086 | 203.3008 |
| 44 | freeze_only | 170.7389 | 33.7543 | 204.4937 |

Three-seed elapsed time: 10.34 min. Notebook elapsed time before artifact export: 10.57 min.

Timing uses a monotonic wall clock and synchronizes CUDA at measurement boundaries. Training and validation include data loading and device transfers. Test time includes loading, transfers, forward passes and metric calculation; samples/second is end-to-end evaluation throughput, not model-only inference throughput. Model setup is part of seed setup and may include a first-run weight download. Training-loop time includes validation and best-state copies. Notebook elapsed time includes imports, splitting, plotting and any manual pauses, but excludes final artifact export and the earlier image preprocessing stage. Compare timings on the same hardware, without concurrent training; first-run warmup/download and caches can affect results.

## Per-class test metrics across seeds

| class | precision_mean | precision_std | recall_mean | recall_std | f1-score_mean | f1-score_std |
| --- | --- | --- | --- | --- | --- | --- |
| foam | 0.6411 | 0.0455 | 0.8214 | 0.0000 | 0.7196 | 0.0292 |
| hard | 0.9853 | 0.0011 | 0.8926 | 0.0106 | 0.9366 | 0.0059 |
| line | 0.9124 | 0.0085 | 0.9965 | 0.0061 | 0.9526 | 0.0027 |
| pellet | 0.5799 | 0.0158 | 0.8640 | 0.0274 | 0.6937 | 0.0083 |

## Pooled test confusion matrix

| true / predicted | hard | line | pellet | foam |
| --- | --- | --- | --- | --- |
| hard | 1537 | 27 | 140 | 18 |
| line | 1 | 281 | 0 | 0 |
| pellet | 10 | 0 | 197 | 21 |
| foam | 12 | 0 | 3 | 69 |

![Pooled test confusion matrix](outputs/confusion_matrix.png)

## Interpretation limits

Use validation macro-F1 to compare experimental combinations. Test metrics are descriptive and must not be used to tune or select combinations. These results cover three seeds on one fixed group-aware split; they do not establish statistical superiority.

The loss uses training-class weights, matching the earlier notebooks. Class-imbalance methods are not varied in this experiment.
