# Bilinear / MobileViT-Small / Fine-tune

## Configuration

```json

{
  "image_method": "Bilinear",
  "backbone": "MobileViT-Small",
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
  "normalization": "identity",
  "augmentation": [
    "random horizontal flip",
    "random vertical flip"
  ],
  "split": "group-aware approximately 70/15/15; fixed split seeds 42 and 43",
  "python": "3.12.14",
  "torch": "2.14.0+cu130",
  "completed_at": "2026-10-26T23:07:08.267428+00:00",
  "device": "cuda",
  "device_name": "NVIDIA GeForce RTX 5070 Ti Laptop GPU",
  "cuda_version": "13.0",
  "torch_threads": 24,
  "num_workers": 0,
  "all_seeds_seconds": 1038.5570551000128,
  "notebook_compute_seconds": 1053.0687541999796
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
| 42 | 6 | 0.8418 | 0.9326 | 0.8990 | 0.8611 | 0.3268 | 0.3153 | 299.3620 | 34.7243 | 334.1622 | 2.6198 | 772 | 294.6740 | 0.0480 | 337.1661 |
| 43 | 12 | 0.8431 | 0.9003 | 0.9104 | 0.8573 | 0.2278 | 0.2203 | 309.6296 | 37.5448 | 347.2553 | 2.8429 | 772 | 271.5584 | 0.0550 | 350.3891 |
| 44 | 6 | 0.8751 | 0.9249 | 0.9094 | 0.8699 | 0.2392 | 0.2322 | 309.9545 | 37.8721 | 347.8988 | 2.7977 | 772 | 275.9385 | 0.0455 | 350.9905 |

## Mean and sample standard deviation

| metric | mean | std |
| --- | --- | --- |
| validation_macro_f1 | 0.8533 | 0.0189 |
| test_accuracy | 0.9193 | 0.0169 |
| test_balanced_accuracy | 0.9063 | 0.0063 |
| test_macro_f1 | 0.8628 | 0.0065 |

## Runtime (seconds)

| seed | setup_seconds | model_setup_seconds | train_seconds | validation_seconds | training_loop_seconds | test_seconds | test_samples | test_samples_per_second | checkpoint_seconds | seed_total_seconds |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 42 | 0.3268 | 0.3153 | 299.3620 | 34.7243 | 334.1622 | 2.6198 | 772 | 294.6740 | 0.0480 | 337.1661 |
| 43 | 0.2278 | 0.2203 | 309.6296 | 37.5448 | 347.2553 | 2.8429 | 772 | 271.5584 | 0.0550 | 350.3891 |
| 44 | 0.2392 | 0.2322 | 309.9545 | 37.8721 | 347.8988 | 2.7977 | 772 | 275.9385 | 0.0455 | 350.9905 |

## Runtime mean and sample standard deviation

| measurement | mean | std |
| --- | --- | --- |
| setup_seconds | 0.2646 | 0.0542 |
| model_setup_seconds | 0.2559 | 0.0518 |
| train_seconds | 306.3154 | 6.0240 |
| validation_seconds | 36.7137 | 1.7307 |
| training_loop_seconds | 343.1054 | 7.7517 |
| test_seconds | 2.7535 | 0.1179 |
| test_samples | 772.0000 | 0.0000 |
| test_samples_per_second | 280.7236 | 12.2782 |
| checkpoint_seconds | 0.0495 | 0.0049 |
| seed_total_seconds | 346.1819 | 7.8137 |

## Runtime by training stage

| seed | stage | train_seconds | validation_seconds | epoch_seconds |
| --- | --- | --- | --- | --- |
| 42 | fine_tune_only | 299.3620 | 34.7243 | 334.0867 |
| 43 | fine_tune_only | 309.6296 | 37.5448 | 347.1750 |
| 44 | fine_tune_only | 309.9545 | 37.8721 | 347.8272 |

Three-seed elapsed time: 17.31 min. Notebook elapsed time before artifact export: 17.55 min.

Timing uses a monotonic wall clock and synchronizes CUDA at measurement boundaries. Training and validation include data loading and device transfers. Test time includes loading, transfers, forward passes and metric calculation; samples/second is end-to-end evaluation throughput, not model-only inference throughput. Model setup is part of seed setup and may include a first-run weight download. Training-loop time includes validation and best-state copies. Notebook elapsed time includes imports, splitting, plotting and any manual pauses, but excludes final artifact export and the earlier image preprocessing stage. Compare timings on the same hardware, without concurrent training; first-run warmup/download and caches can affect results.

## Per-class test metrics across seeds

| class | precision_mean | precision_std | recall_mean | recall_std | f1-score_mean | f1-score_std |
| --- | --- | --- | --- | --- | --- | --- |
| foam | 0.7806 | 0.0782 | 0.8214 | 0.0000 | 0.7992 | 0.0417 |
| hard | 0.9882 | 0.0035 | 0.9152 | 0.0293 | 0.9501 | 0.0143 |
| line | 0.9796 | 0.0353 | 0.9894 | 0.0106 | 0.9843 | 0.0227 |
| pellet | 0.6038 | 0.0942 | 0.8991 | 0.0462 | 0.7175 | 0.0528 |

## Pooled test confusion matrix

| true / predicted | hard | line | pellet | foam |
| --- | --- | --- | --- | --- |
| hard | 1576 | 6 | 139 | 1 |
| line | 1 | 279 | 0 | 2 |
| pellet | 6 | 0 | 205 | 17 |
| foam | 12 | 0 | 3 | 69 |

![Pooled test confusion matrix](outputs/confusion_matrix.png)

## Interpretation limits

Use validation macro-F1 to compare experimental combinations. Test metrics are descriptive and must not be used to tune or select combinations. These results cover three seeds on one fixed group-aware split; they do not establish statistical superiority.

The loss uses training-class weights, matching the earlier notebooks. Class-imbalance methods are not varied in this experiment.
