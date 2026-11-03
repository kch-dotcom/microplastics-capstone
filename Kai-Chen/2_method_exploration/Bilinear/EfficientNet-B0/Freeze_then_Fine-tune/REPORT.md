# Bilinear / EfficientNet-B0 / Freeze_then_Fine-tune

## Configuration

```json

{
  "image_method": "Bilinear",
  "backbone": "EfficientNet-B0",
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
  "normalization": "ImageNet",
  "augmentation": [
    "random horizontal flip",
    "random vertical flip"
  ],
  "split": "group-aware approximately 70/15/15; fixed split seeds 42 and 43",
  "python": "3.12.14",
  "torch": "2.14.0+cu130",
  "completed_at": "2026-10-26T22:38:55.212417+00:00",
  "device": "cuda",
  "device_name": "NVIDIA GeForce RTX 5070 Ti Laptop GPU",
  "cuda_version": "13.0",
  "torch_threads": 24,
  "num_workers": 0,
  "all_seeds_seconds": 670.7681248000008,
  "notebook_compute_seconds": 684.4926917999983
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
| 42 | 11 | 0.8837 | 0.9443 | 0.8938 | 0.8746 | 0.2445 | 0.2379 | 193.5455 | 27.6628 | 221.3105 | 2.1458 | 772 | 359.7706 | 0.0405 | 223.7499 |
| 43 | 5 | 0.8707 | 0.9093 | 0.8928 | 0.8411 | 0.0883 | 0.0820 | 193.6682 | 27.6210 | 221.3801 | 2.1075 | 772 | 366.3172 | 0.0394 | 223.6339 |
| 44 | 5 | 0.8846 | 0.9210 | 0.9024 | 0.8602 | 0.0901 | 0.0847 | 193.1985 | 27.6716 | 220.9727 | 2.2460 | 772 | 343.7241 | 0.0558 | 223.3728 |

## Mean and sample standard deviation

| metric | mean | std |
| --- | --- | --- |
| validation_macro_f1 | 0.8797 | 0.0078 |
| test_accuracy | 0.9249 | 0.0178 |
| test_balanced_accuracy | 0.8963 | 0.0053 |
| test_macro_f1 | 0.8586 | 0.0168 |

## Runtime (seconds)

| seed | setup_seconds | model_setup_seconds | train_seconds | validation_seconds | training_loop_seconds | test_seconds | test_samples | test_samples_per_second | checkpoint_seconds | seed_total_seconds |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 42 | 0.2445 | 0.2379 | 193.5455 | 27.6628 | 221.3105 | 2.1458 | 772 | 359.7706 | 0.0405 | 223.7499 |
| 43 | 0.0883 | 0.0820 | 193.6682 | 27.6210 | 221.3801 | 2.1075 | 772 | 366.3172 | 0.0394 | 223.6339 |
| 44 | 0.0901 | 0.0847 | 193.1985 | 27.6716 | 220.9727 | 2.2460 | 772 | 343.7241 | 0.0558 | 223.3728 |

## Runtime mean and sample standard deviation

| measurement | mean | std |
| --- | --- | --- |
| setup_seconds | 0.1410 | 0.0897 |
| model_setup_seconds | 0.1349 | 0.0892 |
| train_seconds | 193.4707 | 0.2436 |
| validation_seconds | 27.6518 | 0.0271 |
| training_loop_seconds | 221.2211 | 0.2179 |
| test_seconds | 2.1664 | 0.0715 |
| test_samples | 772.0000 | 0.0000 |
| test_samples_per_second | 356.6039 | 11.6247 |
| checkpoint_seconds | 0.0452 | 0.0092 |
| seed_total_seconds | 223.5855 | 0.1932 |

## Runtime by training stage

| seed | stage | train_seconds | validation_seconds | epoch_seconds |
| --- | --- | --- | --- | --- |
| 42 | classifier_head | 46.6928 | 9.1022 | 55.7951 |
| 42 | fine_tuning | 146.8527 | 18.5606 | 165.4137 |
| 43 | classifier_head | 47.0240 | 9.0942 | 56.1184 |
| 43 | fine_tuning | 146.6442 | 18.5267 | 165.1712 |
| 44 | classifier_head | 46.8918 | 9.1324 | 56.0244 |
| 44 | fine_tuning | 146.3067 | 18.5392 | 164.8462 |

Three-seed elapsed time: 11.18 min. Notebook elapsed time before artifact export: 11.41 min.

Timing uses a monotonic wall clock and synchronizes CUDA at measurement boundaries. Training and validation include data loading and device transfers. Test time includes loading, transfers, forward passes and metric calculation; samples/second is end-to-end evaluation throughput, not model-only inference throughput. Model setup is part of seed setup and may include a first-run weight download. Training-loop time includes validation and best-state copies. Notebook elapsed time includes imports, splitting, plotting and any manual pauses, but excludes final artifact export and the earlier image preprocessing stage. Compare timings on the same hardware, without concurrent training; first-run warmup/download and caches can affect results.

## Per-class test metrics across seeds

| class | precision_mean | precision_std | recall_mean | recall_std | f1-score_mean | f1-score_std |
| --- | --- | --- | --- | --- | --- | --- |
| foam | 0.7192 | 0.0225 | 0.8214 | 0.0000 | 0.7668 | 0.0128 |
| hard | 0.9798 | 0.0012 | 0.9297 | 0.0283 | 0.9540 | 0.0143 |
| line | 0.9692 | 0.0174 | 0.9965 | 0.0061 | 0.9826 | 0.0059 |
| pellet | 0.6534 | 0.0827 | 0.8377 | 0.0331 | 0.7312 | 0.0420 |

## Pooled test confusion matrix

| true / predicted | hard | line | pellet | foam |
| --- | --- | --- | --- | --- |
| hard | 1601 | 9 | 105 | 7 |
| line | 0 | 281 | 0 | 1 |
| pellet | 18 | 0 | 191 | 19 |
| foam | 15 | 0 | 0 | 69 |

![Pooled test confusion matrix](outputs/confusion_matrix.png)

## Interpretation limits

Use validation macro-F1 to compare experimental combinations. Test metrics are descriptive and must not be used to tune or select combinations. These results cover three seeds on one fixed group-aware split; they do not establish statistical superiority.

The loss uses training-class weights, matching the earlier notebooks. Class-imbalance methods are not varied in this experiment.
