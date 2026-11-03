# Bilinear / ResNet-18 / Freeze_then_Fine-tune

## Configuration

```json

{
  "image_method": "Bilinear",
  "backbone": "ResNet-18",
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
  "completed_at": "2026-10-26T22:05:52.790237+00:00",
  "device": "cuda",
  "device_name": "NVIDIA GeForce RTX 5070 Ti Laptop GPU",
  "cuda_version": "13.0",
  "torch_threads": 24,
  "num_workers": 0,
  "all_seeds_seconds": 554.479106600018,
  "notebook_compute_seconds": 568.6550328000158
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
| 42 | 4 | 0.8815 | 0.9158 | 0.8733 | 0.8441 | 0.1265 | 0.1200 | 158.0701 | 25.6988 | 183.8078 | 1.9997 | 772 | 386.0572 | 0.0534 | 185.9927 |
| 43 | 5 | 0.8779 | 0.9093 | 0.8762 | 0.8377 | 0.1509 | 0.1459 | 156.5969 | 25.9313 | 182.5671 | 1.8968 | 772 | 406.9980 | 0.0554 | 184.6761 |
| 44 | 13 | 0.8720 | 0.9223 | 0.8949 | 0.8529 | 0.1410 | 0.1352 | 155.9676 | 25.6910 | 181.7242 | 1.8844 | 772 | 409.6882 | 0.0522 | 183.8049 |

## Mean and sample standard deviation

| metric | mean | std |
| --- | --- | --- |
| validation_macro_f1 | 0.8771 | 0.0048 |
| test_accuracy | 0.9158 | 0.0065 |
| test_balanced_accuracy | 0.8815 | 0.0117 |
| test_macro_f1 | 0.8449 | 0.0076 |

## Runtime (seconds)

| seed | setup_seconds | model_setup_seconds | train_seconds | validation_seconds | training_loop_seconds | test_seconds | test_samples | test_samples_per_second | checkpoint_seconds | seed_total_seconds |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 42 | 0.1265 | 0.1200 | 158.0701 | 25.6988 | 183.8078 | 1.9997 | 772 | 386.0572 | 0.0534 | 185.9927 |
| 43 | 0.1509 | 0.1459 | 156.5969 | 25.9313 | 182.5671 | 1.8968 | 772 | 406.9980 | 0.0554 | 184.6761 |
| 44 | 0.1410 | 0.1352 | 155.9676 | 25.6910 | 181.7242 | 1.8844 | 772 | 409.6882 | 0.0522 | 183.8049 |

## Runtime mean and sample standard deviation

| measurement | mean | std |
| --- | --- | --- |
| setup_seconds | 0.1395 | 0.0123 |
| model_setup_seconds | 0.1337 | 0.0130 |
| train_seconds | 156.8782 | 1.0791 |
| validation_seconds | 25.7737 | 0.1365 |
| training_loop_seconds | 182.6997 | 1.0481 |
| test_seconds | 1.9270 | 0.0633 |
| test_samples | 772.0000 | 0.0000 |
| test_samples_per_second | 400.9144 | 12.9369 |
| checkpoint_seconds | 0.0537 | 0.0016 |
| seed_total_seconds | 184.8246 | 1.1014 |

## Runtime by training stage

| seed | stage | train_seconds | validation_seconds | epoch_seconds |
| --- | --- | --- | --- | --- |
| 42 | classifier_head | 44.3139 | 8.4944 | 52.8084 |
| 42 | fine_tuning | 113.7562 | 17.2044 | 130.9609 |
| 43 | classifier_head | 42.9036 | 8.5064 | 51.4101 |
| 43 | fine_tuning | 113.6933 | 17.4248 | 131.1185 |
| 44 | classifier_head | 42.6129 | 8.3725 | 50.9856 |
| 44 | fine_tuning | 113.3546 | 17.3184 | 130.6734 |

Three-seed elapsed time: 9.24 min. Notebook elapsed time before artifact export: 9.48 min.

Timing uses a monotonic wall clock and synchronizes CUDA at measurement boundaries. Training and validation include data loading and device transfers. Test time includes loading, transfers, forward passes and metric calculation; samples/second is end-to-end evaluation throughput, not model-only inference throughput. Model setup is part of seed setup and may include a first-run weight download. Training-loop time includes validation and best-state copies. Notebook elapsed time includes imports, splitting, plotting and any manual pauses, but excludes final artifact export and the earlier image preprocessing stage. Compare timings on the same hardware, without concurrent training; first-run warmup/download and caches can affect results.

## Per-class test metrics across seeds

| class | precision_mean | precision_std | recall_mean | recall_std | f1-score_mean | f1-score_std |
| --- | --- | --- | --- | --- | --- | --- |
| foam | 0.6894 | 0.0150 | 0.8452 | 0.0206 | 0.7593 | 0.0163 |
| hard | 0.9668 | 0.0097 | 0.9274 | 0.0061 | 0.9467 | 0.0052 |
| line | 0.9658 | 0.0296 | 0.9858 | 0.0061 | 0.9756 | 0.0167 |
| pellet | 0.6418 | 0.0182 | 0.7675 | 0.0649 | 0.6979 | 0.0228 |

## Pooled test confusion matrix

| true / predicted | hard | line | pellet | foam |
| --- | --- | --- | --- | --- |
| hard | 1597 | 10 | 98 | 17 |
| line | 2 | 278 | 0 | 2 |
| pellet | 40 | 0 | 175 | 13 |
| foam | 13 | 0 | 0 | 71 |

![Pooled test confusion matrix](outputs/confusion_matrix.png)

## Interpretation limits

Use validation macro-F1 to compare experimental combinations. Test metrics are descriptive and must not be used to tune or select combinations. These results cover three seeds on one fixed group-aware split; they do not establish statistical superiority.

The loss uses training-class weights, matching the earlier notebooks. Class-imbalance methods are not varied in this experiment.
