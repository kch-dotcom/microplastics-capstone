# Bilinear / EfficientNet-B0 / Freeze_then_Fine-tune / 3_data_augmentation / Rotation_90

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
  "loss": "unweighted cross entropy",
  "weight_alpha": 0.0,
  "class_weights": {
    "hard": 1.0,
    "line": 1.0,
    "pellet": 1.0,
    "foam": 1.0
  },
  "method_family": "3_data_augmentation",
  "method_variant": "Rotation_90",
  "oversampling": false,
  "augmentation": "Rotation_90",
  "minority_classes": [
    "line",
    "pellet",
    "foam"
  ],
  "sampling": "ordinary shuffled sampling",
  "expected_training_reads_per_epoch": {
    "hard": 2441,
    "line": 954,
    "pellet": 634,
    "foam": 228
  },
  "fixed_split_reference": "E:\\Microplastics-capstone\\2_method_exploration\\Bilinear\\EfficientNet-B0\\Freeze_then_Fine-tune\\outputs\\split_manifest.csv",
  "fixed_split_sha256": "c70f8c9b1a659c22bf9e636cd079ead99a1bbd37512356f7a3badfd33e1a5d86",
  "optimizer": "Adam",
  "checkpoint_selection": "validation macro-F1; earliest epoch breaks ties",
  "frozen_backbone_statistics": "fixed (eval mode)",
  "normalization": "ImageNet",
  "augmentation_policy": "originals plus one specified view per minority training image",
  "split": "group-aware approximately 70/15/15; fixed split seeds 42 and 43",
  "python": "3.12.14",
  "torch": "2.14.0+cu130",
  "completed_at": "2026-10-27T08:52:29.413548+00:00",
  "device": "cuda",
  "device_name": "NVIDIA GeForce RTX 5070 Ti Laptop GPU",
  "cuda_version": "13.0",
  "torch_threads": 24,
  "num_workers": 0,
  "all_seeds_seconds": 858.3160060000082,
  "notebook_compute_seconds": 866.5637783999846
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
| line | 954 |
| pellet | 634 |
| foam | 228 |

## Per-seed results

| seed | best_epoch | validation_macro_f1 | test_accuracy | test_balanced_accuracy | test_macro_f1 | hard_to_pellet_rate | train_reads_per_epoch | train_batches_per_epoch | total_train_reads | setup_seconds | model_setup_seconds | train_seconds | validation_seconds | training_loop_seconds | test_seconds | test_samples | test_samples_per_second | checkpoint_seconds | seed_total_seconds |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 42 | 2 | 0.9310 | 0.9547 | 0.8996 | 0.9121 | 0.0261 | 4257 | 134 | 63855 | 0.1406 | 0.1342 | 256.2952 | 29.9679 | 286.3260 | 2.3046 | 772 | 334.9749 | 0.0436 | 288.8259 |
| 43 | 3 | 0.9205 | 0.9508 | 0.9011 | 0.9081 | 0.0296 | 4257 | 134 | 63855 | 0.0946 | 0.0907 | 252.7174 | 29.4677 | 282.2617 | 2.2536 | 772 | 342.5556 | 0.0459 | 284.6658 |
| 44 | 3 | 0.9409 | 0.9521 | 0.9016 | 0.9109 | 0.0366 | 4257 | 134 | 63855 | 0.1049 | 0.1011 | 252.8449 | 29.4993 | 282.4169 | 2.2333 | 772 | 345.6816 | 0.0439 | 284.8147 |

## Mean and sample standard deviation

| metric | mean | std |
| --- | --- | --- |
| validation_macro_f1 | 0.9308 | 0.0102 |
| test_accuracy | 0.9525 | 0.0020 |
| test_balanced_accuracy | 0.9008 | 0.0011 |
| test_macro_f1 | 0.9104 | 0.0021 |

## Runtime (seconds)

| seed | setup_seconds | model_setup_seconds | train_seconds | validation_seconds | training_loop_seconds | test_seconds | test_samples_per_second | checkpoint_seconds | seed_total_seconds |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 42 | 0.1406 | 0.1342 | 256.2952 | 29.9679 | 286.3260 | 2.3046 | 334.9749 | 0.0436 | 288.8259 |
| 43 | 0.0946 | 0.0907 | 252.7174 | 29.4677 | 282.2617 | 2.2536 | 342.5556 | 0.0459 | 284.6658 |
| 44 | 0.1049 | 0.1011 | 252.8449 | 29.4993 | 282.4169 | 2.2333 | 345.6816 | 0.0439 | 284.8147 |

## Runtime mean and sample standard deviation

| measurement | mean | std |
| --- | --- | --- |
| setup_seconds | 0.1133 | 0.0241 |
| model_setup_seconds | 0.1087 | 0.0227 |
| train_seconds | 253.9525 | 2.0299 |
| validation_seconds | 29.6450 | 0.2801 |
| training_loop_seconds | 283.6682 | 2.3030 |
| test_seconds | 2.2639 | 0.0368 |
| test_samples_per_second | 341.0707 | 5.5056 |
| checkpoint_seconds | 0.0445 | 0.0012 |
| seed_total_seconds | 286.1021 | 2.3600 |

## Runtime by training stage

| seed | stage | train_seconds | validation_seconds | epoch_seconds |
| --- | --- | --- | --- | --- |
| 42 | classifier_head | 65.6682 | 10.3682 | 76.0367 |
| 42 | fine_tuning | 190.6270 | 19.5997 | 210.2271 |
| 43 | classifier_head | 61.2656 | 9.6910 | 70.9568 |
| 43 | fine_tuning | 191.4518 | 19.7767 | 211.2290 |
| 44 | classifier_head | 61.3051 | 9.6570 | 70.9624 |
| 44 | fine_tuning | 191.5398 | 19.8423 | 211.3825 |

Three-seed elapsed time: 14.31 min. Notebook elapsed time before artifact export: 14.44 min.

Timing uses a monotonic wall clock and synchronizes CUDA at measurement boundaries. Training and validation include data loading and device transfers. Test time includes loading, transfers, forward passes and metric calculation; samples/second is end-to-end evaluation throughput, not model-only inference throughput. Model setup is part of seed setup and may include a first-run weight download. Training-loop time includes validation and best-state copies. Notebook elapsed time includes imports, splitting, plotting and any manual pauses, but excludes final artifact export and the earlier image preprocessing stage. Compare timings on the same hardware, without concurrent training; first-run warmup/download and caches can affect results.

## Per-class test metrics across seeds

| class | precision_mean | precision_std | recall_mean | recall_std | f1-score_mean | f1-score_std |
| --- | --- | --- | --- | --- | --- | --- |
| foam | 0.9710 | 0.0251 | 0.7738 | 0.0206 | 0.8609 | 0.0032 |
| hard | 0.9719 | 0.0016 | 0.9652 | 0.0046 | 0.9685 | 0.0016 |
| line | 0.9759 | 0.0154 | 1.0000 | 0.0000 | 0.9878 | 0.0079 |
| pellet | 0.7890 | 0.0233 | 0.8640 | 0.0274 | 0.8243 | 0.0015 |

## Pooled test confusion matrix

| true / predicted | hard | line | pellet | foam |
| --- | --- | --- | --- | --- |
| hard | 1662 | 7 | 53 | 0 |
| line | 0 | 282 | 0 | 0 |
| pellet | 29 | 0 | 197 | 2 |
| foam | 19 | 0 | 0 | 65 |

![Pooled test confusion matrix](outputs/confusion_matrix.png)

## Interpretation limits

Use validation macro-F1 to compare experimental combinations. Test metrics are descriptive and must not be used to tune or select combinations. These results cover three seeds on one fixed group-aware split; they do not establish statistical superiority.

Each run activates only its classified imbalance intervention. The no-weighting run is the shared control: unweighted loss, ordinary sampling, no augmentation. All weights are calculated from original training counts; validation/test images are neither duplicated nor transformed.

Sampling balances each class exactly to the original majority count by keeping originals and sampling additional minority instances with replacement, without creating image files. Augmentation retains originals and adds one specified deterministic view for each minority training image. These methods increase reads/optimizer steps per epoch; fixed-epoch results must be interpreted together with exposure and runtime.

Phase-2 results used weighted loss AND random flips and are not the clean control for these isolated experiments. Use the matching phase-3 No_weighting_alpha_0 notebook as the comparison baseline.
