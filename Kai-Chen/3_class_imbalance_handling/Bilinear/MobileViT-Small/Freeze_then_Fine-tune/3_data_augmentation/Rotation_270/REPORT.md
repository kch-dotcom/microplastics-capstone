# Bilinear / MobileViT-Small / Freeze_then_Fine-tune / 3_data_augmentation / Rotation_270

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
  "loss": "unweighted cross entropy",
  "weight_alpha": 0.0,
  "class_weights": {
    "hard": 1.0,
    "line": 1.0,
    "pellet": 1.0,
    "foam": 1.0
  },
  "method_family": "3_data_augmentation",
  "method_variant": "Rotation_270",
  "oversampling": false,
  "augmentation": "Rotation_270",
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
  "fixed_split_reference": "E:\\Microplastics-capstone\\2_method_exploration\\Bilinear\\MobileViT-Small\\Freeze_then_Fine-tune\\outputs\\split_manifest.csv",
  "fixed_split_sha256": "c70f8c9b1a659c22bf9e636cd079ead99a1bbd37512356f7a3badfd33e1a5d86",
  "optimizer": "Adam",
  "checkpoint_selection": "validation macro-F1; earliest epoch breaks ties",
  "frozen_backbone_statistics": "fixed (eval mode)",
  "normalization": "identity",
  "augmentation_policy": "originals plus one specified view per minority training image",
  "split": "group-aware approximately 70/15/15; fixed split seeds 42 and 43",
  "python": "3.12.14",
  "torch": "2.14.0+cu130",
  "completed_at": "2026-10-27T12:14:37.606980+00:00",
  "device": "cuda",
  "device_name": "NVIDIA GeForce RTX 5070 Ti Laptop GPU",
  "cuda_version": "13.0",
  "torch_threads": 24,
  "num_workers": 0,
  "all_seeds_seconds": 1115.3347814000153,
  "notebook_compute_seconds": 1124.1814139999915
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
| 42 | 10 | 0.9003 | 0.8873 | 0.8997 | 0.8234 | 0.1150 | 4257 | 134 | 63855 | 0.2985 | 0.2919 | 334.5356 | 35.8841 | 370.5367 | 2.7514 | 772 | 280.5833 | 0.0492 | 373.6439 |
| 43 | 13 | 0.9115 | 0.9119 | 0.9051 | 0.8481 | 0.0871 | 4257 | 134 | 63855 | 0.1960 | 0.1912 | 331.7868 | 35.4739 | 367.3872 | 2.7275 | 772 | 283.0399 | 0.0433 | 370.3631 |
| 44 | 9 | 0.9101 | 0.9119 | 0.9166 | 0.8750 | 0.0976 | 4257 | 134 | 63855 | 0.2318 | 0.2265 | 332.3597 | 35.8500 | 368.3270 | 2.6902 | 772 | 286.9623 | 0.0575 | 371.3164 |

## Mean and sample standard deviation

| metric | mean | std |
| --- | --- | --- |
| validation_macro_f1 | 0.9073 | 0.0061 |
| test_accuracy | 0.9037 | 0.0142 |
| test_balanced_accuracy | 0.9071 | 0.0086 |
| test_macro_f1 | 0.8488 | 0.0258 |

## Runtime (seconds)

| seed | setup_seconds | model_setup_seconds | train_seconds | validation_seconds | training_loop_seconds | test_seconds | test_samples_per_second | checkpoint_seconds | seed_total_seconds |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 42 | 0.2985 | 0.2919 | 334.5356 | 35.8841 | 370.5367 | 2.7514 | 280.5833 | 0.0492 | 373.6439 |
| 43 | 0.1960 | 0.1912 | 331.7868 | 35.4739 | 367.3872 | 2.7275 | 283.0399 | 0.0433 | 370.3631 |
| 44 | 0.2318 | 0.2265 | 332.3597 | 35.8500 | 368.3270 | 2.6902 | 286.9623 | 0.0575 | 371.3164 |

## Runtime mean and sample standard deviation

| measurement | mean | std |
| --- | --- | --- |
| setup_seconds | 0.2421 | 0.0520 |
| model_setup_seconds | 0.2365 | 0.0511 |
| train_seconds | 332.8941 | 1.4502 |
| validation_seconds | 35.7360 | 0.2276 |
| training_loop_seconds | 368.7503 | 1.6169 |
| test_seconds | 2.7231 | 0.0308 |
| test_samples_per_second | 283.5285 | 3.2174 |
| checkpoint_seconds | 0.0500 | 0.0071 |
| seed_total_seconds | 371.7745 | 1.6877 |

## Runtime by training stage

| seed | stage | train_seconds | validation_seconds | epoch_seconds |
| --- | --- | --- | --- | --- |
| 42 | classifier_head | 75.9774 | 11.9840 | 87.9617 |
| 42 | fine_tuning | 258.5582 | 23.9000 | 282.4588 |
| 43 | classifier_head | 74.1037 | 11.6314 | 85.7353 |
| 43 | fine_tuning | 257.6831 | 23.8425 | 281.5261 |
| 44 | classifier_head | 75.0108 | 11.9391 | 86.9500 |
| 44 | fine_tuning | 257.3489 | 23.9109 | 281.2603 |

Three-seed elapsed time: 18.59 min. Notebook elapsed time before artifact export: 18.74 min.

Timing uses a monotonic wall clock and synchronizes CUDA at measurement boundaries. Training and validation include data loading and device transfers. Test time includes loading, transfers, forward passes and metric calculation; samples/second is end-to-end evaluation throughput, not model-only inference throughput. Model setup is part of seed setup and may include a first-run weight download. Training-loop time includes validation and best-state copies. Notebook elapsed time includes imports, splitting, plotting and any manual pauses, but excludes final artifact export and the earlier image preprocessing stage. Compare timings on the same hardware, without concurrent training; first-run warmup/download and caches can affect results.

## Per-class test metrics across seeds

| class | precision_mean | precision_std | recall_mean | recall_std | f1-score_mean | f1-score_std |
| --- | --- | --- | --- | --- | --- | --- |
| foam | 0.7839 | 0.1510 | 0.8095 | 0.0206 | 0.7904 | 0.0638 |
| hard | 0.9903 | 0.0018 | 0.8891 | 0.0179 | 0.9369 | 0.0095 |
| line | 0.9527 | 0.0056 | 1.0000 | 0.0000 | 0.9758 | 0.0029 |
| pellet | 0.5520 | 0.0388 | 0.9298 | 0.0498 | 0.6922 | 0.0376 |

## Pooled test confusion matrix

| true / predicted | hard | line | pellet | foam |
| --- | --- | --- | --- | --- |
| hard | 1531 | 13 | 172 | 6 |
| line | 0 | 282 | 0 | 0 |
| pellet | 1 | 0 | 212 | 15 |
| foam | 14 | 1 | 1 | 68 |

![Pooled test confusion matrix](outputs/confusion_matrix.png)

## Interpretation limits

Use validation macro-F1 to compare experimental combinations. Test metrics are descriptive and must not be used to tune or select combinations. These results cover three seeds on one fixed group-aware split; they do not establish statistical superiority.

Each run activates only its classified imbalance intervention. The no-weighting run is the shared control: unweighted loss, ordinary sampling, no augmentation. All weights are calculated from original training counts; validation/test images are neither duplicated nor transformed.

Sampling balances each class exactly to the original majority count by keeping originals and sampling additional minority instances with replacement, without creating image files. Augmentation retains originals and adds one specified deterministic view for each minority training image. These methods increase reads/optimizer steps per epoch; fixed-epoch results must be interpreted together with exposure and runtime.

Phase-2 results used weighted loss AND random flips and are not the clean control for these isolated experiments. Use the matching phase-3 No_weighting_alpha_0 notebook as the comparison baseline.
