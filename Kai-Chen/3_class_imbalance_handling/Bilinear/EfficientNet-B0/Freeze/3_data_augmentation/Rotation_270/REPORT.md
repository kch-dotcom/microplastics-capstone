# Bilinear / EfficientNet-B0 / Freeze / 3_data_augmentation / Rotation_270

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
  "fixed_split_reference": "E:\\Microplastics-capstone\\2_method_exploration\\Bilinear\\EfficientNet-B0\\Freeze\\outputs\\split_manifest.csv",
  "fixed_split_sha256": "c70f8c9b1a659c22bf9e636cd079ead99a1bbd37512356f7a3badfd33e1a5d86",
  "optimizer": "Adam",
  "checkpoint_selection": "validation macro-F1; earliest epoch breaks ties",
  "frozen_backbone_statistics": "fixed (eval mode)",
  "normalization": "ImageNet",
  "augmentation_policy": "originals plus one specified view per minority training image",
  "split": "group-aware approximately 70/15/15; fixed split seeds 42 and 43",
  "python": "3.12.14",
  "torch": "2.14.0+cu130",
  "completed_at": "2026-10-27T07:10:27.168378+00:00",
  "device": "cuda",
  "device_name": "NVIDIA GeForce RTX 5070 Ti Laptop GPU",
  "cuda_version": "13.0",
  "torch_threads": 24,
  "num_workers": 0,
  "all_seeds_seconds": 655.8148761000193,
  "notebook_compute_seconds": 664.5446034999914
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
| 42 | 2 | 0.9278 | 0.9585 | 0.9009 | 0.9168 | 0.0226 | 4257 | 134 | 63855 | 0.1384 | 0.1297 | 203.2993 | 32.9414 | 236.2969 | 7.0282 | 772 | 109.8431 | 0.0387 | 243.5168 |
| 43 | 2 | 0.9261 | 0.9417 | 0.9009 | 0.8985 | 0.0453 | 4257 | 134 | 63855 | 0.1045 | 0.1006 | 175.4212 | 27.7434 | 203.2093 | 2.0726 | 772 | 372.4735 | 0.0401 | 205.4394 |
| 44 | 3 | 0.9395 | 0.9598 | 0.9127 | 0.9244 | 0.0261 | 4257 | 134 | 63855 | 0.0899 | 0.0859 | 176.3796 | 28.1746 | 204.6304 | 2.0840 | 772 | 370.4489 | 0.0390 | 206.8529 |

## Mean and sample standard deviation

| metric | mean | std |
| --- | --- | --- |
| validation_macro_f1 | 0.9312 | 0.0073 |
| test_accuracy | 0.9534 | 0.0101 |
| test_balanced_accuracy | 0.9048 | 0.0068 |
| test_macro_f1 | 0.9132 | 0.0133 |

## Runtime (seconds)

| seed | setup_seconds | model_setup_seconds | train_seconds | validation_seconds | training_loop_seconds | test_seconds | test_samples_per_second | checkpoint_seconds | seed_total_seconds |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 42 | 0.1384 | 0.1297 | 203.2993 | 32.9414 | 236.2969 | 7.0282 | 109.8431 | 0.0387 | 243.5168 |
| 43 | 0.1045 | 0.1006 | 175.4212 | 27.7434 | 203.2093 | 2.0726 | 372.4735 | 0.0401 | 205.4394 |
| 44 | 0.0899 | 0.0859 | 176.3796 | 28.1746 | 204.6304 | 2.0840 | 370.4489 | 0.0390 | 206.8529 |

## Runtime mean and sample standard deviation

| measurement | mean | std |
| --- | --- | --- |
| setup_seconds | 0.1109 | 0.0249 |
| model_setup_seconds | 0.1054 | 0.0223 |
| train_seconds | 185.0334 | 15.8260 |
| validation_seconds | 29.6198 | 2.8847 |
| training_loop_seconds | 214.7122 | 18.7064 |
| test_seconds | 3.7283 | 2.8578 |
| test_samples_per_second | 284.2552 | 151.0487 |
| checkpoint_seconds | 0.0393 | 0.0007 |
| seed_total_seconds | 218.6030 | 21.5875 |

## Runtime by training stage

| seed | stage | train_seconds | validation_seconds | epoch_seconds |
| --- | --- | --- | --- | --- |
| 42 | freeze_only | 203.2993 | 32.9414 | 236.2414 |
| 43 | freeze_only | 175.4212 | 27.7434 | 203.1653 |
| 44 | freeze_only | 176.3796 | 28.1746 | 204.5549 |

Three-seed elapsed time: 10.93 min. Notebook elapsed time before artifact export: 11.08 min.

Timing uses a monotonic wall clock and synchronizes CUDA at measurement boundaries. Training and validation include data loading and device transfers. Test time includes loading, transfers, forward passes and metric calculation; samples/second is end-to-end evaluation throughput, not model-only inference throughput. Model setup is part of seed setup and may include a first-run weight download. Training-loop time includes validation and best-state copies. Notebook elapsed time includes imports, splitting, plotting and any manual pauses, but excludes final artifact export and the earlier image preprocessing stage. Compare timings on the same hardware, without concurrent training; first-run warmup/download and caches can affect results.

## Per-class test metrics across seeds

| class | precision_mean | precision_std | recall_mean | recall_std | f1-score_mean | f1-score_std |
| --- | --- | --- | --- | --- | --- | --- |
| foam | 0.9710 | 0.0251 | 0.7857 | 0.0000 | 0.8685 | 0.0100 |
| hard | 0.9731 | 0.0025 | 0.9652 | 0.0138 | 0.9691 | 0.0068 |
| line | 0.9792 | 0.0102 | 1.0000 | 0.0000 | 0.9895 | 0.0052 |
| pellet | 0.7893 | 0.0625 | 0.8684 | 0.0263 | 0.8259 | 0.0360 |

## Pooled test confusion matrix

| true / predicted | hard | line | pellet | foam |
| --- | --- | --- | --- | --- |
| hard | 1662 | 6 | 54 | 0 |
| line | 0 | 282 | 0 | 0 |
| pellet | 28 | 0 | 198 | 2 |
| foam | 18 | 0 | 0 | 66 |

![Pooled test confusion matrix](outputs/confusion_matrix.png)

## Interpretation limits

Use validation macro-F1 to compare experimental combinations. Test metrics are descriptive and must not be used to tune or select combinations. These results cover three seeds on one fixed group-aware split; they do not establish statistical superiority.

Each run activates only its classified imbalance intervention. The no-weighting run is the shared control: unweighted loss, ordinary sampling, no augmentation. All weights are calculated from original training counts; validation/test images are neither duplicated nor transformed.

Sampling balances each class exactly to the original majority count by keeping originals and sampling additional minority instances with replacement, without creating image files. Augmentation retains originals and adds one specified deterministic view for each minority training image. These methods increase reads/optimizer steps per epoch; fixed-epoch results must be interpreted together with exposure and runtime.

Phase-2 results used weighted loss AND random flips and are not the clean control for these isolated experiments. Use the matching phase-3 No_weighting_alpha_0 notebook as the comparison baseline.
