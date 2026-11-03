# Bilinear / EfficientNet-B0 / Freeze / 3_data_augmentation / Vertical_flip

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
  "method_variant": "Vertical_flip",
  "oversampling": false,
  "augmentation": "Vertical_flip",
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
  "completed_at": "2026-10-27T07:31:52.570903+00:00",
  "device": "cuda",
  "device_name": "NVIDIA GeForce RTX 5070 Ti Laptop GPU",
  "cuda_version": "13.0",
  "torch_threads": 24,
  "num_workers": 0,
  "all_seeds_seconds": 626.1772203000146,
  "notebook_compute_seconds": 633.3956631000037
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
| 42 | 2 | 0.9347 | 0.9611 | 0.9074 | 0.9251 | 0.0226 | 4257 | 134 | 63855 | 0.1036 | 0.0972 | 180.2272 | 28.3625 | 208.6479 | 2.1419 | 772 | 360.4328 | 0.0400 | 210.9444 |
| 43 | 3 | 0.9258 | 0.9482 | 0.9116 | 0.9059 | 0.0383 | 4257 | 134 | 63855 | 0.0909 | 0.0869 | 176.7186 | 27.9922 | 204.7762 | 2.0833 | 772 | 370.5739 | 0.0397 | 206.9975 |
| 44 | 3 | 0.9388 | 0.9560 | 0.9148 | 0.9235 | 0.0314 | 4257 | 134 | 63855 | 0.0945 | 0.0905 | 177.6874 | 28.2469 | 206.0168 | 2.0683 | 772 | 373.2513 | 0.0392 | 208.2285 |

## Mean and sample standard deviation

| metric | mean | std |
| --- | --- | --- |
| validation_macro_f1 | 0.9331 | 0.0066 |
| test_accuracy | 0.9551 | 0.0065 |
| test_balanced_accuracy | 0.9113 | 0.0037 |
| test_macro_f1 | 0.9181 | 0.0106 |

## Runtime (seconds)

| seed | setup_seconds | model_setup_seconds | train_seconds | validation_seconds | training_loop_seconds | test_seconds | test_samples_per_second | checkpoint_seconds | seed_total_seconds |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 42 | 0.1036 | 0.0972 | 180.2272 | 28.3625 | 208.6479 | 2.1419 | 360.4328 | 0.0400 | 210.9444 |
| 43 | 0.0909 | 0.0869 | 176.7186 | 27.9922 | 204.7762 | 2.0833 | 370.5739 | 0.0397 | 206.9975 |
| 44 | 0.0945 | 0.0905 | 177.6874 | 28.2469 | 206.0168 | 2.0683 | 373.2513 | 0.0392 | 208.2285 |

## Runtime mean and sample standard deviation

| measurement | mean | std |
| --- | --- | --- |
| setup_seconds | 0.0963 | 0.0065 |
| model_setup_seconds | 0.0915 | 0.0052 |
| train_seconds | 178.2111 | 1.8120 |
| validation_seconds | 28.2005 | 0.1894 |
| training_loop_seconds | 206.4803 | 1.9770 |
| test_seconds | 2.0978 | 0.0389 |
| test_samples_per_second | 368.0860 | 6.7617 |
| checkpoint_seconds | 0.0396 | 0.0004 |
| seed_total_seconds | 208.7234 | 2.0195 |

## Runtime by training stage

| seed | stage | train_seconds | validation_seconds | epoch_seconds |
| --- | --- | --- | --- | --- |
| 42 | freeze_only | 180.2272 | 28.3625 | 208.5904 |
| 43 | freeze_only | 176.7186 | 27.9922 | 204.7114 |
| 44 | freeze_only | 177.6874 | 28.2469 | 205.9349 |

Three-seed elapsed time: 10.44 min. Notebook elapsed time before artifact export: 10.56 min.

Timing uses a monotonic wall clock and synchronizes CUDA at measurement boundaries. Training and validation include data loading and device transfers. Test time includes loading, transfers, forward passes and metric calculation; samples/second is end-to-end evaluation throughput, not model-only inference throughput. Model setup is part of seed setup and may include a first-run weight download. Training-loop time includes validation and best-state copies. Notebook elapsed time includes imports, splitting, plotting and any manual pauses, but excludes final artifact export and the earlier image preprocessing stage. Compare timings on the same hardware, without concurrent training; first-run warmup/download and caches can affect results.

## Per-class test metrics across seeds

| class | precision_mean | precision_std | recall_mean | recall_std | f1-score_mean | f1-score_std |
| --- | --- | --- | --- | --- | --- | --- |
| foam | 0.9733 | 0.0462 | 0.8095 | 0.0206 | 0.8833 | 0.0173 |
| hard | 0.9743 | 0.0024 | 0.9663 | 0.0096 | 0.9702 | 0.0037 |
| line | 0.9826 | 0.0117 | 0.9965 | 0.0061 | 0.9895 | 0.0052 |
| pellet | 0.7912 | 0.0428 | 0.8728 | 0.0076 | 0.8296 | 0.0235 |

## Pooled test confusion matrix

| true / predicted | hard | line | pellet | foam |
| --- | --- | --- | --- | --- |
| hard | 1664 | 5 | 53 | 0 |
| line | 1 | 281 | 0 | 0 |
| pellet | 27 | 0 | 199 | 2 |
| foam | 16 | 0 | 0 | 68 |

![Pooled test confusion matrix](outputs/confusion_matrix.png)

## Interpretation limits

Use validation macro-F1 to compare experimental combinations. Test metrics are descriptive and must not be used to tune or select combinations. These results cover three seeds on one fixed group-aware split; they do not establish statistical superiority.

Each run activates only its classified imbalance intervention. The no-weighting run is the shared control: unweighted loss, ordinary sampling, no augmentation. All weights are calculated from original training counts; validation/test images are neither duplicated nor transformed.

Sampling balances each class exactly to the original majority count by keeping originals and sampling additional minority instances with replacement, without creating image files. Augmentation retains originals and adds one specified deterministic view for each minority training image. These methods increase reads/optimizer steps per epoch; fixed-epoch results must be interpreted together with exposure and runtime.

Phase-2 results used weighted loss AND random flips and are not the clean control for these isolated experiments. Use the matching phase-3 No_weighting_alpha_0 notebook as the comparison baseline.
