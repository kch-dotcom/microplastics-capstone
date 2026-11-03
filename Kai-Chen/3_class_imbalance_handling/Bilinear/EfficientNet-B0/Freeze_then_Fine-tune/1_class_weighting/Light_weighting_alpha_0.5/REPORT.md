# Bilinear / EfficientNet-B0 / Freeze_then_Fine-tune / 1_class_weighting / Light_weighting_alpha_0.5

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
  "loss": "smoothed class-weighted cross entropy",
  "weight_alpha": 0.5,
  "class_weights": {
    "hard": 0.5856574718329869,
    "line": 1.3248551204364765,
    "pellet": 1.6251668198769693,
    "foam": 2.710036576434723
  },
  "method_family": "1_class_weighting",
  "method_variant": "Light_weighting_alpha_0.5",
  "oversampling": false,
  "augmentation": null,
  "minority_classes": [
    "line",
    "pellet",
    "foam"
  ],
  "sampling": "ordinary shuffled sampling",
  "expected_training_reads_per_epoch": {
    "hard": 2441,
    "line": 477,
    "pellet": 317,
    "foam": 114
  },
  "fixed_split_reference": "E:\\Microplastics-capstone\\2_method_exploration\\Bilinear\\EfficientNet-B0\\Freeze_then_Fine-tune\\outputs\\split_manifest.csv",
  "fixed_split_sha256": "c70f8c9b1a659c22bf9e636cd079ead99a1bbd37512356f7a3badfd33e1a5d86",
  "optimizer": "Adam",
  "checkpoint_selection": "validation macro-F1; earliest epoch breaks ties",
  "frozen_backbone_statistics": "fixed (eval mode)",
  "normalization": "ImageNet",
  "augmentation_policy": "none",
  "split": "group-aware approximately 70/15/15; fixed split seeds 42 and 43",
  "python": "3.12.14",
  "torch": "2.14.0+cu130",
  "completed_at": "2026-10-27T07:55:04.385031+00:00",
  "device": "cuda",
  "device_name": "NVIDIA GeForce RTX 5070 Ti Laptop GPU",
  "cuda_version": "13.0",
  "torch_threads": 24,
  "num_workers": 0,
  "all_seeds_seconds": 686.3891222000238,
  "notebook_compute_seconds": 694.1104667999898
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
| hard | 2441 | 0.5857 |
| line | 477 | 1.3249 |
| pellet | 317 | 1.6252 |
| foam | 114 | 2.7100 |

## Training exposure per epoch

| class | reads |
| --- | --- |
| hard | 2441 |
| line | 477 |
| pellet | 317 |
| foam | 114 |

## Per-seed results

| seed | best_epoch | validation_macro_f1 | test_accuracy | test_balanced_accuracy | test_macro_f1 | hard_to_pellet_rate | train_reads_per_epoch | train_batches_per_epoch | total_train_reads | setup_seconds | model_setup_seconds | train_seconds | validation_seconds | training_loop_seconds | test_seconds | test_samples | test_samples_per_second | checkpoint_seconds | seed_total_seconds |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 42 | 4 | 0.9064 | 0.9313 | 0.8946 | 0.8741 | 0.0557 | 3349 | 105 | 50235 | 0.1102 | 0.1038 | 199.5610 | 29.6718 | 229.3209 | 2.2612 | 772 | 341.4166 | 0.0562 | 231.7571 |
| 43 | 4 | 0.9012 | 0.9352 | 0.8987 | 0.8743 | 0.0488 | 3349 | 105 | 50235 | 0.1089 | 0.1028 | 195.9064 | 29.3194 | 225.2819 | 2.1981 | 772 | 351.2170 | 0.0510 | 227.6554 |
| 44 | 2 | 0.9254 | 0.9313 | 0.9145 | 0.8916 | 0.0610 | 3349 | 105 | 50235 | 0.0973 | 0.0917 | 195.7172 | 28.8447 | 224.6198 | 2.1963 | 772 | 351.5027 | 0.0430 | 226.9649 |

## Mean and sample standard deviation

| metric | mean | std |
| --- | --- | --- |
| validation_macro_f1 | 0.9110 | 0.0127 |
| test_accuracy | 0.9326 | 0.0022 |
| test_balanced_accuracy | 0.9026 | 0.0105 |
| test_macro_f1 | 0.8800 | 0.0100 |

## Runtime (seconds)

| seed | setup_seconds | model_setup_seconds | train_seconds | validation_seconds | training_loop_seconds | test_seconds | test_samples_per_second | checkpoint_seconds | seed_total_seconds |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 42 | 0.1102 | 0.1038 | 199.5610 | 29.6718 | 229.3209 | 2.2612 | 341.4166 | 0.0562 | 231.7571 |
| 43 | 0.1089 | 0.1028 | 195.9064 | 29.3194 | 225.2819 | 2.1981 | 351.2170 | 0.0510 | 227.6554 |
| 44 | 0.0973 | 0.0917 | 195.7172 | 28.8447 | 224.6198 | 2.1963 | 351.5027 | 0.0430 | 226.9649 |

## Runtime mean and sample standard deviation

| measurement | mean | std |
| --- | --- | --- |
| setup_seconds | 0.1054 | 0.0071 |
| model_setup_seconds | 0.0995 | 0.0067 |
| train_seconds | 197.0615 | 2.1667 |
| validation_seconds | 29.2786 | 0.4150 |
| training_loop_seconds | 226.4076 | 2.5447 |
| test_seconds | 2.2185 | 0.0370 |
| test_samples_per_second | 348.0454 | 5.7425 |
| checkpoint_seconds | 0.0501 | 0.0066 |
| seed_total_seconds | 228.7924 | 2.5906 |

## Runtime by training stage

| seed | stage | train_seconds | validation_seconds | epoch_seconds |
| --- | --- | --- | --- | --- |
| 42 | classifier_head | 50.9526 | 10.1436 | 61.0964 |
| 42 | fine_tuning | 148.6084 | 19.5282 | 168.1371 |
| 43 | classifier_head | 47.6345 | 9.6186 | 57.2533 |
| 43 | fine_tuning | 148.2720 | 19.7008 | 167.9732 |
| 44 | classifier_head | 47.5849 | 9.5860 | 57.1711 |
| 44 | fine_tuning | 148.1323 | 19.2587 | 167.3914 |

Three-seed elapsed time: 11.44 min. Notebook elapsed time before artifact export: 11.57 min.

Timing uses a monotonic wall clock and synchronizes CUDA at measurement boundaries. Training and validation include data loading and device transfers. Test time includes loading, transfers, forward passes and metric calculation; samples/second is end-to-end evaluation throughput, not model-only inference throughput. Model setup is part of seed setup and may include a first-run weight download. Training-loop time includes validation and best-state copies. Notebook elapsed time includes imports, splitting, plotting and any manual pauses, but excludes final artifact export and the earlier image preprocessing stage. Compare timings on the same hardware, without concurrent training; first-run warmup/download and caches can affect results.

## Per-class test metrics across seeds

| class | precision_mean | precision_std | recall_mean | recall_std | f1-score_mean | f1-score_std |
| --- | --- | --- | --- | --- | --- | --- |
| foam | 0.8338 | 0.0784 | 0.8095 | 0.0206 | 0.8203 | 0.0414 |
| hard | 0.9764 | 0.0017 | 0.9367 | 0.0079 | 0.9561 | 0.0038 |
| line | 0.9725 | 0.0115 | 1.0000 | 0.0000 | 0.9860 | 0.0060 |
| pellet | 0.6753 | 0.0151 | 0.8640 | 0.0402 | 0.7575 | 0.0081 |

## Pooled test confusion matrix

| true / predicted | hard | line | pellet | foam |
| --- | --- | --- | --- | --- |
| hard | 1613 | 8 | 95 | 6 |
| line | 0 | 282 | 0 | 0 |
| pellet | 23 | 0 | 197 | 8 |
| foam | 16 | 0 | 0 | 68 |

![Pooled test confusion matrix](outputs/confusion_matrix.png)

## Interpretation limits

Use validation macro-F1 to compare experimental combinations. Test metrics are descriptive and must not be used to tune or select combinations. These results cover three seeds on one fixed group-aware split; they do not establish statistical superiority.

Each run activates only its classified imbalance intervention. The no-weighting run is the shared control: unweighted loss, ordinary sampling, no augmentation. All weights are calculated from original training counts; validation/test images are neither duplicated nor transformed.

Sampling balances each class exactly to the original majority count by keeping originals and sampling additional minority instances with replacement, without creating image files. Augmentation retains originals and adds one specified deterministic view for each minority training image. These methods increase reads/optimizer steps per epoch; fixed-epoch results must be interpreted together with exposure and runtime.

Phase-2 results used weighted loss AND random flips and are not the clean control for these isolated experiments. Use the matching phase-3 No_weighting_alpha_0 notebook as the comparison baseline.
