# Bilinear / MobileViT-Small / Freeze_then_Fine-tune / 3_data_augmentation / Rotation_180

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
  "method_variant": "Rotation_180",
  "oversampling": false,
  "augmentation": "Rotation_180",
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
  "completed_at": "2026-10-27T11:55:50.029279+00:00",
  "device": "cuda",
  "device_name": "NVIDIA GeForce RTX 5070 Ti Laptop GPU",
  "cuda_version": "13.0",
  "torch_threads": 24,
  "num_workers": 0,
  "all_seeds_seconds": 1115.6700913000095,
  "notebook_compute_seconds": 1124.5868297999841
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
| 42 | 5 | 0.8859 | 0.9365 | 0.8941 | 0.8869 | 0.0436 | 4257 | 134 | 63855 | 0.4053 | 0.3975 | 333.6803 | 36.0714 | 369.8442 | 2.7856 | 772 | 277.1375 | 0.0468 | 373.0893 |
| 43 | 15 | 0.9007 | 0.9067 | 0.9069 | 0.8651 | 0.1028 | 4257 | 134 | 63855 | 0.1784 | 0.1734 | 333.5018 | 35.8187 | 369.4414 | 2.7008 | 772 | 285.8409 | 0.0452 | 372.3730 |
| 44 | 13 | 0.9182 | 0.9352 | 0.9129 | 0.8768 | 0.0592 | 4257 | 134 | 63855 | 0.2098 | 0.2059 | 331.4804 | 35.5794 | 367.1861 | 2.7481 | 772 | 280.9231 | 0.0440 | 370.1961 |

## Mean and sample standard deviation

| metric | mean | std |
| --- | --- | --- |
| validation_macro_f1 | 0.9016 | 0.0162 |
| test_accuracy | 0.9262 | 0.0168 |
| test_balanced_accuracy | 0.9046 | 0.0096 |
| test_macro_f1 | 0.8763 | 0.0109 |

## Runtime (seconds)

| seed | setup_seconds | model_setup_seconds | train_seconds | validation_seconds | training_loop_seconds | test_seconds | test_samples_per_second | checkpoint_seconds | seed_total_seconds |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 42 | 0.4053 | 0.3975 | 333.6803 | 36.0714 | 369.8442 | 2.7856 | 277.1375 | 0.0468 | 373.0893 |
| 43 | 0.1784 | 0.1734 | 333.5018 | 35.8187 | 369.4414 | 2.7008 | 285.8409 | 0.0452 | 372.3730 |
| 44 | 0.2098 | 0.2059 | 331.4804 | 35.5794 | 367.1861 | 2.7481 | 280.9231 | 0.0440 | 370.1961 |

## Runtime mean and sample standard deviation

| measurement | mean | std |
| --- | --- | --- |
| setup_seconds | 0.2645 | 0.1230 |
| model_setup_seconds | 0.2589 | 0.1211 |
| train_seconds | 332.8875 | 1.2219 |
| validation_seconds | 35.8232 | 0.2460 |
| training_loop_seconds | 368.8239 | 1.4326 |
| test_seconds | 2.7448 | 0.0425 |
| test_samples_per_second | 281.3005 | 4.3640 |
| checkpoint_seconds | 0.0453 | 0.0014 |
| seed_total_seconds | 371.8861 | 1.5068 |

## Runtime by training stage

| seed | stage | train_seconds | validation_seconds | epoch_seconds |
| --- | --- | --- | --- | --- |
| 42 | classifier_head | 75.9517 | 12.1282 | 88.0802 |
| 42 | fine_tuning | 257.7286 | 23.9433 | 281.6724 |
| 43 | classifier_head | 74.1935 | 11.6787 | 85.8723 |
| 43 | fine_tuning | 259.3083 | 24.1400 | 283.4489 |
| 44 | classifier_head | 74.1283 | 11.6448 | 85.7733 |
| 44 | fine_tuning | 257.3521 | 23.9346 | 281.2872 |

Three-seed elapsed time: 18.59 min. Notebook elapsed time before artifact export: 18.74 min.

Timing uses a monotonic wall clock and synchronizes CUDA at measurement boundaries. Training and validation include data loading and device transfers. Test time includes loading, transfers, forward passes and metric calculation; samples/second is end-to-end evaluation throughput, not model-only inference throughput. Model setup is part of seed setup and may include a first-run weight download. Training-loop time includes validation and best-state copies. Notebook elapsed time includes imports, splitting, plotting and any manual pauses, but excludes final artifact export and the earlier image preprocessing stage. Compare timings on the same hardware, without concurrent training; first-run warmup/download and caches can affect results.

## Per-class test metrics across seeds

| class | precision_mean | precision_std | recall_mean | recall_std | f1-score_mean | f1-score_std |
| --- | --- | --- | --- | --- | --- | --- |
| foam | 0.8667 | 0.0866 | 0.7976 | 0.0206 | 0.8285 | 0.0306 |
| hard | 0.9823 | 0.0079 | 0.9245 | 0.0286 | 0.9523 | 0.0134 |
| line | 0.9624 | 0.0206 | 0.9929 | 0.0061 | 0.9774 | 0.0129 |
| pellet | 0.6433 | 0.0852 | 0.9035 | 0.0532 | 0.7470 | 0.0426 |

## Pooled test confusion matrix

| true / predicted | hard | line | pellet | foam |
| --- | --- | --- | --- | --- |
| hard | 1592 | 11 | 118 | 1 |
| line | 2 | 280 | 0 | 0 |
| pellet | 12 | 0 | 206 | 10 |
| foam | 15 | 0 | 2 | 67 |

![Pooled test confusion matrix](outputs/confusion_matrix.png)

## Interpretation limits

Use validation macro-F1 to compare experimental combinations. Test metrics are descriptive and must not be used to tune or select combinations. These results cover three seeds on one fixed group-aware split; they do not establish statistical superiority.

Each run activates only its classified imbalance intervention. The no-weighting run is the shared control: unweighted loss, ordinary sampling, no augmentation. All weights are calculated from original training counts; validation/test images are neither duplicated nor transformed.

Sampling balances each class exactly to the original majority count by keeping originals and sampling additional minority instances with replacement, without creating image files. Augmentation retains originals and adds one specified deterministic view for each minority training image. These methods increase reads/optimizer steps per epoch; fixed-epoch results must be interpreted together with exposure and runtime.

Phase-2 results used weighted loss AND random flips and are not the clean control for these isolated experiments. Use the matching phase-3 No_weighting_alpha_0 notebook as the comparison baseline.
