# Bilinear / MobileViT-Small / Freeze_then_Fine-tune / 3_data_augmentation / Rotation_90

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
  "completed_at": "2026-10-27T11:37:01.519927+00:00",
  "device": "cuda",
  "device_name": "NVIDIA GeForce RTX 5070 Ti Laptop GPU",
  "cuda_version": "13.0",
  "torch_threads": 24,
  "num_workers": 0,
  "all_seeds_seconds": 1120.8800370999961,
  "notebook_compute_seconds": 1129.2698889000167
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
| 42 | 13 | 0.9353 | 0.9223 | 0.9171 | 0.8779 | 0.0749 | 4257 | 134 | 63855 | 0.2701 | 0.2626 | 337.2658 | 36.2087 | 373.5985 | 2.7744 | 772 | 278.2627 | 0.0480 | 376.6987 |
| 43 | 7 | 0.9155 | 0.8925 | 0.8760 | 0.8049 | 0.0906 | 4257 | 134 | 63855 | 0.2175 | 0.2135 | 332.3313 | 35.7411 | 368.1828 | 2.7893 | 772 | 276.7689 | 0.0572 | 371.2576 |
| 44 | 9 | 0.8990 | 0.8964 | 0.9000 | 0.8474 | 0.1150 | 4257 | 134 | 63855 | 0.2412 | 0.2364 | 333.8148 | 35.9215 | 369.8523 | 2.7651 | 772 | 279.1904 | 0.0451 | 372.9119 |

## Mean and sample standard deviation

| metric | mean | std |
| --- | --- | --- |
| validation_macro_f1 | 0.9166 | 0.0182 |
| test_accuracy | 0.9037 | 0.0162 |
| test_balanced_accuracy | 0.8977 | 0.0207 |
| test_macro_f1 | 0.8434 | 0.0367 |

## Runtime (seconds)

| seed | setup_seconds | model_setup_seconds | train_seconds | validation_seconds | training_loop_seconds | test_seconds | test_samples_per_second | checkpoint_seconds | seed_total_seconds |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 42 | 0.2701 | 0.2626 | 337.2658 | 36.2087 | 373.5985 | 2.7744 | 278.2627 | 0.0480 | 376.6987 |
| 43 | 0.2175 | 0.2135 | 332.3313 | 35.7411 | 368.1828 | 2.7893 | 276.7689 | 0.0572 | 371.2576 |
| 44 | 0.2412 | 0.2364 | 333.8148 | 35.9215 | 369.8523 | 2.7651 | 279.1904 | 0.0451 | 372.9119 |

## Runtime mean and sample standard deviation

| measurement | mean | std |
| --- | --- | --- |
| setup_seconds | 0.2429 | 0.0263 |
| model_setup_seconds | 0.2375 | 0.0246 |
| train_seconds | 334.4706 | 2.5318 |
| validation_seconds | 35.9571 | 0.2358 |
| training_loop_seconds | 370.5445 | 2.7734 |
| test_seconds | 2.7763 | 0.0122 |
| test_samples_per_second | 278.0740 | 1.2217 |
| checkpoint_seconds | 0.0501 | 0.0063 |
| seed_total_seconds | 373.6227 | 2.7893 |

## Runtime by training stage

| seed | stage | train_seconds | validation_seconds | epoch_seconds |
| --- | --- | --- | --- | --- |
| 42 | classifier_head | 78.7007 | 12.1451 | 90.8460 |
| 42 | fine_tuning | 258.5650 | 24.0636 | 282.6291 |
| 43 | classifier_head | 74.1555 | 11.6011 | 85.7569 |
| 43 | fine_tuning | 258.1758 | 24.1400 | 282.3162 |
| 44 | classifier_head | 74.4751 | 11.7836 | 86.2590 |
| 44 | fine_tuning | 259.3397 | 24.1379 | 283.4781 |

Three-seed elapsed time: 18.68 min. Notebook elapsed time before artifact export: 18.82 min.

Timing uses a monotonic wall clock and synchronizes CUDA at measurement boundaries. Training and validation include data loading and device transfers. Test time includes loading, transfers, forward passes and metric calculation; samples/second is end-to-end evaluation throughput, not model-only inference throughput. Model setup is part of seed setup and may include a first-run weight download. Training-loop time includes validation and best-state copies. Notebook elapsed time includes imports, splitting, plotting and any manual pauses, but excludes final artifact export and the earlier image preprocessing stage. Compare timings on the same hardware, without concurrent training; first-run warmup/download and caches can affect results.

## Per-class test metrics across seeds

| class | precision_mean | precision_std | recall_mean | recall_std | f1-score_mean | f1-score_std |
| --- | --- | --- | --- | --- | --- | --- |
| foam | 0.7845 | 0.1652 | 0.7500 | 0.0714 | 0.7643 | 0.1155 |
| hard | 0.9897 | 0.0027 | 0.8891 | 0.0206 | 0.9366 | 0.0102 |
| line | 0.9164 | 0.0331 | 1.0000 | 0.0000 | 0.9562 | 0.0182 |
| pellet | 0.5761 | 0.0492 | 0.9518 | 0.0201 | 0.7165 | 0.0328 |

## Pooled test confusion matrix

| true / predicted | hard | line | pellet | foam |
| --- | --- | --- | --- | --- |
| hard | 1531 | 19 | 161 | 11 |
| line | 0 | 282 | 0 | 0 |
| pellet | 3 | 0 | 217 | 8 |
| foam | 13 | 7 | 1 | 63 |

![Pooled test confusion matrix](outputs/confusion_matrix.png)

## Interpretation limits

Use validation macro-F1 to compare experimental combinations. Test metrics are descriptive and must not be used to tune or select combinations. These results cover three seeds on one fixed group-aware split; they do not establish statistical superiority.

Each run activates only its classified imbalance intervention. The no-weighting run is the shared control: unweighted loss, ordinary sampling, no augmentation. All weights are calculated from original training counts; validation/test images are neither duplicated nor transformed.

Sampling balances each class exactly to the original majority count by keeping originals and sampling additional minority instances with replacement, without creating image files. Augmentation retains originals and adds one specified deterministic view for each minority training image. These methods increase reads/optimizer steps per epoch; fixed-epoch results must be interpreted together with exposure and runtime.

Phase-2 results used weighted loss AND random flips and are not the clean control for these isolated experiments. Use the matching phase-3 No_weighting_alpha_0 notebook as the comparison baseline.
