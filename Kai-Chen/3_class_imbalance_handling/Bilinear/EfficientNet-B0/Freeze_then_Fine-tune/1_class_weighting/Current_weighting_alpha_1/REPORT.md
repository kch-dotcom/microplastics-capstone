# Bilinear / EfficientNet-B0 / Freeze_then_Fine-tune / 1_class_weighting / Current_weighting_alpha_1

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
  "weight_alpha": 1.0,
  "class_weights": {
    "hard": 0.3429946743138058,
    "line": 1.7552410901467506,
    "pellet": 2.641167192429022,
    "foam": 7.344298245614035
  },
  "method_family": "1_class_weighting",
  "method_variant": "Current_weighting_alpha_1",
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
  "completed_at": "2026-10-27T08:06:51.371671+00:00",
  "device": "cuda",
  "device_name": "NVIDIA GeForce RTX 5070 Ti Laptop GPU",
  "cuda_version": "13.0",
  "torch_threads": 24,
  "num_workers": 0,
  "all_seeds_seconds": 695.4286370000045,
  "notebook_compute_seconds": 703.7339147000166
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
| hard | 2441 | 0.3430 |
| line | 477 | 1.7552 |
| pellet | 317 | 2.6412 |
| foam | 114 | 7.3443 |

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
| 42 | 4 | 0.8660 | 0.9080 | 0.9009 | 0.8405 | 0.0854 | 3349 | 105 | 50235 | 0.1213 | 0.1118 | 201.4427 | 29.8510 | 231.3774 | 2.2973 | 772 | 336.0495 | 0.0430 | 233.8478 |
| 43 | 13 | 0.8692 | 0.9158 | 0.8785 | 0.8222 | 0.0662 | 3349 | 105 | 50235 | 0.1069 | 0.1011 | 199.2157 | 29.6194 | 228.9380 | 2.2546 | 772 | 342.4138 | 0.0425 | 231.3530 |
| 44 | 2 | 0.8730 | 0.9028 | 0.9361 | 0.8643 | 0.0976 | 3349 | 105 | 50235 | 0.1001 | 0.0944 | 198.2591 | 29.5281 | 227.8367 | 2.2203 | 772 | 347.7020 | 0.0518 | 230.2175 |

## Mean and sample standard deviation

| metric | mean | std |
| --- | --- | --- |
| validation_macro_f1 | 0.8694 | 0.0035 |
| test_accuracy | 0.9089 | 0.0065 |
| test_balanced_accuracy | 0.9051 | 0.0290 |
| test_macro_f1 | 0.8423 | 0.0211 |

## Runtime (seconds)

| seed | setup_seconds | model_setup_seconds | train_seconds | validation_seconds | training_loop_seconds | test_seconds | test_samples_per_second | checkpoint_seconds | seed_total_seconds |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 42 | 0.1213 | 0.1118 | 201.4427 | 29.8510 | 231.3774 | 2.2973 | 336.0495 | 0.0430 | 233.8478 |
| 43 | 0.1069 | 0.1011 | 199.2157 | 29.6194 | 228.9380 | 2.2546 | 342.4138 | 0.0425 | 231.3530 |
| 44 | 0.1001 | 0.0944 | 198.2591 | 29.5281 | 227.8367 | 2.2203 | 347.7020 | 0.0518 | 230.2175 |

## Runtime mean and sample standard deviation

| measurement | mean | std |
| --- | --- | --- |
| setup_seconds | 0.1094 | 0.0108 |
| model_setup_seconds | 0.1024 | 0.0088 |
| train_seconds | 199.6391 | 1.6335 |
| validation_seconds | 29.6662 | 0.1665 |
| training_loop_seconds | 229.3840 | 1.8120 |
| test_seconds | 2.2574 | 0.0386 |
| test_samples_per_second | 342.0551 | 5.8345 |
| checkpoint_seconds | 0.0458 | 0.0052 |
| seed_total_seconds | 231.8061 | 1.8571 |

## Runtime by training stage

| seed | stage | train_seconds | validation_seconds | epoch_seconds |
| --- | --- | --- | --- | --- |
| 42 | classifier_head | 51.0699 | 9.9824 | 61.0525 |
| 42 | fine_tuning | 150.3728 | 19.8686 | 170.2418 |
| 43 | classifier_head | 48.8983 | 9.7299 | 58.6284 |
| 43 | fine_tuning | 150.3174 | 19.8895 | 170.2074 |
| 44 | classifier_head | 48.6265 | 9.6660 | 58.2927 |
| 44 | fine_tuning | 149.6326 | 19.8621 | 169.4952 |

Three-seed elapsed time: 11.59 min. Notebook elapsed time before artifact export: 11.73 min.

Timing uses a monotonic wall clock and synchronizes CUDA at measurement boundaries. Training and validation include data loading and device transfers. Test time includes loading, transfers, forward passes and metric calculation; samples/second is end-to-end evaluation throughput, not model-only inference throughput. Model setup is part of seed setup and may include a first-run weight download. Training-loop time includes validation and best-state copies. Notebook elapsed time includes imports, splitting, plotting and any manual pauses, but excludes final artifact export and the earlier image preprocessing stage. Compare timings on the same hardware, without concurrent training; first-run warmup/download and caches can affect results.

## Per-class test metrics across seeds

| class | precision_mean | precision_std | recall_mean | recall_std | f1-score_mean | f1-score_std |
| --- | --- | --- | --- | --- | --- | --- |
| foam | 0.6737 | 0.1206 | 0.8690 | 0.0546 | 0.7572 | 0.0977 |
| hard | 0.9861 | 0.0008 | 0.9042 | 0.0226 | 0.9433 | 0.0121 |
| line | 0.9696 | 0.0268 | 0.9965 | 0.0061 | 0.9826 | 0.0107 |
| pellet | 0.5779 | 0.0265 | 0.8509 | 0.0793 | 0.6863 | 0.0117 |

## Pooled test confusion matrix

| true / predicted | hard | line | pellet | foam |
| --- | --- | --- | --- | --- |
| hard | 1557 | 9 | 143 | 13 |
| line | 1 | 281 | 0 | 0 |
| pellet | 10 | 0 | 194 | 24 |
| foam | 11 | 0 | 0 | 73 |

![Pooled test confusion matrix](outputs/confusion_matrix.png)

## Interpretation limits

Use validation macro-F1 to compare experimental combinations. Test metrics are descriptive and must not be used to tune or select combinations. These results cover three seeds on one fixed group-aware split; they do not establish statistical superiority.

Each run activates only its classified imbalance intervention. The no-weighting run is the shared control: unweighted loss, ordinary sampling, no augmentation. All weights are calculated from original training counts; validation/test images are neither duplicated nor transformed.

Sampling balances each class exactly to the original majority count by keeping originals and sampling additional minority instances with replacement, without creating image files. Augmentation retains originals and adds one specified deterministic view for each minority training image. These methods increase reads/optimizer steps per epoch; fixed-epoch results must be interpreted together with exposure and runtime.

Phase-2 results used weighted loss AND random flips and are not the clean control for these isolated experiments. Use the matching phase-3 No_weighting_alpha_0 notebook as the comparison baseline.
