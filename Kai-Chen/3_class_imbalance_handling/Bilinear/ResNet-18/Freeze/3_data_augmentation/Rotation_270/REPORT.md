# Bilinear / ResNet-18 / Freeze / 3_data_augmentation / Rotation_270

## Configuration

```json

{
  "image_method": "Bilinear",
  "backbone": "ResNet-18",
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
  "fixed_split_reference": "E:\\Microplastics-capstone\\2_method_exploration\\Bilinear\\ResNet-18\\Freeze\\outputs\\split_manifest.csv",
  "fixed_split_sha256": "c70f8c9b1a659c22bf9e636cd079ead99a1bbd37512356f7a3badfd33e1a5d86",
  "optimizer": "Adam",
  "checkpoint_selection": "validation macro-F1; earliest epoch breaks ties",
  "frozen_backbone_statistics": "fixed (eval mode)",
  "normalization": "ImageNet",
  "augmentation_policy": "originals plus one specified view per minority training image",
  "split": "group-aware approximately 70/15/15; fixed split seeds 42 and 43",
  "python": "3.12.14",
  "torch": "2.14.0+cu130",
  "completed_at": "2026-10-27T05:30:30.117798+00:00",
  "device": "cuda",
  "device_name": "NVIDIA GeForce RTX 5070 Ti Laptop GPU",
  "cuda_version": "13.0",
  "torch_threads": 24,
  "num_workers": 0,
  "all_seeds_seconds": 567.8369368000131,
  "notebook_compute_seconds": 575.0252652000054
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
| 42 | 2 | 0.9093 | 0.9210 | 0.8689 | 0.8689 | 0.0470 | 4257 | 134 | 63855 | 0.1322 | 0.1247 | 163.2205 | 25.8639 | 189.1055 | 1.9191 | 772 | 402.2748 | 0.0638 | 191.2235 |
| 43 | 12 | 0.9130 | 0.9171 | 0.8812 | 0.8533 | 0.0610 | 4257 | 134 | 63855 | 0.1235 | 0.1193 | 160.3882 | 25.3229 | 185.7556 | 1.9437 | 772 | 397.1830 | 0.0535 | 187.8794 |
| 44 | 7 | 0.9114 | 0.9352 | 0.8930 | 0.8860 | 0.0453 | 4257 | 134 | 63855 | 0.1192 | 0.1160 | 161.2199 | 25.4166 | 186.6790 | 1.8779 | 772 | 411.1011 | 0.0481 | 188.7302 |

## Mean and sample standard deviation

| metric | mean | std |
| --- | --- | --- |
| validation_macro_f1 | 0.9112 | 0.0019 |
| test_accuracy | 0.9244 | 0.0095 |
| test_balanced_accuracy | 0.8810 | 0.0121 |
| test_macro_f1 | 0.8694 | 0.0164 |

## Runtime (seconds)

| seed | setup_seconds | model_setup_seconds | train_seconds | validation_seconds | training_loop_seconds | test_seconds | test_samples_per_second | checkpoint_seconds | seed_total_seconds |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 42 | 0.1322 | 0.1247 | 163.2205 | 25.8639 | 189.1055 | 1.9191 | 402.2748 | 0.0638 | 191.2235 |
| 43 | 0.1235 | 0.1193 | 160.3882 | 25.3229 | 185.7556 | 1.9437 | 397.1830 | 0.0535 | 187.8794 |
| 44 | 0.1192 | 0.1160 | 161.2199 | 25.4166 | 186.6790 | 1.8779 | 411.1011 | 0.0481 | 188.7302 |

## Runtime mean and sample standard deviation

| measurement | mean | std |
| --- | --- | --- |
| setup_seconds | 0.1250 | 0.0066 |
| model_setup_seconds | 0.1200 | 0.0044 |
| train_seconds | 161.6095 | 1.4558 |
| validation_seconds | 25.5345 | 0.2891 |
| training_loop_seconds | 187.1800 | 1.7302 |
| test_seconds | 1.9136 | 0.0332 |
| test_samples_per_second | 403.5196 | 7.0421 |
| checkpoint_seconds | 0.0551 | 0.0080 |
| seed_total_seconds | 189.2777 | 1.7380 |

## Runtime by training stage

| seed | stage | train_seconds | validation_seconds | epoch_seconds |
| --- | --- | --- | --- | --- |
| 42 | freeze_only | 163.2205 | 25.8639 | 189.0850 |
| 43 | freeze_only | 160.3882 | 25.3229 | 185.7117 |
| 44 | freeze_only | 161.2199 | 25.4166 | 186.6371 |

Three-seed elapsed time: 9.46 min. Notebook elapsed time before artifact export: 9.58 min.

Timing uses a monotonic wall clock and synchronizes CUDA at measurement boundaries. Training and validation include data loading and device transfers. Test time includes loading, transfers, forward passes and metric calculation; samples/second is end-to-end evaluation throughput, not model-only inference throughput. Model setup is part of seed setup and may include a first-run weight download. Training-loop time includes validation and best-state copies. Notebook elapsed time includes imports, splitting, plotting and any manual pauses, but excludes final artifact export and the earlier image preprocessing stage. Compare timings on the same hardware, without concurrent training; first-run warmup/download and caches can affect results.

## Per-class test metrics across seeds

| class | precision_mean | precision_std | recall_mean | recall_std | f1-score_mean | f1-score_std |
| --- | --- | --- | --- | --- | --- | --- |
| foam | 0.8863 | 0.0894 | 0.7857 | 0.0000 | 0.8315 | 0.0405 |
| hard | 0.9670 | 0.0069 | 0.9350 | 0.0106 | 0.9507 | 0.0060 |
| line | 0.9245 | 0.0193 | 0.9965 | 0.0061 | 0.9591 | 0.0132 |
| pellet | 0.6775 | 0.0362 | 0.8070 | 0.0402 | 0.7361 | 0.0303 |

## Pooled test confusion matrix

| true / predicted | hard | line | pellet | foam |
| --- | --- | --- | --- | --- |
| hard | 1610 | 19 | 88 | 5 |
| line | 1 | 281 | 0 | 0 |
| pellet | 40 | 0 | 184 | 4 |
| foam | 14 | 4 | 0 | 66 |

![Pooled test confusion matrix](outputs/confusion_matrix.png)

## Interpretation limits

Use validation macro-F1 to compare experimental combinations. Test metrics are descriptive and must not be used to tune or select combinations. These results cover three seeds on one fixed group-aware split; they do not establish statistical superiority.

Each run activates only its classified imbalance intervention. The no-weighting run is the shared control: unweighted loss, ordinary sampling, no augmentation. All weights are calculated from original training counts; validation/test images are neither duplicated nor transformed.

Sampling balances each class exactly to the original majority count by keeping originals and sampling additional minority instances with replacement, without creating image files. Augmentation retains originals and adds one specified deterministic view for each minority training image. These methods increase reads/optimizer steps per epoch; fixed-epoch results must be interpreted together with exposure and runtime.

Phase-2 results used weighted loss AND random flips and are not the clean control for these isolated experiments. Use the matching phase-3 No_weighting_alpha_0 notebook as the comparison baseline.
