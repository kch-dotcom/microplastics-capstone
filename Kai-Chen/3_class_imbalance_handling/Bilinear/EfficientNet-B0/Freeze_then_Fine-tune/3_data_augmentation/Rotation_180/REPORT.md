# Bilinear / EfficientNet-B0 / Freeze_then_Fine-tune / 3_data_augmentation / Rotation_180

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
  "completed_at": "2026-10-27T09:06:59.430231+00:00",
  "device": "cuda",
  "device_name": "NVIDIA GeForce RTX 5070 Ti Laptop GPU",
  "cuda_version": "13.0",
  "torch_threads": 24,
  "num_workers": 0,
  "all_seeds_seconds": 858.6837329000118,
  "notebook_compute_seconds": 865.9658938999928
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
| 42 | 2 | 0.9299 | 0.9585 | 0.9037 | 0.9173 | 0.0226 | 4257 | 134 | 63855 | 0.1137 | 0.1073 | 256.2626 | 30.0130 | 286.3364 | 2.2667 | 772 | 340.5835 | 0.0418 | 288.7684 |
| 43 | 2 | 0.9199 | 0.9404 | 0.9118 | 0.9030 | 0.0488 | 4257 | 134 | 63855 | 0.0956 | 0.0914 | 253.4918 | 29.2880 | 282.8474 | 2.2395 | 772 | 344.7243 | 0.0441 | 285.2424 |
| 44 | 3 | 0.9339 | 0.9585 | 0.9185 | 0.9270 | 0.0296 | 4257 | 134 | 63855 | 0.0981 | 0.0933 | 252.7688 | 29.4421 | 282.2808 | 2.2308 | 772 | 346.0652 | 0.0434 | 284.6619 |

## Mean and sample standard deviation

| metric | mean | std |
| --- | --- | --- |
| validation_macro_f1 | 0.9279 | 0.0072 |
| test_accuracy | 0.9525 | 0.0105 |
| test_balanced_accuracy | 0.9114 | 0.0074 |
| test_macro_f1 | 0.9158 | 0.0121 |

## Runtime (seconds)

| seed | setup_seconds | model_setup_seconds | train_seconds | validation_seconds | training_loop_seconds | test_seconds | test_samples_per_second | checkpoint_seconds | seed_total_seconds |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 42 | 0.1137 | 0.1073 | 256.2626 | 30.0130 | 286.3364 | 2.2667 | 340.5835 | 0.0418 | 288.7684 |
| 43 | 0.0956 | 0.0914 | 253.4918 | 29.2880 | 282.8474 | 2.2395 | 344.7243 | 0.0441 | 285.2424 |
| 44 | 0.0981 | 0.0933 | 252.7688 | 29.4421 | 282.2808 | 2.2308 | 346.0652 | 0.0434 | 284.6619 |

## Runtime mean and sample standard deviation

| measurement | mean | std |
| --- | --- | --- |
| setup_seconds | 0.1025 | 0.0098 |
| model_setup_seconds | 0.0973 | 0.0087 |
| train_seconds | 254.1744 | 1.8442 |
| validation_seconds | 29.5810 | 0.3819 |
| training_loop_seconds | 283.8215 | 2.1963 |
| test_seconds | 2.2457 | 0.0187 |
| test_samples_per_second | 343.7910 | 2.8576 |
| checkpoint_seconds | 0.0431 | 0.0012 |
| seed_total_seconds | 286.2242 | 2.2223 |

## Runtime by training stage

| seed | stage | train_seconds | validation_seconds | epoch_seconds |
| --- | --- | --- | --- | --- |
| 42 | classifier_head | 65.1335 | 10.2464 | 75.3801 |
| 42 | fine_tuning | 191.1290 | 19.7666 | 210.8961 |
| 43 | classifier_head | 61.4409 | 9.6256 | 71.0668 |
| 43 | fine_tuning | 192.0509 | 19.6624 | 211.7138 |
| 44 | classifier_head | 61.6347 | 9.7273 | 71.3622 |
| 44 | fine_tuning | 191.1341 | 19.7148 | 210.8495 |

Three-seed elapsed time: 14.31 min. Notebook elapsed time before artifact export: 14.43 min.

Timing uses a monotonic wall clock and synchronizes CUDA at measurement boundaries. Training and validation include data loading and device transfers. Test time includes loading, transfers, forward passes and metric calculation; samples/second is end-to-end evaluation throughput, not model-only inference throughput. Model setup is part of seed setup and may include a first-run weight download. Training-loop time includes validation and best-state copies. Notebook elapsed time includes imports, splitting, plotting and any manual pauses, but excludes final artifact export and the earlier image preprocessing stage. Compare timings on the same hardware, without concurrent training; first-run warmup/download and caches can affect results.

## Per-class test metrics across seeds

| class | precision_mean | precision_std | recall_mean | recall_std | f1-score_mean | f1-score_std |
| --- | --- | --- | --- | --- | --- | --- |
| foam | 0.9716 | 0.0246 | 0.8095 | 0.0206 | 0.8831 | 0.0197 |
| hard | 0.9741 | 0.0017 | 0.9623 | 0.0158 | 0.9681 | 0.0077 |
| line | 0.9792 | 0.0101 | 0.9965 | 0.0061 | 0.9877 | 0.0030 |
| pellet | 0.7795 | 0.0664 | 0.8772 | 0.0201 | 0.8242 | 0.0351 |

## Pooled test confusion matrix

| true / predicted | hard | line | pellet | foam |
| --- | --- | --- | --- | --- |
| hard | 1657 | 6 | 58 | 1 |
| line | 1 | 281 | 0 | 0 |
| pellet | 27 | 0 | 200 | 1 |
| foam | 16 | 0 | 0 | 68 |

![Pooled test confusion matrix](outputs/confusion_matrix.png)

## Interpretation limits

Use validation macro-F1 to compare experimental combinations. Test metrics are descriptive and must not be used to tune or select combinations. These results cover three seeds on one fixed group-aware split; they do not establish statistical superiority.

Each run activates only its classified imbalance intervention. The no-weighting run is the shared control: unweighted loss, ordinary sampling, no augmentation. All weights are calculated from original training counts; validation/test images are neither duplicated nor transformed.

Sampling balances each class exactly to the original majority count by keeping originals and sampling additional minority instances with replacement, without creating image files. Augmentation retains originals and adds one specified deterministic view for each minority training image. These methods increase reads/optimizer steps per epoch; fixed-epoch results must be interpreted together with exposure and runtime.

Phase-2 results used weighted loss AND random flips and are not the clean control for these isolated experiments. Use the matching phase-3 No_weighting_alpha_0 notebook as the comparison baseline.
