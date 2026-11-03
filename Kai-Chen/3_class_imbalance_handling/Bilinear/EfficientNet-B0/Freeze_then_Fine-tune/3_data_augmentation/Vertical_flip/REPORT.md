# Bilinear / EfficientNet-B0 / Freeze_then_Fine-tune / 3_data_augmentation / Vertical_flip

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
  "completed_at": "2026-10-27T09:50:23.612160+00:00",
  "device": "cuda",
  "device_name": "NVIDIA GeForce RTX 5070 Ti Laptop GPU",
  "cuda_version": "13.0",
  "torch_threads": 24,
  "num_workers": 0,
  "all_seeds_seconds": 853.9726882999821,
  "notebook_compute_seconds": 861.8157426999824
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
| 42 | 2 | 0.9347 | 0.9611 | 0.9074 | 0.9251 | 0.0226 | 4257 | 134 | 63855 | 0.0981 | 0.0928 | 255.2813 | 29.7592 | 285.0996 | 2.3001 | 772 | 335.6357 | 0.0454 | 287.5527 |
| 43 | 3 | 0.9258 | 0.9482 | 0.9116 | 0.9059 | 0.0383 | 4257 | 134 | 63855 | 0.0892 | 0.0847 | 251.7169 | 29.1803 | 280.9647 | 2.2323 | 772 | 345.8386 | 0.0419 | 283.3366 |
| 44 | 3 | 0.9388 | 0.9560 | 0.9148 | 0.9235 | 0.0314 | 4257 | 134 | 63855 | 0.0907 | 0.0871 | 251.1852 | 29.4279 | 280.6887 | 2.2406 | 772 | 344.5581 | 0.0436 | 283.0722 |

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
| 42 | 0.0981 | 0.0928 | 255.2813 | 29.7592 | 285.0996 | 2.3001 | 335.6357 | 0.0454 | 287.5527 |
| 43 | 0.0892 | 0.0847 | 251.7169 | 29.1803 | 280.9647 | 2.2323 | 345.8386 | 0.0419 | 283.3366 |
| 44 | 0.0907 | 0.0871 | 251.1852 | 29.4279 | 280.6887 | 2.2406 | 344.5581 | 0.0436 | 283.0722 |

## Runtime mean and sample standard deviation

| measurement | mean | std |
| --- | --- | --- |
| setup_seconds | 0.0927 | 0.0048 |
| model_setup_seconds | 0.0882 | 0.0041 |
| train_seconds | 252.7278 | 2.2273 |
| validation_seconds | 29.4558 | 0.2905 |
| training_loop_seconds | 282.2510 | 2.4708 |
| test_seconds | 2.2576 | 0.0370 |
| test_samples_per_second | 342.0108 | 5.5580 |
| checkpoint_seconds | 0.0437 | 0.0018 |
| seed_total_seconds | 284.6538 | 2.5139 |

## Runtime by training stage

| seed | stage | train_seconds | validation_seconds | epoch_seconds |
| --- | --- | --- | --- | --- |
| 42 | classifier_head | 64.4386 | 10.0939 | 74.5326 |
| 42 | fine_tuning | 190.8428 | 19.6654 | 210.5086 |
| 43 | classifier_head | 61.2887 | 9.6335 | 70.9224 |
| 43 | fine_tuning | 190.4282 | 19.5468 | 209.9755 |
| 44 | classifier_head | 60.9793 | 9.7827 | 70.7622 |
| 44 | fine_tuning | 190.2058 | 19.6453 | 209.8515 |

Three-seed elapsed time: 14.23 min. Notebook elapsed time before artifact export: 14.36 min.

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
