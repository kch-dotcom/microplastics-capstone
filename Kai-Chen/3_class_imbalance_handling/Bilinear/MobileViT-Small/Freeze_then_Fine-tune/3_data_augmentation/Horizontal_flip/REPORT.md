# Bilinear / MobileViT-Small / Freeze_then_Fine-tune / 3_data_augmentation / Horizontal_flip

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
  "method_variant": "Horizontal_flip",
  "oversampling": false,
  "augmentation": "Horizontal_flip",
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
  "completed_at": "2026-10-27T12:33:27.674187+00:00",
  "device": "cuda",
  "device_name": "NVIDIA GeForce RTX 5070 Ti Laptop GPU",
  "cuda_version": "13.0",
  "torch_threads": 24,
  "num_workers": 0,
  "all_seeds_seconds": 1116.8069198000012,
  "notebook_compute_seconds": 1125.9198123999813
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
| 42 | 13 | 0.9034 | 0.9249 | 0.9037 | 0.8616 | 0.0662 | 4257 | 134 | 63855 | 0.2866 | 0.2808 | 335.2758 | 36.0054 | 371.3736 | 2.7607 | 772 | 279.6391 | 0.0490 | 374.4793 |
| 43 | 12 | 0.8913 | 0.8795 | 0.8971 | 0.8231 | 0.1272 | 4257 | 134 | 63855 | 0.2142 | 0.2098 | 332.7076 | 35.4882 | 368.3098 | 2.7288 | 772 | 282.9124 | 0.0442 | 371.3048 |
| 44 | 15 | 0.9067 | 0.9326 | 0.9178 | 0.8781 | 0.0610 | 4257 | 134 | 63855 | 0.2238 | 0.2192 | 332.3200 | 35.4970 | 367.9592 | 2.7696 | 772 | 278.7443 | 0.0510 | 371.0106 |

## Mean and sample standard deviation

| metric | mean | std |
| --- | --- | --- |
| validation_macro_f1 | 0.9005 | 0.0081 |
| test_accuracy | 0.9123 | 0.0287 |
| test_balanced_accuracy | 0.9062 | 0.0106 |
| test_macro_f1 | 0.8543 | 0.0282 |

## Runtime (seconds)

| seed | setup_seconds | model_setup_seconds | train_seconds | validation_seconds | training_loop_seconds | test_seconds | test_samples_per_second | checkpoint_seconds | seed_total_seconds |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 42 | 0.2866 | 0.2808 | 335.2758 | 36.0054 | 371.3736 | 2.7607 | 279.6391 | 0.0490 | 374.4793 |
| 43 | 0.2142 | 0.2098 | 332.7076 | 35.4882 | 368.3098 | 2.7288 | 282.9124 | 0.0442 | 371.3048 |
| 44 | 0.2238 | 0.2192 | 332.3200 | 35.4970 | 367.9592 | 2.7696 | 278.7443 | 0.0510 | 371.0106 |

## Runtime mean and sample standard deviation

| measurement | mean | std |
| --- | --- | --- |
| setup_seconds | 0.2416 | 0.0393 |
| model_setup_seconds | 0.2366 | 0.0386 |
| train_seconds | 333.4345 | 1.6064 |
| validation_seconds | 35.6635 | 0.2961 |
| training_loop_seconds | 369.2142 | 1.8783 |
| test_seconds | 2.7530 | 0.0215 |
| test_samples_per_second | 280.4319 | 2.1942 |
| checkpoint_seconds | 0.0481 | 0.0035 |
| seed_total_seconds | 372.2649 | 1.9234 |

## Runtime by training stage

| seed | stage | train_seconds | validation_seconds | epoch_seconds |
| --- | --- | --- | --- | --- |
| 42 | classifier_head | 75.4704 | 11.8675 | 87.3381 |
| 42 | fine_tuning | 259.8055 | 24.1379 | 283.9439 |
| 43 | classifier_head | 74.7860 | 11.6136 | 86.3999 |
| 43 | fine_tuning | 257.9216 | 23.8745 | 281.7966 |
| 44 | classifier_head | 74.3694 | 11.6480 | 86.0177 |
| 44 | fine_tuning | 257.9506 | 23.8490 | 281.8001 |

Three-seed elapsed time: 18.61 min. Notebook elapsed time before artifact export: 18.77 min.

Timing uses a monotonic wall clock and synchronizes CUDA at measurement boundaries. Training and validation include data loading and device transfers. Test time includes loading, transfers, forward passes and metric calculation; samples/second is end-to-end evaluation throughput, not model-only inference throughput. Model setup is part of seed setup and may include a first-run weight download. Training-loop time includes validation and best-state copies. Notebook elapsed time includes imports, splitting, plotting and any manual pauses, but excludes final artifact export and the earlier image preprocessing stage. Compare timings on the same hardware, without concurrent training; first-run warmup/download and caches can affect results.

## Per-class test metrics across seeds

| class | precision_mean | precision_std | recall_mean | recall_std | f1-score_mean | f1-score_std |
| --- | --- | --- | --- | --- | --- | --- |
| foam | 0.7590 | 0.0295 | 0.8214 | 0.0000 | 0.7888 | 0.0158 |
| hard | 0.9887 | 0.0034 | 0.9042 | 0.0393 | 0.9442 | 0.0205 |
| line | 0.9434 | 0.0195 | 1.0000 | 0.0000 | 0.9708 | 0.0104 |
| pellet | 0.5957 | 0.0964 | 0.8991 | 0.0274 | 0.7133 | 0.0723 |

## Pooled test confusion matrix

| true / predicted | hard | line | pellet | foam |
| --- | --- | --- | --- | --- |
| hard | 1557 | 16 | 146 | 3 |
| line | 0 | 282 | 0 | 0 |
| pellet | 4 | 0 | 205 | 19 |
| foam | 14 | 1 | 0 | 69 |

![Pooled test confusion matrix](outputs/confusion_matrix.png)

## Interpretation limits

Use validation macro-F1 to compare experimental combinations. Test metrics are descriptive and must not be used to tune or select combinations. These results cover three seeds on one fixed group-aware split; they do not establish statistical superiority.

Each run activates only its classified imbalance intervention. The no-weighting run is the shared control: unweighted loss, ordinary sampling, no augmentation. All weights are calculated from original training counts; validation/test images are neither duplicated nor transformed.

Sampling balances each class exactly to the original majority count by keeping originals and sampling additional minority instances with replacement, without creating image files. Augmentation retains originals and adds one specified deterministic view for each minority training image. These methods increase reads/optimizer steps per epoch; fixed-epoch results must be interpreted together with exposure and runtime.

Phase-2 results used weighted loss AND random flips and are not the clean control for these isolated experiments. Use the matching phase-3 No_weighting_alpha_0 notebook as the comparison baseline.
