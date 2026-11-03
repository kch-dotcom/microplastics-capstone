# Bilinear / ResNet-18 / Freeze / 3_data_augmentation / Rotation_180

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
  "completed_at": "2026-10-27T05:20:52.081413+00:00",
  "device": "cuda",
  "device_name": "NVIDIA GeForce RTX 5070 Ti Laptop GPU",
  "cuda_version": "13.0",
  "torch_threads": 24,
  "num_workers": 0,
  "all_seeds_seconds": 566.0230920999893,
  "notebook_compute_seconds": 573.2289499999897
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
| 42 | 4 | 0.9023 | 0.9301 | 0.8891 | 0.8843 | 0.0505 | 4257 | 134 | 63855 | 0.1628 | 0.1569 | 162.8989 | 25.4733 | 188.4054 | 1.8570 | 772 | 415.7154 | 0.0578 | 190.4860 |
| 43 | 10 | 0.9103 | 0.9288 | 0.8708 | 0.8633 | 0.0418 | 4257 | 134 | 63855 | 0.1242 | 0.1201 | 159.9972 | 25.2162 | 185.2383 | 1.8968 | 772 | 406.9947 | 0.0672 | 187.3354 |
| 44 | 9 | 0.9133 | 0.9391 | 0.8971 | 0.8933 | 0.0436 | 4257 | 134 | 63855 | 0.1268 | 0.1234 | 160.4486 | 25.6145 | 186.1069 | 1.9065 | 772 | 404.9403 | 0.0529 | 188.1972 |

## Mean and sample standard deviation

| metric | mean | std |
| --- | --- | --- |
| validation_macro_f1 | 0.9086 | 0.0057 |
| test_accuracy | 0.9326 | 0.0056 |
| test_balanced_accuracy | 0.8857 | 0.0135 |
| test_macro_f1 | 0.8803 | 0.0154 |

## Runtime (seconds)

| seed | setup_seconds | model_setup_seconds | train_seconds | validation_seconds | training_loop_seconds | test_seconds | test_samples_per_second | checkpoint_seconds | seed_total_seconds |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 42 | 0.1628 | 0.1569 | 162.8989 | 25.4733 | 188.4054 | 1.8570 | 415.7154 | 0.0578 | 190.4860 |
| 43 | 0.1242 | 0.1201 | 159.9972 | 25.2162 | 185.2383 | 1.8968 | 406.9947 | 0.0672 | 187.3354 |
| 44 | 0.1268 | 0.1234 | 160.4486 | 25.6145 | 186.1069 | 1.9065 | 404.9403 | 0.0529 | 188.1972 |

## Runtime mean and sample standard deviation

| measurement | mean | std |
| --- | --- | --- |
| setup_seconds | 0.1379 | 0.0215 |
| model_setup_seconds | 0.1334 | 0.0204 |
| train_seconds | 161.1149 | 1.5614 |
| validation_seconds | 25.4346 | 0.2019 |
| training_loop_seconds | 186.5835 | 1.6365 |
| test_seconds | 1.8868 | 0.0262 |
| test_samples_per_second | 409.2168 | 5.7210 |
| checkpoint_seconds | 0.0593 | 0.0073 |
| seed_total_seconds | 188.6729 | 1.6283 |

## Runtime by training stage

| seed | stage | train_seconds | validation_seconds | epoch_seconds |
| --- | --- | --- | --- | --- |
| 42 | freeze_only | 162.8989 | 25.4733 | 188.3728 |
| 43 | freeze_only | 159.9972 | 25.2162 | 185.2140 |
| 44 | freeze_only | 160.4486 | 25.6145 | 186.0636 |

Three-seed elapsed time: 9.43 min. Notebook elapsed time before artifact export: 9.55 min.

Timing uses a monotonic wall clock and synchronizes CUDA at measurement boundaries. Training and validation include data loading and device transfers. Test time includes loading, transfers, forward passes and metric calculation; samples/second is end-to-end evaluation throughput, not model-only inference throughput. Model setup is part of seed setup and may include a first-run weight download. Training-loop time includes validation and best-state copies. Notebook elapsed time includes imports, splitting, plotting and any manual pauses, but excludes final artifact export and the earlier image preprocessing stage. Compare timings on the same hardware, without concurrent training; first-run warmup/download and caches can affect results.

## Per-class test metrics across seeds

| class | precision_mean | precision_std | recall_mean | recall_std | f1-score_mean | f1-score_std |
| --- | --- | --- | --- | --- | --- | --- |
| foam | 0.8899 | 0.0858 | 0.8095 | 0.0206 | 0.8459 | 0.0338 |
| hard | 0.9657 | 0.0054 | 0.9472 | 0.0070 | 0.9563 | 0.0037 |
| line | 0.9625 | 0.0207 | 0.9965 | 0.0061 | 0.9792 | 0.0136 |
| pellet | 0.6977 | 0.0131 | 0.7895 | 0.0696 | 0.7398 | 0.0334 |

## Pooled test confusion matrix

| true / predicted | hard | line | pellet | foam |
| --- | --- | --- | --- | --- |
| hard | 1631 | 10 | 78 | 3 |
| line | 1 | 281 | 0 | 0 |
| pellet | 42 | 0 | 180 | 6 |
| foam | 15 | 1 | 0 | 68 |

![Pooled test confusion matrix](outputs/confusion_matrix.png)

## Interpretation limits

Use validation macro-F1 to compare experimental combinations. Test metrics are descriptive and must not be used to tune or select combinations. These results cover three seeds on one fixed group-aware split; they do not establish statistical superiority.

Each run activates only its classified imbalance intervention. The no-weighting run is the shared control: unweighted loss, ordinary sampling, no augmentation. All weights are calculated from original training counts; validation/test images are neither duplicated nor transformed.

Sampling balances each class exactly to the original majority count by keeping originals and sampling additional minority instances with replacement, without creating image files. Augmentation retains originals and adds one specified deterministic view for each minority training image. These methods increase reads/optimizer steps per epoch; fixed-epoch results must be interpreted together with exposure and runtime.

Phase-2 results used weighted loss AND random flips and are not the clean control for these isolated experiments. Use the matching phase-3 No_weighting_alpha_0 notebook as the comparison baseline.
