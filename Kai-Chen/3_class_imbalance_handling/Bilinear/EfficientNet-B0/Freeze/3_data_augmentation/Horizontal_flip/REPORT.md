# Bilinear / EfficientNet-B0 / Freeze / 3_data_augmentation / Horizontal_flip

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
  "completed_at": "2026-10-27T07:21:15.992237+00:00",
  "device": "cuda",
  "device_name": "NVIDIA GeForce RTX 5070 Ti Laptop GPU",
  "cuda_version": "13.0",
  "torch_threads": 24,
  "num_workers": 0,
  "all_seeds_seconds": 627.4685267000168,
  "notebook_compute_seconds": 644.9376533000031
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
| 42 | 2 | 0.9377 | 0.9573 | 0.9011 | 0.9199 | 0.0226 | 4257 | 134 | 63855 | 0.2333 | 0.1432 | 180.6992 | 28.5445 | 209.3056 | 2.0991 | 772 | 367.7723 | 0.0390 | 211.6848 |
| 43 | 2 | 0.9268 | 0.9404 | 0.9147 | 0.9036 | 0.0505 | 4257 | 134 | 63855 | 0.0893 | 0.0848 | 177.0171 | 28.1470 | 205.2186 | 2.1017 | 772 | 367.3170 | 0.0546 | 207.4724 |
| 44 | 3 | 0.9391 | 0.9534 | 0.9055 | 0.9163 | 0.0331 | 4257 | 134 | 63855 | 0.0942 | 0.0897 | 177.8706 | 28.1226 | 206.0674 | 2.0934 | 772 | 368.7761 | 0.0406 | 208.3033 |

## Mean and sample standard deviation

| metric | mean | std |
| --- | --- | --- |
| validation_macro_f1 | 0.9345 | 0.0068 |
| test_accuracy | 0.9503 | 0.0088 |
| test_balanced_accuracy | 0.9071 | 0.0069 |
| test_macro_f1 | 0.9132 | 0.0086 |

## Runtime (seconds)

| seed | setup_seconds | model_setup_seconds | train_seconds | validation_seconds | training_loop_seconds | test_seconds | test_samples_per_second | checkpoint_seconds | seed_total_seconds |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 42 | 0.2333 | 0.1432 | 180.6992 | 28.5445 | 209.3056 | 2.0991 | 367.7723 | 0.0390 | 211.6848 |
| 43 | 0.0893 | 0.0848 | 177.0171 | 28.1470 | 205.2186 | 2.1017 | 367.3170 | 0.0546 | 207.4724 |
| 44 | 0.0942 | 0.0897 | 177.8706 | 28.1226 | 206.0674 | 2.0934 | 368.7761 | 0.0406 | 208.3033 |

## Runtime mean and sample standard deviation

| measurement | mean | std |
| --- | --- | --- |
| setup_seconds | 0.1390 | 0.0818 |
| model_setup_seconds | 0.1059 | 0.0324 |
| train_seconds | 178.5290 | 1.9273 |
| validation_seconds | 28.2714 | 0.2369 |
| training_loop_seconds | 206.8639 | 2.1568 |
| test_seconds | 2.0981 | 0.0043 |
| test_samples_per_second | 367.9551 | 0.7465 |
| checkpoint_seconds | 0.0448 | 0.0086 |
| seed_total_seconds | 209.1535 | 2.2312 |

## Runtime by training stage

| seed | stage | train_seconds | validation_seconds | epoch_seconds |
| --- | --- | --- | --- | --- |
| 42 | freeze_only | 180.6992 | 28.5445 | 209.2444 |
| 43 | freeze_only | 177.0171 | 28.1470 | 205.1648 |
| 44 | freeze_only | 177.8706 | 28.1226 | 205.9939 |

Three-seed elapsed time: 10.46 min. Notebook elapsed time before artifact export: 10.75 min.

Timing uses a monotonic wall clock and synchronizes CUDA at measurement boundaries. Training and validation include data loading and device transfers. Test time includes loading, transfers, forward passes and metric calculation; samples/second is end-to-end evaluation throughput, not model-only inference throughput. Model setup is part of seed setup and may include a first-run weight download. Training-loop time includes validation and best-state copies. Notebook elapsed time includes imports, splitting, plotting and any manual pauses, but excludes final artifact export and the earlier image preprocessing stage. Compare timings on the same hardware, without concurrent training; first-run warmup/download and caches can affect results.

## Per-class test metrics across seeds

| class | precision_mean | precision_std | recall_mean | recall_std | f1-score_mean | f1-score_std |
| --- | --- | --- | --- | --- | --- | --- |
| foam | 0.9861 | 0.0241 | 0.7976 | 0.0206 | 0.8815 | 0.0027 |
| hard | 0.9724 | 0.0039 | 0.9605 | 0.0162 | 0.9664 | 0.0063 |
| line | 0.9791 | 0.0101 | 0.9929 | 0.0061 | 0.9859 | 0.0030 |
| pellet | 0.7711 | 0.0665 | 0.8772 | 0.0201 | 0.8191 | 0.0298 |

## Pooled test confusion matrix

| true / predicted | hard | line | pellet | foam |
| --- | --- | --- | --- | --- |
| hard | 1654 | 6 | 61 | 1 |
| line | 2 | 280 | 0 | 0 |
| pellet | 28 | 0 | 200 | 0 |
| foam | 17 | 0 | 0 | 67 |

![Pooled test confusion matrix](outputs/confusion_matrix.png)

## Interpretation limits

Use validation macro-F1 to compare experimental combinations. Test metrics are descriptive and must not be used to tune or select combinations. These results cover three seeds on one fixed group-aware split; they do not establish statistical superiority.

Each run activates only its classified imbalance intervention. The no-weighting run is the shared control: unweighted loss, ordinary sampling, no augmentation. All weights are calculated from original training counts; validation/test images are neither duplicated nor transformed.

Sampling balances each class exactly to the original majority count by keeping originals and sampling additional minority instances with replacement, without creating image files. Augmentation retains originals and adds one specified deterministic view for each minority training image. These methods increase reads/optimizer steps per epoch; fixed-epoch results must be interpreted together with exposure and runtime.

Phase-2 results used weighted loss AND random flips and are not the clean control for these isolated experiments. Use the matching phase-3 No_weighting_alpha_0 notebook as the comparison baseline.
