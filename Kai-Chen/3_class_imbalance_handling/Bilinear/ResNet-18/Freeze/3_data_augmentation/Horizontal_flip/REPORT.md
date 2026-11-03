# Bilinear / ResNet-18 / Freeze / 3_data_augmentation / Horizontal_flip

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
  "completed_at": "2026-10-27T05:40:08.018301+00:00",
  "device": "cuda",
  "device_name": "NVIDIA GeForce RTX 5070 Ti Laptop GPU",
  "cuda_version": "13.0",
  "torch_threads": 24,
  "num_workers": 0,
  "all_seeds_seconds": 566.8940021999879,
  "notebook_compute_seconds": 574.7051678000134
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
| 42 | 2 | 0.9007 | 0.9210 | 0.8547 | 0.8627 | 0.0436 | 4257 | 134 | 63855 | 0.1399 | 0.1351 | 163.5546 | 25.6561 | 189.2341 | 1.8961 | 772 | 407.1427 | 0.0542 | 191.3302 |
| 43 | 3 | 0.9079 | 0.9262 | 0.8706 | 0.8732 | 0.0401 | 4257 | 134 | 63855 | 0.1250 | 0.1208 | 160.0054 | 25.3832 | 185.4193 | 1.8897 | 772 | 408.5228 | 0.0674 | 187.5040 |
| 44 | 4 | 0.9026 | 0.9223 | 0.8722 | 0.8645 | 0.0505 | 4257 | 134 | 63855 | 0.1335 | 0.1298 | 160.5707 | 25.3625 | 185.9792 | 1.8886 | 772 | 408.7702 | 0.0518 | 188.0557 |

## Mean and sample standard deviation

| metric | mean | std |
| --- | --- | --- |
| validation_macro_f1 | 0.9037 | 0.0038 |
| test_accuracy | 0.9231 | 0.0027 |
| test_balanced_accuracy | 0.8658 | 0.0097 |
| test_macro_f1 | 0.8668 | 0.0056 |

## Runtime (seconds)

| seed | setup_seconds | model_setup_seconds | train_seconds | validation_seconds | training_loop_seconds | test_seconds | test_samples_per_second | checkpoint_seconds | seed_total_seconds |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 42 | 0.1399 | 0.1351 | 163.5546 | 25.6561 | 189.2341 | 1.8961 | 407.1427 | 0.0542 | 191.3302 |
| 43 | 0.1250 | 0.1208 | 160.0054 | 25.3832 | 185.4193 | 1.8897 | 408.5228 | 0.0674 | 187.5040 |
| 44 | 0.1335 | 0.1298 | 160.5707 | 25.3625 | 185.9792 | 1.8886 | 408.7702 | 0.0518 | 188.0557 |

## Runtime mean and sample standard deviation

| measurement | mean | std |
| --- | --- | --- |
| setup_seconds | 0.1328 | 0.0074 |
| model_setup_seconds | 0.1286 | 0.0072 |
| train_seconds | 161.3769 | 1.9070 |
| validation_seconds | 25.4673 | 0.1639 |
| training_loop_seconds | 186.8775 | 2.0600 |
| test_seconds | 1.8915 | 0.0041 |
| test_samples_per_second | 408.1452 | 0.8770 |
| checkpoint_seconds | 0.0578 | 0.0084 |
| seed_total_seconds | 188.9633 | 2.0683 |

## Runtime by training stage

| seed | stage | train_seconds | validation_seconds | epoch_seconds |
| --- | --- | --- | --- | --- |
| 42 | freeze_only | 163.5546 | 25.6561 | 189.2113 |
| 43 | freeze_only | 160.0054 | 25.3832 | 185.3892 |
| 44 | freeze_only | 160.5707 | 25.3625 | 185.9338 |

Three-seed elapsed time: 9.45 min. Notebook elapsed time before artifact export: 9.58 min.

Timing uses a monotonic wall clock and synchronizes CUDA at measurement boundaries. Training and validation include data loading and device transfers. Test time includes loading, transfers, forward passes and metric calculation; samples/second is end-to-end evaluation throughput, not model-only inference throughput. Model setup is part of seed setup and may include a first-run weight download. Training-loop time includes validation and best-state copies. Notebook elapsed time includes imports, splitting, plotting and any manual pauses, but excludes final artifact export and the earlier image preprocessing stage. Compare timings on the same hardware, without concurrent training; first-run warmup/download and caches can affect results.

## Per-class test metrics across seeds

| class | precision_mean | precision_std | recall_mean | recall_std | f1-score_mean | f1-score_std |
| --- | --- | --- | --- | --- | --- | --- |
| foam | 0.9182 | 0.0373 | 0.7857 | 0.0357 | 0.8460 | 0.0196 |
| hard | 0.9575 | 0.0043 | 0.9425 | 0.0052 | 0.9500 | 0.0018 |
| line | 0.9239 | 0.0105 | 0.9894 | 0.0000 | 0.9555 | 0.0056 |
| pellet | 0.6890 | 0.0175 | 0.7456 | 0.0274 | 0.7157 | 0.0033 |

## Pooled test confusion matrix

| true / predicted | hard | line | pellet | foam |
| --- | --- | --- | --- | --- |
| hard | 1623 | 19 | 77 | 3 |
| line | 3 | 279 | 0 | 0 |
| pellet | 55 | 0 | 170 | 3 |
| foam | 14 | 4 | 0 | 66 |

![Pooled test confusion matrix](outputs/confusion_matrix.png)

## Interpretation limits

Use validation macro-F1 to compare experimental combinations. Test metrics are descriptive and must not be used to tune or select combinations. These results cover three seeds on one fixed group-aware split; they do not establish statistical superiority.

Each run activates only its classified imbalance intervention. The no-weighting run is the shared control: unweighted loss, ordinary sampling, no augmentation. All weights are calculated from original training counts; validation/test images are neither duplicated nor transformed.

Sampling balances each class exactly to the original majority count by keeping originals and sampling additional minority instances with replacement, without creating image files. Augmentation retains originals and adds one specified deterministic view for each minority training image. These methods increase reads/optimizer steps per epoch; fixed-epoch results must be interpreted together with exposure and runtime.

Phase-2 results used weighted loss AND random flips and are not the clean control for these isolated experiments. Use the matching phase-3 No_weighting_alpha_0 notebook as the comparison baseline.
