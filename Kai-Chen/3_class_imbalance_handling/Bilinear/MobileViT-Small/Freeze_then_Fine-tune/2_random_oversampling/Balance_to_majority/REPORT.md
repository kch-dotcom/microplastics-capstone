# Bilinear / MobileViT-Small / Freeze_then_Fine-tune / 2_random_oversampling / Balance_to_majority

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
  "method_family": "2_random_oversampling",
  "method_variant": "Balance_to_majority",
  "oversampling": true,
  "augmentation": null,
  "minority_classes": [
    "line",
    "pellet",
    "foam"
  ],
  "sampling": "exact balance to original majority count",
  "expected_training_reads_per_epoch": {
    "hard": 2441,
    "line": 2441,
    "pellet": 2441,
    "foam": 2441
  },
  "fixed_split_reference": "E:\\Microplastics-capstone\\2_method_exploration\\Bilinear\\MobileViT-Small\\Freeze_then_Fine-tune\\outputs\\split_manifest.csv",
  "fixed_split_sha256": "c70f8c9b1a659c22bf9e636cd079ead99a1bbd37512356f7a3badfd33e1a5d86",
  "optimizer": "Adam",
  "checkpoint_selection": "validation macro-F1; earliest epoch breaks ties",
  "frozen_backbone_statistics": "fixed (eval mode)",
  "normalization": "identity",
  "augmentation_policy": "none",
  "split": "group-aware approximately 70/15/15; fixed split seeds 42 and 43",
  "python": "3.12.14",
  "torch": "2.14.0+cu130",
  "completed_at": "2026-10-27T11:18:09.099106+00:00",
  "device": "cuda",
  "device_name": "NVIDIA GeForce RTX 5070 Ti Laptop GPU",
  "cuda_version": "13.0",
  "torch_threads": 24,
  "num_workers": 0,
  "all_seeds_seconds": 2445.796416899975,
  "notebook_compute_seconds": 2464.520092299994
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
| line | 2441 |
| pellet | 2441 |
| foam | 2441 |

## Per-seed results

| seed | best_epoch | validation_macro_f1 | test_accuracy | test_balanced_accuracy | test_macro_f1 | hard_to_pellet_rate | train_reads_per_epoch | train_batches_per_epoch | total_train_reads | setup_seconds | model_setup_seconds | train_seconds | validation_seconds | training_loop_seconds | test_seconds | test_samples | test_samples_per_second | checkpoint_seconds | seed_total_seconds |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 42 | 9 | 0.9027 | 0.9028 | 0.8964 | 0.8442 | 0.1028 | 9764 | 306 | 146460 | 0.3948 | 0.3390 | 778.7585 | 36.1798 | 815.0682 | 2.7937 | 772 | 276.3340 | 0.0606 | 818.3264 |
| 43 | 6 | 0.9408 | 0.9184 | 0.9300 | 0.8809 | 0.0906 | 9764 | 306 | 146460 | 0.2258 | 0.2192 | 775.5432 | 36.3978 | 812.0382 | 2.7885 | 772 | 276.8496 | 0.0513 | 815.1146 |
| 44 | 8 | 0.9333 | 0.9093 | 0.9071 | 0.8500 | 0.0941 | 9764 | 306 | 146460 | 0.1992 | 0.1935 | 773.3201 | 35.8817 | 809.3194 | 2.7683 | 772 | 278.8712 | 0.0482 | 812.3437 |

## Mean and sample standard deviation

| metric | mean | std |
| --- | --- | --- |
| validation_macro_f1 | 0.9256 | 0.0202 |
| test_accuracy | 0.9102 | 0.0078 |
| test_balanced_accuracy | 0.9112 | 0.0172 |
| test_macro_f1 | 0.8583 | 0.0197 |

## Runtime (seconds)

| seed | setup_seconds | model_setup_seconds | train_seconds | validation_seconds | training_loop_seconds | test_seconds | test_samples_per_second | checkpoint_seconds | seed_total_seconds |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 42 | 0.3948 | 0.3390 | 778.7585 | 36.1798 | 815.0682 | 2.7937 | 276.3340 | 0.0606 | 818.3264 |
| 43 | 0.2258 | 0.2192 | 775.5432 | 36.3978 | 812.0382 | 2.7885 | 276.8496 | 0.0513 | 815.1146 |
| 44 | 0.1992 | 0.1935 | 773.3201 | 35.8817 | 809.3194 | 2.7683 | 278.8712 | 0.0482 | 812.3437 |

## Runtime mean and sample standard deviation

| measurement | mean | std |
| --- | --- | --- |
| setup_seconds | 0.2732 | 0.1061 |
| model_setup_seconds | 0.2506 | 0.0776 |
| train_seconds | 775.8740 | 2.7343 |
| validation_seconds | 36.1531 | 0.2591 |
| training_loop_seconds | 812.1420 | 2.8758 |
| test_seconds | 2.7835 | 0.0134 |
| test_samples_per_second | 277.3516 | 1.3410 |
| checkpoint_seconds | 0.0534 | 0.0065 |
| seed_total_seconds | 815.2615 | 2.9941 |

## Runtime by training stage

| seed | stage | train_seconds | validation_seconds | epoch_seconds |
| --- | --- | --- | --- | --- |
| 42 | classifier_head | 174.4046 | 11.7504 | 186.1552 |
| 42 | fine_tuning | 604.3540 | 24.4294 | 628.7837 |
| 43 | classifier_head | 172.3903 | 11.5641 | 183.9546 |
| 43 | fine_tuning | 603.1529 | 24.8338 | 627.9870 |
| 44 | classifier_head | 171.8353 | 11.6528 | 183.4882 |
| 44 | fine_tuning | 601.4848 | 24.2289 | 625.7141 |

Three-seed elapsed time: 40.76 min. Notebook elapsed time before artifact export: 41.08 min.

Timing uses a monotonic wall clock and synchronizes CUDA at measurement boundaries. Training and validation include data loading and device transfers. Test time includes loading, transfers, forward passes and metric calculation; samples/second is end-to-end evaluation throughput, not model-only inference throughput. Model setup is part of seed setup and may include a first-run weight download. Training-loop time includes validation and best-state copies. Notebook elapsed time includes imports, splitting, plotting and any manual pauses, but excludes final artifact export and the earlier image preprocessing stage. Compare timings on the same hardware, without concurrent training; first-run warmup/download and caches can affect results.

## Per-class test metrics across seeds

| class | precision_mean | precision_std | recall_mean | recall_std | f1-score_mean | f1-score_std |
| --- | --- | --- | --- | --- | --- | --- |
| foam | 0.8055 | 0.0755 | 0.8214 | 0.0357 | 0.8127 | 0.0521 |
| hard | 0.9910 | 0.0011 | 0.8978 | 0.0053 | 0.9421 | 0.0033 |
| line | 0.9625 | 0.0057 | 1.0000 | 0.0000 | 0.9809 | 0.0030 |
| pellet | 0.5600 | 0.0246 | 0.9254 | 0.0304 | 0.6977 | 0.0268 |

## Pooled test confusion matrix

| true / predicted | hard | line | pellet | foam |
| --- | --- | --- | --- | --- |
| hard | 1546 | 10 | 165 | 1 |
| line | 0 | 282 | 0 | 0 |
| pellet | 1 | 0 | 211 | 16 |
| foam | 13 | 1 | 1 | 69 |

![Pooled test confusion matrix](outputs/confusion_matrix.png)

## Interpretation limits

Use validation macro-F1 to compare experimental combinations. Test metrics are descriptive and must not be used to tune or select combinations. These results cover three seeds on one fixed group-aware split; they do not establish statistical superiority.

Each run activates only its classified imbalance intervention. The no-weighting run is the shared control: unweighted loss, ordinary sampling, no augmentation. All weights are calculated from original training counts; validation/test images are neither duplicated nor transformed.

Sampling balances each class exactly to the original majority count by keeping originals and sampling additional minority instances with replacement, without creating image files. Augmentation retains originals and adds one specified deterministic view for each minority training image. These methods increase reads/optimizer steps per epoch; fixed-epoch results must be interpreted together with exposure and runtime.

Phase-2 results used weighted loss AND random flips and are not the clean control for these isolated experiments. Use the matching phase-3 No_weighting_alpha_0 notebook as the comparison baseline.
