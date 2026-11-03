# Bilinear / MobileViT-Small / Freeze_then_Fine-tune / 1_class_weighting / No_weighting_alpha_0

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
  "method_family": "1_class_weighting",
  "method_variant": "No_weighting_alpha_0",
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
  "completed_at": "2026-10-27T10:05:40.940121+00:00",
  "device": "cuda",
  "device_name": "NVIDIA GeForce RTX 5070 Ti Laptop GPU",
  "cuda_version": "13.0",
  "torch_threads": 24,
  "num_workers": 0,
  "all_seeds_seconds": 905.7995042999974,
  "notebook_compute_seconds": 914.1140650000016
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
| line | 477 |
| pellet | 317 |
| foam | 114 |

## Per-seed results

| seed | best_epoch | validation_macro_f1 | test_accuracy | test_balanced_accuracy | test_macro_f1 | hard_to_pellet_rate | train_reads_per_epoch | train_batches_per_epoch | total_train_reads | setup_seconds | model_setup_seconds | train_seconds | validation_seconds | training_loop_seconds | test_seconds | test_samples | test_samples_per_second | checkpoint_seconds | seed_total_seconds |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 42 | 7 | 0.9119 | 0.9508 | 0.8847 | 0.8635 | 0.0174 | 3349 | 105 | 50235 | 0.3615 | 0.3559 | 263.4096 | 36.2211 | 299.7680 | 2.7502 | 772 | 280.7056 | 0.0634 | 302.9575 |
| 43 | 13 | 0.8972 | 0.9443 | 0.9018 | 0.8759 | 0.0453 | 3349 | 105 | 50235 | 0.2122 | 0.2077 | 262.2823 | 35.8250 | 298.2288 | 2.7212 | 772 | 283.6944 | 0.0436 | 301.2145 |
| 44 | 13 | 0.9180 | 0.9262 | 0.9070 | 0.8620 | 0.0679 | 3349 | 105 | 50235 | 0.2229 | 0.2187 | 262.4670 | 36.0144 | 298.6061 | 2.7295 | 772 | 282.8315 | 0.0430 | 301.6162 |

## Mean and sample standard deviation

| metric | mean | std |
| --- | --- | --- |
| validation_macro_f1 | 0.9090 | 0.0107 |
| test_accuracy | 0.9404 | 0.0128 |
| test_balanced_accuracy | 0.8978 | 0.0117 |
| test_macro_f1 | 0.8671 | 0.0076 |

## Runtime (seconds)

| seed | setup_seconds | model_setup_seconds | train_seconds | validation_seconds | training_loop_seconds | test_seconds | test_samples_per_second | checkpoint_seconds | seed_total_seconds |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 42 | 0.3615 | 0.3559 | 263.4096 | 36.2211 | 299.7680 | 2.7502 | 280.7056 | 0.0634 | 302.9575 |
| 43 | 0.2122 | 0.2077 | 262.2823 | 35.8250 | 298.2288 | 2.7212 | 283.6944 | 0.0436 | 301.2145 |
| 44 | 0.2229 | 0.2187 | 262.4670 | 36.0144 | 298.6061 | 2.7295 | 282.8315 | 0.0430 | 301.6162 |

## Runtime mean and sample standard deviation

| measurement | mean | std |
| --- | --- | --- |
| setup_seconds | 0.2655 | 0.0833 |
| model_setup_seconds | 0.2608 | 0.0826 |
| train_seconds | 262.7196 | 0.6046 |
| validation_seconds | 36.0202 | 0.1981 |
| training_loop_seconds | 298.8677 | 0.8023 |
| test_seconds | 2.7337 | 0.0149 |
| test_samples_per_second | 282.4105 | 1.5383 |
| checkpoint_seconds | 0.0500 | 0.0116 |
| seed_total_seconds | 301.9294 | 0.9127 |

## Runtime by training stage

| seed | stage | train_seconds | validation_seconds | epoch_seconds |
| --- | --- | --- | --- | --- |
| 42 | classifier_head | 60.7232 | 12.1722 | 72.8956 |
| 42 | fine_tuning | 202.6864 | 24.0489 | 226.7358 |
| 43 | classifier_head | 58.8077 | 11.7330 | 70.5410 |
| 43 | fine_tuning | 203.4746 | 24.0920 | 227.5671 |
| 44 | classifier_head | 59.1849 | 11.9854 | 71.1706 |
| 44 | fine_tuning | 203.2821 | 24.0291 | 227.3117 |

Three-seed elapsed time: 15.10 min. Notebook elapsed time before artifact export: 15.24 min.

Timing uses a monotonic wall clock and synchronizes CUDA at measurement boundaries. Training and validation include data loading and device transfers. Test time includes loading, transfers, forward passes and metric calculation; samples/second is end-to-end evaluation throughput, not model-only inference throughput. Model setup is part of seed setup and may include a first-run weight download. Training-loop time includes validation and best-state copies. Notebook elapsed time includes imports, splitting, plotting and any manual pauses, but excludes final artifact export and the earlier image preprocessing stage. Compare timings on the same hardware, without concurrent training; first-run warmup/download and caches can affect results.

## Per-class test metrics across seeds

| class | precision_mean | precision_std | recall_mean | recall_std | f1-score_mean | f1-score_std |
| --- | --- | --- | --- | --- | --- | --- |
| foam | 0.6918 | 0.0796 | 0.7857 | 0.0357 | 0.7350 | 0.0601 |
| hard | 0.9880 | 0.0025 | 0.9495 | 0.0228 | 0.9682 | 0.0107 |
| line | 0.9592 | 0.0199 | 0.9965 | 0.0061 | 0.9775 | 0.0130 |
| pellet | 0.7355 | 0.1195 | 0.8596 | 0.0274 | 0.7879 | 0.0567 |

## Pooled test confusion matrix

| true / predicted | hard | line | pellet | foam |
| --- | --- | --- | --- | --- |
| hard | 1635 | 9 | 75 | 3 |
| line | 0 | 281 | 0 | 1 |
| pellet | 6 | 0 | 196 | 26 |
| foam | 14 | 3 | 1 | 66 |

![Pooled test confusion matrix](outputs/confusion_matrix.png)

## Interpretation limits

Use validation macro-F1 to compare experimental combinations. Test metrics are descriptive and must not be used to tune or select combinations. These results cover three seeds on one fixed group-aware split; they do not establish statistical superiority.

Each run activates only its classified imbalance intervention. The no-weighting run is the shared control: unweighted loss, ordinary sampling, no augmentation. All weights are calculated from original training counts; validation/test images are neither duplicated nor transformed.

Sampling balances each class exactly to the original majority count by keeping originals and sampling additional minority instances with replacement, without creating image files. Augmentation retains originals and adds one specified deterministic view for each minority training image. These methods increase reads/optimizer steps per epoch; fixed-epoch results must be interpreted together with exposure and runtime.

Phase-2 results used weighted loss AND random flips and are not the clean control for these isolated experiments. Use the matching phase-3 No_weighting_alpha_0 notebook as the comparison baseline.
