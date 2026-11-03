# Bilinear / EfficientNet-B0 / Freeze_then_Fine-tune / 2_random_oversampling / Balance_to_majority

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
  "completed_at": "2026-10-27T08:37:59.748311+00:00",
  "device": "cuda",
  "device_name": "NVIDIA GeForce RTX 5070 Ti Laptop GPU",
  "cuda_version": "13.0",
  "torch_threads": 24,
  "num_workers": 0,
  "all_seeds_seconds": 1856.7686147000059,
  "notebook_compute_seconds": 1865.147046099999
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
| 42 | 7 | 0.9053 | 0.9210 | 0.8967 | 0.8535 | 0.0749 | 9764 | 306 | 146460 | 0.1112 | 0.1044 | 590.0941 | 29.5356 | 619.7169 | 2.3113 | 772 | 334.0180 | 0.0424 | 622.1899 |
| 43 | 12 | 0.9031 | 0.9197 | 0.8998 | 0.8597 | 0.0784 | 9764 | 306 | 146460 | 0.1093 | 0.1032 | 585.3839 | 29.3637 | 614.8373 | 2.2957 | 772 | 336.2833 | 0.0435 | 617.2987 |
| 44 | 6 | 0.9033 | 0.9275 | 0.9046 | 0.8644 | 0.0645 | 9764 | 306 | 146460 | 0.1050 | 0.1000 | 585.3523 | 29.4474 | 614.8573 | 2.2310 | 772 | 346.0308 | 0.0573 | 617.2695 |

## Mean and sample standard deviation

| metric | mean | std |
| --- | --- | --- |
| validation_macro_f1 | 0.9039 | 0.0012 |
| test_accuracy | 0.9227 | 0.0042 |
| test_balanced_accuracy | 0.9004 | 0.0040 |
| test_macro_f1 | 0.8592 | 0.0054 |

## Runtime (seconds)

| seed | setup_seconds | model_setup_seconds | train_seconds | validation_seconds | training_loop_seconds | test_seconds | test_samples_per_second | checkpoint_seconds | seed_total_seconds |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 42 | 0.1112 | 0.1044 | 590.0941 | 29.5356 | 619.7169 | 2.3113 | 334.0180 | 0.0424 | 622.1899 |
| 43 | 0.1093 | 0.1032 | 585.3839 | 29.3637 | 614.8373 | 2.2957 | 336.2833 | 0.0435 | 617.2987 |
| 44 | 0.1050 | 0.1000 | 585.3523 | 29.4474 | 614.8573 | 2.2310 | 346.0308 | 0.0573 | 617.2695 |

## Runtime mean and sample standard deviation

| measurement | mean | std |
| --- | --- | --- |
| setup_seconds | 0.1085 | 0.0032 |
| model_setup_seconds | 0.1025 | 0.0023 |
| train_seconds | 586.9434 | 2.7286 |
| validation_seconds | 29.4489 | 0.0860 |
| training_loop_seconds | 616.4705 | 2.8115 |
| test_seconds | 2.2793 | 0.0425 |
| test_samples_per_second | 338.7774 | 6.3830 |
| checkpoint_seconds | 0.0477 | 0.0083 |
| seed_total_seconds | 618.9194 | 2.8324 |

## Runtime by training stage

| seed | stage | train_seconds | validation_seconds | epoch_seconds |
| --- | --- | --- | --- | --- |
| 42 | classifier_head | 145.5563 | 9.6571 | 155.2137 |
| 42 | fine_tuning | 444.5377 | 19.8784 | 464.4165 |
| 43 | classifier_head | 142.0777 | 9.5921 | 151.6701 |
| 43 | fine_tuning | 443.3062 | 19.7715 | 463.0780 |
| 44 | classifier_head | 142.0648 | 9.7000 | 151.7650 |
| 44 | fine_tuning | 443.2875 | 19.7474 | 463.0354 |

Three-seed elapsed time: 30.95 min. Notebook elapsed time before artifact export: 31.09 min.

Timing uses a monotonic wall clock and synchronizes CUDA at measurement boundaries. Training and validation include data loading and device transfers. Test time includes loading, transfers, forward passes and metric calculation; samples/second is end-to-end evaluation throughput, not model-only inference throughput. Model setup is part of seed setup and may include a first-run weight download. Training-loop time includes validation and best-state copies. Notebook elapsed time includes imports, splitting, plotting and any manual pauses, but excludes final artifact export and the earlier image preprocessing stage. Compare timings on the same hardware, without concurrent training; first-run warmup/download and caches can affect results.

## Per-class test metrics across seeds

| class | precision_mean | precision_std | recall_mean | recall_std | f1-score_mean | f1-score_std |
| --- | --- | --- | --- | --- | --- | --- |
| foam | 0.7425 | 0.0240 | 0.8214 | 0.0000 | 0.7798 | 0.0132 |
| hard | 0.9845 | 0.0011 | 0.9239 | 0.0044 | 0.9533 | 0.0028 |
| line | 0.9826 | 0.0117 | 0.9965 | 0.0061 | 0.9895 | 0.0052 |
| pellet | 0.6112 | 0.0257 | 0.8596 | 0.0152 | 0.7143 | 0.0203 |

## Pooled test confusion matrix

| true / predicted | hard | line | pellet | foam |
| --- | --- | --- | --- | --- |
| hard | 1591 | 5 | 125 | 1 |
| line | 1 | 281 | 0 | 0 |
| pellet | 9 | 0 | 196 | 23 |
| foam | 15 | 0 | 0 | 69 |

![Pooled test confusion matrix](outputs/confusion_matrix.png)

## Interpretation limits

Use validation macro-F1 to compare experimental combinations. Test metrics are descriptive and must not be used to tune or select combinations. These results cover three seeds on one fixed group-aware split; they do not establish statistical superiority.

Each run activates only its classified imbalance intervention. The no-weighting run is the shared control: unweighted loss, ordinary sampling, no augmentation. All weights are calculated from original training counts; validation/test images are neither duplicated nor transformed.

Sampling balances each class exactly to the original majority count by keeping originals and sampling additional minority instances with replacement, without creating image files. Augmentation retains originals and adds one specified deterministic view for each minority training image. These methods increase reads/optimizer steps per epoch; fixed-epoch results must be interpreted together with exposure and runtime.

Phase-2 results used weighted loss AND random flips and are not the clean control for these isolated experiments. Use the matching phase-3 No_weighting_alpha_0 notebook as the comparison baseline.
