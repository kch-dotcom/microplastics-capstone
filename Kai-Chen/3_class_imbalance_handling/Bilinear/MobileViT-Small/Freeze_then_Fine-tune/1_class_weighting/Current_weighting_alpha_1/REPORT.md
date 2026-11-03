# Bilinear / MobileViT-Small / Freeze_then_Fine-tune / 1_class_weighting / Current_weighting_alpha_1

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
  "loss": "smoothed class-weighted cross entropy",
  "weight_alpha": 1.0,
  "class_weights": {
    "hard": 0.3429946743138058,
    "line": 1.7552410901467506,
    "pellet": 2.641167192429022,
    "foam": 7.344298245614035
  },
  "method_family": "1_class_weighting",
  "method_variant": "Current_weighting_alpha_1",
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
  "completed_at": "2026-10-27T10:37:00.248826+00:00",
  "device": "cuda",
  "device_name": "NVIDIA GeForce RTX 5070 Ti Laptop GPU",
  "cuda_version": "13.0",
  "torch_threads": 24,
  "num_workers": 0,
  "all_seeds_seconds": 942.9564793000172,
  "notebook_compute_seconds": 952.1625861000211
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
| hard | 2441 | 0.3430 |
| line | 477 | 1.7552 |
| pellet | 317 | 2.6412 |
| foam | 114 | 7.3443 |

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
| 42 | 14 | 0.9228 | 0.8808 | 0.8908 | 0.8257 | 0.1324 | 3349 | 105 | 50235 | 0.2794 | 0.2718 | 264.5515 | 36.6199 | 301.3466 | 2.8018 | 772 | 275.5363 | 0.0517 | 304.4920 |
| 43 | 8 | 0.8534 | 0.8666 | 0.8956 | 0.8176 | 0.1446 | 3349 | 105 | 50235 | 0.2266 | 0.2203 | 288.6419 | 41.1403 | 329.8925 | 8.5317 | 772 | 90.4860 | 0.0503 | 338.7090 |
| 44 | 9 | 0.8460 | 0.8640 | 0.8890 | 0.8025 | 0.1376 | 3349 | 105 | 50235 | 0.2179 | 0.2127 | 260.9855 | 35.5995 | 296.6975 | 2.7721 | 772 | 278.4876 | 0.0462 | 299.7444 |

## Mean and sample standard deviation

| metric | mean | std |
| --- | --- | --- |
| validation_macro_f1 | 0.8740 | 0.0424 |
| test_accuracy | 0.8705 | 0.0091 |
| test_balanced_accuracy | 0.8918 | 0.0034 |
| test_macro_f1 | 0.8153 | 0.0118 |

## Runtime (seconds)

| seed | setup_seconds | model_setup_seconds | train_seconds | validation_seconds | training_loop_seconds | test_seconds | test_samples_per_second | checkpoint_seconds | seed_total_seconds |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 42 | 0.2794 | 0.2718 | 264.5515 | 36.6199 | 301.3466 | 2.8018 | 275.5363 | 0.0517 | 304.4920 |
| 43 | 0.2266 | 0.2203 | 288.6419 | 41.1403 | 329.8925 | 8.5317 | 90.4860 | 0.0503 | 338.7090 |
| 44 | 0.2179 | 0.2127 | 260.9855 | 35.5995 | 296.6975 | 2.7721 | 278.4876 | 0.0462 | 299.7444 |

## Runtime mean and sample standard deviation

| measurement | mean | std |
| --- | --- | --- |
| setup_seconds | 0.2413 | 0.0332 |
| model_setup_seconds | 0.2349 | 0.0321 |
| train_seconds | 271.3930 | 15.0440 |
| validation_seconds | 37.7866 | 2.9489 |
| training_loop_seconds | 309.3122 | 17.9741 |
| test_seconds | 4.7019 | 3.3168 |
| test_samples_per_second | 214.8366 | 107.7009 |
| checkpoint_seconds | 0.0494 | 0.0029 |
| seed_total_seconds | 314.3151 | 21.2587 |

## Runtime by training stage

| seed | stage | train_seconds | validation_seconds | epoch_seconds |
| --- | --- | --- | --- | --- |
| 42 | classifier_head | 61.0595 | 12.3846 | 73.4443 |
| 42 | fine_tuning | 203.4920 | 24.2352 | 227.7278 |
| 43 | classifier_head | 58.7788 | 11.8646 | 70.6437 |
| 43 | fine_tuning | 229.8630 | 29.2758 | 259.1393 |
| 44 | classifier_head | 58.1937 | 11.6992 | 69.8931 |
| 44 | fine_tuning | 202.7918 | 23.9004 | 226.6927 |

Three-seed elapsed time: 15.72 min. Notebook elapsed time before artifact export: 15.87 min.

Timing uses a monotonic wall clock and synchronizes CUDA at measurement boundaries. Training and validation include data loading and device transfers. Test time includes loading, transfers, forward passes and metric calculation; samples/second is end-to-end evaluation throughput, not model-only inference throughput. Model setup is part of seed setup and may include a first-run weight download. Training-loop time includes validation and best-state copies. Notebook elapsed time includes imports, splitting, plotting and any manual pauses, but excludes final artifact export and the earlier image preprocessing stage. Compare timings on the same hardware, without concurrent training; first-run warmup/download and caches can affect results.

## Per-class test metrics across seeds

| class | precision_mean | precision_std | recall_mean | recall_std | f1-score_mean | f1-score_std |
| --- | --- | --- | --- | --- | --- | --- |
| foam | 0.7284 | 0.0466 | 0.8214 | 0.0000 | 0.7716 | 0.0265 |
| hard | 0.9899 | 0.0019 | 0.8484 | 0.0151 | 0.9136 | 0.0081 |
| line | 0.9382 | 0.0450 | 0.9894 | 0.0184 | 0.9624 | 0.0148 |
| pellet | 0.4632 | 0.0090 | 0.9079 | 0.0132 | 0.6134 | 0.0071 |

## Pooled test confusion matrix

| true / predicted | hard | line | pellet | foam |
| --- | --- | --- | --- | --- |
| hard | 1461 | 19 | 238 | 4 |
| line | 1 | 279 | 0 | 2 |
| pellet | 1 | 0 | 207 | 20 |
| foam | 13 | 0 | 2 | 69 |

![Pooled test confusion matrix](outputs/confusion_matrix.png)

## Interpretation limits

Use validation macro-F1 to compare experimental combinations. Test metrics are descriptive and must not be used to tune or select combinations. These results cover three seeds on one fixed group-aware split; they do not establish statistical superiority.

Each run activates only its classified imbalance intervention. The no-weighting run is the shared control: unweighted loss, ordinary sampling, no augmentation. All weights are calculated from original training counts; validation/test images are neither duplicated nor transformed.

Sampling balances each class exactly to the original majority count by keeping originals and sampling additional minority instances with replacement, without creating image files. Augmentation retains originals and adds one specified deterministic view for each minority training image. These methods increase reads/optimizer steps per epoch; fixed-epoch results must be interpreted together with exposure and runtime.

Phase-2 results used weighted loss AND random flips and are not the clean control for these isolated experiments. Use the matching phase-3 No_weighting_alpha_0 notebook as the comparison baseline.
