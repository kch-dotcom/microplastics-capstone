# Bilinear / MobileViT-Small / Freeze_then_Fine-tune / 1_class_weighting / Light_weighting_alpha_0.5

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
  "weight_alpha": 0.5,
  "class_weights": {
    "hard": 0.5856574718329869,
    "line": 1.3248551204364765,
    "pellet": 1.6251668198769693,
    "foam": 2.710036576434723
  },
  "method_family": "1_class_weighting",
  "method_variant": "Light_weighting_alpha_0.5",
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
  "completed_at": "2026-10-27T10:21:04.667005+00:00",
  "device": "cuda",
  "device_name": "NVIDIA GeForce RTX 5070 Ti Laptop GPU",
  "cuda_version": "13.0",
  "torch_threads": 24,
  "num_workers": 0,
  "all_seeds_seconds": 911.9171945000126,
  "notebook_compute_seconds": 920.5987353000091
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
| hard | 2441 | 0.5857 |
| line | 477 | 1.3249 |
| pellet | 317 | 1.6252 |
| foam | 114 | 2.7100 |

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
| 42 | 14 | 0.8982 | 0.9508 | 0.9182 | 0.8956 | 0.0401 | 3349 | 105 | 50235 | 0.2565 | 0.2483 | 266.0941 | 36.7741 | 303.0389 | 2.7666 | 772 | 279.0443 | 0.0503 | 306.1201 |
| 43 | 8 | 0.8680 | 0.8847 | 0.8845 | 0.8166 | 0.1202 | 3349 | 105 | 50235 | 0.2206 | 0.2146 | 263.4546 | 36.1623 | 299.7293 | 2.7874 | 772 | 276.9570 | 0.0479 | 302.7936 |
| 44 | 6 | 0.8435 | 0.8510 | 0.8591 | 0.7547 | 0.1220 | 3349 | 105 | 50235 | 0.1976 | 0.1911 | 263.7643 | 36.0855 | 299.9409 | 2.7975 | 772 | 275.9635 | 0.0462 | 302.9899 |

## Mean and sample standard deviation

| metric | mean | std |
| --- | --- | --- |
| validation_macro_f1 | 0.8699 | 0.0274 |
| test_accuracy | 0.8955 | 0.0507 |
| test_balanced_accuracy | 0.8873 | 0.0296 |
| test_macro_f1 | 0.8223 | 0.0706 |

## Runtime (seconds)

| seed | setup_seconds | model_setup_seconds | train_seconds | validation_seconds | training_loop_seconds | test_seconds | test_samples_per_second | checkpoint_seconds | seed_total_seconds |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 42 | 0.2565 | 0.2483 | 266.0941 | 36.7741 | 303.0389 | 2.7666 | 279.0443 | 0.0503 | 306.1201 |
| 43 | 0.2206 | 0.2146 | 263.4546 | 36.1623 | 299.7293 | 2.7874 | 276.9570 | 0.0479 | 302.7936 |
| 44 | 0.1976 | 0.1911 | 263.7643 | 36.0855 | 299.9409 | 2.7975 | 275.9635 | 0.0462 | 302.9899 |

## Runtime mean and sample standard deviation

| measurement | mean | std |
| --- | --- | --- |
| setup_seconds | 0.2249 | 0.0297 |
| model_setup_seconds | 0.2180 | 0.0287 |
| train_seconds | 264.4377 | 1.4428 |
| validation_seconds | 36.3406 | 0.3774 |
| training_loop_seconds | 300.9030 | 1.8528 |
| test_seconds | 2.7838 | 0.0158 |
| test_samples_per_second | 277.3216 | 1.5724 |
| checkpoint_seconds | 0.0481 | 0.0020 |
| seed_total_seconds | 303.9679 | 1.8665 |

## Runtime by training stage

| seed | stage | train_seconds | validation_seconds | epoch_seconds |
| --- | --- | --- | --- | --- |
| 42 | classifier_head | 61.9926 | 12.4675 | 74.4604 |
| 42 | fine_tuning | 204.1015 | 24.3066 | 228.4086 |
| 43 | classifier_head | 59.5503 | 11.8661 | 71.4166 |
| 43 | fine_tuning | 203.9043 | 24.2962 | 228.2011 |
| 44 | classifier_head | 59.1326 | 11.8218 | 70.9546 |
| 44 | fine_tuning | 204.6318 | 24.2638 | 228.8960 |

Three-seed elapsed time: 15.20 min. Notebook elapsed time before artifact export: 15.34 min.

Timing uses a monotonic wall clock and synchronizes CUDA at measurement boundaries. Training and validation include data loading and device transfers. Test time includes loading, transfers, forward passes and metric calculation; samples/second is end-to-end evaluation throughput, not model-only inference throughput. Model setup is part of seed setup and may include a first-run weight download. Training-loop time includes validation and best-state copies. Notebook elapsed time includes imports, splitting, plotting and any manual pauses, but excludes final artifact export and the earlier image preprocessing stage. Compare timings on the same hardware, without concurrent training; first-run warmup/download and caches can affect results.

## Per-class test metrics across seeds

| class | precision_mean | precision_std | recall_mean | recall_std | f1-score_mean | f1-score_std |
| --- | --- | --- | --- | --- | --- | --- |
| foam | 0.6449 | 0.1663 | 0.7857 | 0.0619 | 0.7041 | 0.1261 |
| hard | 0.9884 | 0.0011 | 0.8862 | 0.0652 | 0.9336 | 0.0355 |
| line | 0.9343 | 0.0692 | 1.0000 | 0.0000 | 0.9651 | 0.0378 |
| pellet | 0.5726 | 0.1513 | 0.8772 | 0.0304 | 0.6865 | 0.1112 |

## Pooled test confusion matrix

| true / predicted | hard | line | pellet | foam |
| --- | --- | --- | --- | --- |
| hard | 1526 | 18 | 162 | 16 |
| line | 0 | 282 | 0 | 0 |
| pellet | 4 | 0 | 200 | 24 |
| foam | 14 | 3 | 1 | 66 |

![Pooled test confusion matrix](outputs/confusion_matrix.png)

## Interpretation limits

Use validation macro-F1 to compare experimental combinations. Test metrics are descriptive and must not be used to tune or select combinations. These results cover three seeds on one fixed group-aware split; they do not establish statistical superiority.

Each run activates only its classified imbalance intervention. The no-weighting run is the shared control: unweighted loss, ordinary sampling, no augmentation. All weights are calculated from original training counts; validation/test images are neither duplicated nor transformed.

Sampling balances each class exactly to the original majority count by keeping originals and sampling additional minority instances with replacement, without creating image files. Augmentation retains originals and adds one specified deterministic view for each minority training image. These methods increase reads/optimizer steps per epoch; fixed-epoch results must be interpreted together with exposure and runtime.

Phase-2 results used weighted loss AND random flips and are not the clean control for these isolated experiments. Use the matching phase-3 No_weighting_alpha_0 notebook as the comparison baseline.
