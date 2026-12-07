# EfficientNet-B0 / Freeze_then_Fine-tune / Vertical_flip: deduplicated results

Training 2,654; validation 674; test 772. Seeds 42/43/44; original-only evaluation.

Validation macro-F1: 0.9272 ± 0.0027. Test macro-F1: 0.8971 ± 0.0052.

| Seed | Best epoch | Validation macro-F1 | Test macro-F1 | Updates | Evidence |

|---|---:|---:|---:|---:|---|

| 42 | 2 | 0.924154 | 0.902042 | 1680 | [Result](../../../../../runs/dedup_20261121_v1/cases/Bilinear/EfficientNet-B0/Freeze_then_Fine-tune/3_data_augmentation/Vertical_flip/size224/seed42/result.json) |

| 43 | 4 | 0.929377 | 0.891672 | 1680 | [Result](../../../../../runs/dedup_20261121_v1/cases/Bilinear/EfficientNet-B0/Freeze_then_Fine-tune/3_data_augmentation/Vertical_flip/size224/seed43/result.json) |

| 44 | 4 | 0.927948 | 0.897527 | 1680 | [Result](../../../../../runs/dedup_20261121_v1/cases/Bilinear/EfficientNet-B0/Freeze_then_Fine-tune/3_data_augmentation/Vertical_flip/size224/seed44/result.json) |

[Complete phase report, figures, class metrics and acceptance](../../../../../runs/dedup_20261121_v1/REPORT.md).

Historical pre-deduplication reports are preserved in the migration archive. This is an existing test split, not a new untouched holdout.
