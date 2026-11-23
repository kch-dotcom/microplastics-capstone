# EfficientNet-B0 / Freeze_then_Fine-tune / Horizontal_flip: deduplicated results

Training 2,654; validation 674; test 772. Seeds 42/43/44; original-only evaluation.

Validation macro-F1: 0.9257 ± 0.0064. Test macro-F1: 0.9029 ± 0.0023.

| Seed | Best epoch | Validation macro-F1 | Test macro-F1 | Updates | Evidence |

|---|---:|---:|---:|---:|---|

| 42 | 3 | 0.920587 | 0.904733 | 1680 | [Result](../../../../../runs/dedup_20261121_v1/cases/Bilinear/EfficientNet-B0/Freeze_then_Fine-tune/3_data_augmentation/Horizontal_flip/size224/seed42/result.json) |

| 43 | 2 | 0.932901 | 0.903564 | 1680 | [Result](../../../../../runs/dedup_20261121_v1/cases/Bilinear/EfficientNet-B0/Freeze_then_Fine-tune/3_data_augmentation/Horizontal_flip/size224/seed43/result.json) |

| 44 | 4 | 0.923566 | 0.900359 | 1680 | [Result](../../../../../runs/dedup_20261121_v1/cases/Bilinear/EfficientNet-B0/Freeze_then_Fine-tune/3_data_augmentation/Horizontal_flip/size224/seed44/result.json) |

[Complete phase report, figures, class metrics and acceptance](../../../../../runs/dedup_20261121_v1/REPORT.md).

Historical pre-deduplication reports are preserved in the migration archive. This is an existing test split, not a new untouched holdout.
