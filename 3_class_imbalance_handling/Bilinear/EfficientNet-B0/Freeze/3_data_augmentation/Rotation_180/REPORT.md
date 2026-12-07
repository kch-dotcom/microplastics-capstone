# EfficientNet-B0 / Freeze / Rotation_180: deduplicated results

Training 2,654; validation 674; test 772. Seeds 42/43/44; original-only evaluation.

Validation macro-F1: 0.9225 ± 0.0025. Test macro-F1: 0.9013 ± 0.0043.

| Seed | Best epoch | Validation macro-F1 | Test macro-F1 | Updates | Evidence |

|---|---:|---:|---:|---:|---|

| 42 | 2 | 0.920343 | 0.903371 | 1680 | [Result](../../../../../runs/dedup_20261121_v1/cases/Bilinear/EfficientNet-B0/Freeze/3_data_augmentation/Rotation_180/size224/seed42/result.json) |

| 43 | 2 | 0.925223 | 0.904223 | 1680 | [Result](../../../../../runs/dedup_20261121_v1/cases/Bilinear/EfficientNet-B0/Freeze/3_data_augmentation/Rotation_180/size224/seed43/result.json) |

| 44 | 3 | 0.921973 | 0.896451 | 1680 | [Result](../../../../../runs/dedup_20261121_v1/cases/Bilinear/EfficientNet-B0/Freeze/3_data_augmentation/Rotation_180/size224/seed44/result.json) |

[Complete phase report, figures, class metrics and acceptance](../../../../../runs/dedup_20261121_v1/REPORT.md).

Historical pre-deduplication reports are preserved in the migration archive. This is an existing test split, not a new untouched holdout.
