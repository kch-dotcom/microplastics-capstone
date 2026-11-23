# EfficientNet-B0 / Freeze / Vertical_flip: deduplicated results

Training 2,654; validation 674; test 772. Seeds 42/43/44; original-only evaluation.

Validation macro-F1: 0.9280 ± 0.0029. Test macro-F1: 0.8890 ± 0.0037.

| Seed | Best epoch | Validation macro-F1 | Test macro-F1 | Updates | Evidence |

|---|---:|---:|---:|---:|---|

| 42 | 6 | 0.924659 | 0.884797 | 1680 | [Result](../../../../../runs/dedup_20261121_v1/cases/Bilinear/EfficientNet-B0/Freeze/3_data_augmentation/Vertical_flip/size224/seed42/result.json) |

| 43 | 4 | 0.929377 | 0.891672 | 1680 | [Result](../../../../../runs/dedup_20261121_v1/cases/Bilinear/EfficientNet-B0/Freeze/3_data_augmentation/Vertical_flip/size224/seed43/result.json) |

| 44 | 6 | 0.929851 | 0.890407 | 1680 | [Result](../../../../../runs/dedup_20261121_v1/cases/Bilinear/EfficientNet-B0/Freeze/3_data_augmentation/Vertical_flip/size224/seed44/result.json) |

[Complete phase report, figures, class metrics and acceptance](../../../../../runs/dedup_20261121_v1/REPORT.md).

Historical pre-deduplication reports are preserved in the migration archive. This is an existing test split, not a new untouched holdout.
