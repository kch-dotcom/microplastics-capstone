# ResNet-18 / Freeze / Vertical_flip: deduplicated results

Training 2,654; validation 674; test 772. Seeds 42/43/44; original-only evaluation.

Validation macro-F1: 0.9090 ± 0.0039. Test macro-F1: 0.8808 ± 0.0080.

| Seed | Best epoch | Validation macro-F1 | Test macro-F1 | Updates | Evidence |

|---|---:|---:|---:|---:|---|

| 42 | 8 | 0.913535 | 0.883429 | 1680 | [Result](../../../../../runs/dedup_20261121_v1/cases/Bilinear/ResNet-18/Freeze/3_data_augmentation/Vertical_flip/size224/seed42/result.json) |

| 43 | 4 | 0.906692 | 0.871817 | 1680 | [Result](../../../../../runs/dedup_20261121_v1/cases/Bilinear/ResNet-18/Freeze/3_data_augmentation/Vertical_flip/size224/seed43/result.json) |

| 44 | 10 | 0.906695 | 0.887211 | 1680 | [Result](../../../../../runs/dedup_20261121_v1/cases/Bilinear/ResNet-18/Freeze/3_data_augmentation/Vertical_flip/size224/seed44/result.json) |

[Complete phase report, figures, class metrics and acceptance](../../../../../runs/dedup_20261121_v1/REPORT.md).

Historical pre-deduplication reports are preserved in the migration archive. This is an existing test split, not a new untouched holdout.
