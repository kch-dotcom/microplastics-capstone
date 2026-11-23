# ResNet-18 / Freeze / Horizontal_flip: deduplicated results

Training 2,654; validation 674; test 772. Seeds 42/43/44; original-only evaluation.

Validation macro-F1: 0.8988 ± 0.0049. Test macro-F1: 0.8704 ± 0.0022.

| Seed | Best epoch | Validation macro-F1 | Test macro-F1 | Updates | Evidence |

|---|---:|---:|---:|---:|---|

| 42 | 8 | 0.901080 | 0.867836 | 1680 | [Result](../../../../../runs/dedup_20261121_v1/cases/Bilinear/ResNet-18/Freeze/3_data_augmentation/Horizontal_flip/size224/seed42/result.json) |

| 43 | 5 | 0.893219 | 0.871709 | 1680 | [Result](../../../../../runs/dedup_20261121_v1/cases/Bilinear/ResNet-18/Freeze/3_data_augmentation/Horizontal_flip/size224/seed43/result.json) |

| 44 | 5 | 0.902153 | 0.871574 | 1680 | [Result](../../../../../runs/dedup_20261121_v1/cases/Bilinear/ResNet-18/Freeze/3_data_augmentation/Horizontal_flip/size224/seed44/result.json) |

[Complete phase report, figures, class metrics and acceptance](../../../../../runs/dedup_20261121_v1/REPORT.md).

Historical pre-deduplication reports are preserved in the migration archive. This is an existing test split, not a new untouched holdout.
