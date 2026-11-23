# MobileViT-Small / Freeze_then_Fine-tune / Rotation_180: deduplicated results

Training 2,654; validation 674; test 772. Seeds 42/43/44; original-only evaluation.

Validation macro-F1: 0.9189 ± 0.0087. Test macro-F1: 0.8807 ± 0.0178.

| Seed | Best epoch | Validation macro-F1 | Test macro-F1 | Updates | Evidence |

|---|---:|---:|---:|---:|---|

| 42 | 7 | 0.910157 | 0.868994 | 1680 | [Result](../../../../../runs/dedup_20261121_v1/cases/Bilinear/MobileViT-Small/Freeze_then_Fine-tune/3_data_augmentation/Rotation_180/size224/seed42/result.json) |

| 43 | 7 | 0.927577 | 0.901097 | 1680 | [Result](../../../../../runs/dedup_20261121_v1/cases/Bilinear/MobileViT-Small/Freeze_then_Fine-tune/3_data_augmentation/Rotation_180/size224/seed43/result.json) |

| 44 | 15 | 0.918866 | 0.871872 | 1680 | [Result](../../../../../runs/dedup_20261121_v1/cases/Bilinear/MobileViT-Small/Freeze_then_Fine-tune/3_data_augmentation/Rotation_180/size224/seed44/result.json) |

[Complete phase report, figures, class metrics and acceptance](../../../../../runs/dedup_20261121_v1/REPORT.md).

Historical pre-deduplication reports are preserved in the migration archive. This is an existing test split, not a new untouched holdout.
