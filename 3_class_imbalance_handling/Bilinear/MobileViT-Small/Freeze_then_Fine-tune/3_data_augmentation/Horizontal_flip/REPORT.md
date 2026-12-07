# MobileViT-Small / Freeze_then_Fine-tune / Horizontal_flip: deduplicated results

Training 2,654; validation 674; test 772. Seeds 42/43/44; original-only evaluation.

Validation macro-F1: 0.9227 ± 0.0210. Test macro-F1: 0.8605 ± 0.0096.

| Seed | Best epoch | Validation macro-F1 | Test macro-F1 | Updates | Evidence |

|---|---:|---:|---:|---:|---|

| 42 | 8 | 0.931783 | 0.871184 | 1680 | [Result](../../../../../runs/dedup_20261121_v1/cases/Bilinear/MobileViT-Small/Freeze_then_Fine-tune/3_data_augmentation/Horizontal_flip/size224/seed42/result.json) |

| 43 | 13 | 0.937591 | 0.857743 | 1680 | [Result](../../../../../runs/dedup_20261121_v1/cases/Bilinear/MobileViT-Small/Freeze_then_Fine-tune/3_data_augmentation/Horizontal_flip/size224/seed43/result.json) |

| 44 | 9 | 0.898700 | 0.852473 | 1680 | [Result](../../../../../runs/dedup_20261121_v1/cases/Bilinear/MobileViT-Small/Freeze_then_Fine-tune/3_data_augmentation/Horizontal_flip/size224/seed44/result.json) |

[Complete phase report, figures, class metrics and acceptance](../../../../../runs/dedup_20261121_v1/REPORT.md).

Historical pre-deduplication reports are preserved in the migration archive. This is an existing test split, not a new untouched holdout.
