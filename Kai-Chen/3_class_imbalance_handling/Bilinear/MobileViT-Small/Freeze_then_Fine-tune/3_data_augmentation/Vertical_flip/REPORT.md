# MobileViT-Small / Freeze_then_Fine-tune / Vertical_flip: deduplicated results

Training 2,654; validation 674; test 772. Seeds 42/43/44; original-only evaluation.

Validation macro-F1: 0.9178 ± 0.0022. Test macro-F1: 0.8676 ± 0.0209.

| Seed | Best epoch | Validation macro-F1 | Test macro-F1 | Updates | Evidence |

|---|---:|---:|---:|---:|---|

| 42 | 9 | 0.917573 | 0.875969 | 1680 | [Result](../../../../../runs/dedup_20261121_v1/cases/Bilinear/MobileViT-Small/Freeze_then_Fine-tune/3_data_augmentation/Vertical_flip/size224/seed42/result.json) |

| 43 | 13 | 0.920113 | 0.883140 | 1680 | [Result](../../../../../runs/dedup_20261121_v1/cases/Bilinear/MobileViT-Small/Freeze_then_Fine-tune/3_data_augmentation/Vertical_flip/size224/seed43/result.json) |

| 44 | 9 | 0.915822 | 0.843806 | 1680 | [Result](../../../../../runs/dedup_20261121_v1/cases/Bilinear/MobileViT-Small/Freeze_then_Fine-tune/3_data_augmentation/Vertical_flip/size224/seed44/result.json) |

[Complete phase report, figures, class metrics and acceptance](../../../../../runs/dedup_20261121_v1/REPORT.md).

Historical pre-deduplication reports are preserved in the migration archive. This is an existing test split, not a new untouched holdout.
