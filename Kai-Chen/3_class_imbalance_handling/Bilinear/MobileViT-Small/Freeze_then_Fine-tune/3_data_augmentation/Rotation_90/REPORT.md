# MobileViT-Small / Freeze_then_Fine-tune / Rotation_90: deduplicated results

Training 2,654; validation 674; test 772. Seeds 42/43/44; original-only evaluation.

Validation macro-F1: 0.9303 ± 0.0231. Test macro-F1: 0.8854 ± 0.0206.

| Seed | Best epoch | Validation macro-F1 | Test macro-F1 | Updates | Evidence |

|---|---:|---:|---:|---:|---|

| 42 | 11 | 0.932915 | 0.879737 | 1680 | [Result](../../../../../runs/dedup_20261121_v1/cases/Bilinear/MobileViT-Small/Freeze_then_Fine-tune/3_data_augmentation/Rotation_90/size224/seed42/result.json) |

| 43 | 13 | 0.952020 | 0.908159 | 1680 | [Result](../../../../../runs/dedup_20261121_v1/cases/Bilinear/MobileViT-Small/Freeze_then_Fine-tune/3_data_augmentation/Rotation_90/size224/seed43/result.json) |

| 44 | 15 | 0.906019 | 0.868204 | 1680 | [Result](../../../../../runs/dedup_20261121_v1/cases/Bilinear/MobileViT-Small/Freeze_then_Fine-tune/3_data_augmentation/Rotation_90/size224/seed44/result.json) |

[Complete phase report, figures, class metrics and acceptance](../../../../../runs/dedup_20261121_v1/REPORT.md).

Historical pre-deduplication reports are preserved in the migration archive. This is an existing test split, not a new untouched holdout.
