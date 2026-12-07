# MobileViT-Small / Freeze_then_Fine-tune / Balance_to_majority: deduplicated results

Training 2,654; validation 674; test 772. Seeds 42/43/44; original-only evaluation.

Validation macro-F1: 0.9159 ± 0.0079. Test macro-F1: 0.8671 ± 0.0199.

| Seed | Best epoch | Validation macro-F1 | Test macro-F1 | Updates | Evidence |

|---|---:|---:|---:|---:|---|

| 42 | 14 | 0.923273 | 0.844918 | 3285 | [Result](../../../../../runs/dedup_20261121_v1/cases/Bilinear/MobileViT-Small/Freeze_then_Fine-tune/2_random_oversampling/Balance_to_majority/size224/seed42/result.json) |

| 43 | 11 | 0.917020 | 0.873298 | 3285 | [Result](../../../../../runs/dedup_20261121_v1/cases/Bilinear/MobileViT-Small/Freeze_then_Fine-tune/2_random_oversampling/Balance_to_majority/size224/seed43/result.json) |

| 44 | 8 | 0.907516 | 0.883206 | 3285 | [Result](../../../../../runs/dedup_20261121_v1/cases/Bilinear/MobileViT-Small/Freeze_then_Fine-tune/2_random_oversampling/Balance_to_majority/size224/seed44/result.json) |

[Complete phase report, figures, class metrics and acceptance](../../../../../runs/dedup_20261121_v1/REPORT.md).

Historical pre-deduplication reports are preserved in the migration archive. This is an existing test split, not a new untouched holdout.
