# ResNet-18 / Freeze / Balance_to_majority: deduplicated results

Training 2,654; validation 674; test 772. Seeds 42/43/44; original-only evaluation.

Validation macro-F1: 0.8816 ± 0.0010. Test macro-F1: 0.8363 ± 0.0043.

| Seed | Best epoch | Validation macro-F1 | Test macro-F1 | Updates | Evidence |

|---|---:|---:|---:|---:|---|

| 42 | 10 | 0.882471 | 0.834684 | 3285 | [Result](../../../../../runs/dedup_20261121_v1/cases/Bilinear/ResNet-18/Freeze/2_random_oversampling/Balance_to_majority/size224/seed42/result.json) |

| 43 | 15 | 0.881891 | 0.833034 | 3285 | [Result](../../../../../runs/dedup_20261121_v1/cases/Bilinear/ResNet-18/Freeze/2_random_oversampling/Balance_to_majority/size224/seed43/result.json) |

| 44 | 13 | 0.880459 | 0.841201 | 3285 | [Result](../../../../../runs/dedup_20261121_v1/cases/Bilinear/ResNet-18/Freeze/2_random_oversampling/Balance_to_majority/size224/seed44/result.json) |

[Complete phase report, figures, class metrics and acceptance](../../../../../runs/dedup_20261121_v1/REPORT.md).

Historical pre-deduplication reports are preserved in the migration archive. This is an existing test split, not a new untouched holdout.
