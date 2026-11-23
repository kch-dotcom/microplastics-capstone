# EfficientNet-B0 / Freeze / Balance_to_majority: deduplicated results

Training 2,654; validation 674; test 772. Seeds 42/43/44; original-only evaluation.

Validation macro-F1: 0.8785 ± 0.0070. Test macro-F1: 0.8530 ± 0.0067.

| Seed | Best epoch | Validation macro-F1 | Test macro-F1 | Updates | Evidence |

|---|---:|---:|---:|---:|---|

| 42 | 4 | 0.880579 | 0.849489 | 3285 | [Result](../../../../../runs/dedup_20261121_v1/cases/Bilinear/EfficientNet-B0/Freeze/2_random_oversampling/Balance_to_majority/size224/seed42/result.json) |

| 43 | 8 | 0.870668 | 0.848714 | 3285 | [Result](../../../../../runs/dedup_20261121_v1/cases/Bilinear/EfficientNet-B0/Freeze/2_random_oversampling/Balance_to_majority/size224/seed43/result.json) |

| 44 | 10 | 0.884171 | 0.860726 | 3285 | [Result](../../../../../runs/dedup_20261121_v1/cases/Bilinear/EfficientNet-B0/Freeze/2_random_oversampling/Balance_to_majority/size224/seed44/result.json) |

[Complete phase report, figures, class metrics and acceptance](../../../../../runs/dedup_20261121_v1/REPORT.md).

Historical pre-deduplication reports are preserved in the migration archive. This is an existing test split, not a new untouched holdout.
