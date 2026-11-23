# EfficientNet-B0 / Freeze / Freeze: deduplicated results

Training 2,654; validation 674; test 772. Seeds 42/43/44; original-only evaluation.

Validation macro-F1: 0.8838 ± 0.0037. Test macro-F1: 0.8622 ± 0.0140.

| Seed | Best epoch | Validation macro-F1 | Test macro-F1 | Updates | Evidence |

|---|---:|---:|---:|---:|---|

| 42 | 10 | 0.884631 | 0.852869 | 1245 | [Result](../../../runs/dedup_20261121_v1/cases/Bilinear/EfficientNet-B0/Freeze/size224/seed42/result.json) |

| 43 | 3 | 0.886937 | 0.878273 | 1245 | [Result](../../../runs/dedup_20261121_v1/cases/Bilinear/EfficientNet-B0/Freeze/size224/seed43/result.json) |

| 44 | 10 | 0.879774 | 0.855466 | 1245 | [Result](../../../runs/dedup_20261121_v1/cases/Bilinear/EfficientNet-B0/Freeze/size224/seed44/result.json) |

[Complete phase report, figures, class metrics and acceptance](../../../runs/dedup_20261121_v1/REPORT.md).

Historical pre-deduplication reports are preserved in the migration archive. This is an existing test split, not a new untouched holdout.
