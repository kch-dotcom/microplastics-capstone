# EfficientNet-B0 / Fine-tune / Fine-tune: deduplicated results

Training 2,654; validation 674; test 772. Seeds 42/43/44; original-only evaluation.

Validation macro-F1: 0.8379 ± 0.0379. Test macro-F1: 0.8170 ± 0.0533.

| Seed | Best epoch | Validation macro-F1 | Test macro-F1 | Updates | Evidence |

|---|---:|---:|---:|---:|---|

| 42 | 13 | 0.797416 | 0.756716 | 1245 | [Result](../../../runs/dedup_20261121_v1/cases/Bilinear/EfficientNet-B0/Fine-tune/size224/seed42/result.json) |

| 43 | 12 | 0.872629 | 0.858228 | 1245 | [Result](../../../runs/dedup_20261121_v1/cases/Bilinear/EfficientNet-B0/Fine-tune/size224/seed43/result.json) |

| 44 | 4 | 0.843639 | 0.835932 | 1245 | [Result](../../../runs/dedup_20261121_v1/cases/Bilinear/EfficientNet-B0/Fine-tune/size224/seed44/result.json) |

[Complete phase report, figures, class metrics and acceptance](../../../runs/dedup_20261121_v1/REPORT.md).

Historical pre-deduplication reports are preserved in the migration archive. This is an existing test split, not a new untouched holdout.
