# ResNet-18 / Freeze / Freeze: deduplicated results

Training 2,654; validation 674; test 772. Seeds 42/43/44; original-only evaluation.

Validation macro-F1: 0.8844 ± 0.0009. Test macro-F1: 0.8538 ± 0.0097.

| Seed | Best epoch | Validation macro-F1 | Test macro-F1 | Updates | Evidence |

|---|---:|---:|---:|---:|---|

| 42 | 15 | 0.885343 | 0.845292 | 1245 | [Result](../../../runs/dedup_20261121_v1/cases/Bilinear/ResNet-18/Freeze/size224/seed42/result.json) |

| 43 | 14 | 0.884459 | 0.851906 | 1245 | [Result](../../../runs/dedup_20261121_v1/cases/Bilinear/ResNet-18/Freeze/size224/seed43/result.json) |

| 44 | 7 | 0.883491 | 0.864351 | 1245 | [Result](../../../runs/dedup_20261121_v1/cases/Bilinear/ResNet-18/Freeze/size224/seed44/result.json) |

[Complete phase report, figures, class metrics and acceptance](../../../runs/dedup_20261121_v1/REPORT.md).

Historical pre-deduplication reports are preserved in the migration archive. This is an existing test split, not a new untouched holdout.
