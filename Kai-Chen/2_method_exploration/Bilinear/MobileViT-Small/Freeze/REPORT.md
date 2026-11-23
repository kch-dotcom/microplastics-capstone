# MobileViT-Small / Freeze / Freeze: deduplicated results

Training 2,654; validation 674; test 772. Seeds 42/43/44; original-only evaluation.

Validation macro-F1: 0.8476 ± 0.0031. Test macro-F1: 0.8249 ± 0.0053.

| Seed | Best epoch | Validation macro-F1 | Test macro-F1 | Updates | Evidence |

|---|---:|---:|---:|---:|---|

| 42 | 9 | 0.850167 | 0.824017 | 1245 | [Result](../../../runs/dedup_20261121_v1/cases/Bilinear/MobileViT-Small/Freeze/size224/seed42/result.json) |

| 43 | 9 | 0.844135 | 0.820120 | 1245 | [Result](../../../runs/dedup_20261121_v1/cases/Bilinear/MobileViT-Small/Freeze/size224/seed43/result.json) |

| 44 | 15 | 0.848471 | 0.830671 | 1245 | [Result](../../../runs/dedup_20261121_v1/cases/Bilinear/MobileViT-Small/Freeze/size224/seed44/result.json) |

[Complete phase report, figures, class metrics and acceptance](../../../runs/dedup_20261121_v1/REPORT.md).

Historical pre-deduplication reports are preserved in the migration archive. This is an existing test split, not a new untouched holdout.
