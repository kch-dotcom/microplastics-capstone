# MobileViT-Small / Fine-tune / Fine-tune: deduplicated results

Training 2,654; validation 674; test 772. Seeds 42/43/44; original-only evaluation.

Validation macro-F1: 0.8356 ± 0.0210. Test macro-F1: 0.8317 ± 0.0108.

| Seed | Best epoch | Validation macro-F1 | Test macro-F1 | Updates | Evidence |

|---|---:|---:|---:|---:|---|

| 42 | 13 | 0.851931 | 0.834360 | 1245 | [Result](../../../runs/dedup_20261121_v1/cases/Bilinear/MobileViT-Small/Fine-tune/size224/seed42/result.json) |

| 43 | 3 | 0.842867 | 0.840913 | 1245 | [Result](../../../runs/dedup_20261121_v1/cases/Bilinear/MobileViT-Small/Fine-tune/size224/seed43/result.json) |

| 44 | 2 | 0.811915 | 0.819861 | 1245 | [Result](../../../runs/dedup_20261121_v1/cases/Bilinear/MobileViT-Small/Fine-tune/size224/seed44/result.json) |

[Complete phase report, figures, class metrics and acceptance](../../../runs/dedup_20261121_v1/REPORT.md).

Historical pre-deduplication reports are preserved in the migration archive. This is an existing test split, not a new untouched holdout.
