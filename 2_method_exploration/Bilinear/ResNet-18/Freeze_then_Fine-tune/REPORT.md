# ResNet-18 / Freeze_then_Fine-tune / Freeze_then_Fine-tune: deduplicated results

Training 2,654; validation 674; test 772. Seeds 42/43/44; original-only evaluation.

Validation macro-F1: 0.8719 ± 0.0255. Test macro-F1: 0.8376 ± 0.0242.

| Seed | Best epoch | Validation macro-F1 | Test macro-F1 | Updates | Evidence |

|---|---:|---:|---:|---:|---|

| 42 | 4 | 0.879442 | 0.861371 | 1245 | [Result](../../../runs/dedup_20261121_v1/cases/Bilinear/ResNet-18/Freeze_then_Fine-tune/size224/seed42/result.json) |

| 43 | 11 | 0.892772 | 0.812923 | 1245 | [Result](../../../runs/dedup_20261121_v1/cases/Bilinear/ResNet-18/Freeze_then_Fine-tune/size224/seed43/result.json) |

| 44 | 5 | 0.843491 | 0.838647 | 1245 | [Result](../../../runs/dedup_20261121_v1/cases/Bilinear/ResNet-18/Freeze_then_Fine-tune/size224/seed44/result.json) |

[Complete phase report, figures, class metrics and acceptance](../../../runs/dedup_20261121_v1/REPORT.md).

Historical pre-deduplication reports are preserved in the migration archive. This is an existing test split, not a new untouched holdout.
