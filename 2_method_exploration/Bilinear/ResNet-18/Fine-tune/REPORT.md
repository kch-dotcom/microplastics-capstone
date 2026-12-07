# ResNet-18 / Fine-tune / Fine-tune: deduplicated results

Training 2,654; validation 674; test 772. Seeds 42/43/44; original-only evaluation.

Validation macro-F1: 0.8836 ± 0.0177. Test macro-F1: 0.8506 ± 0.0146.

| Seed | Best epoch | Validation macro-F1 | Test macro-F1 | Updates | Evidence |

|---|---:|---:|---:|---:|---|

| 42 | 6 | 0.901251 | 0.864032 | 1245 | [Result](../../../runs/dedup_20261121_v1/cases/Bilinear/ResNet-18/Fine-tune/size224/seed42/result.json) |

| 43 | 12 | 0.883638 | 0.835094 | 1245 | [Result](../../../runs/dedup_20261121_v1/cases/Bilinear/ResNet-18/Fine-tune/size224/seed43/result.json) |

| 44 | 6 | 0.865859 | 0.852573 | 1245 | [Result](../../../runs/dedup_20261121_v1/cases/Bilinear/ResNet-18/Fine-tune/size224/seed44/result.json) |

[Complete phase report, figures, class metrics and acceptance](../../../runs/dedup_20261121_v1/REPORT.md).

Historical pre-deduplication reports are preserved in the migration archive. This is an existing test split, not a new untouched holdout.
