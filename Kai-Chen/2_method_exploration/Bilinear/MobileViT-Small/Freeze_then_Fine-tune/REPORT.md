# MobileViT-Small / Freeze_then_Fine-tune / Freeze_then_Fine-tune: deduplicated results

Training 2,654; validation 674; test 772. Seeds 42/43/44; original-only evaluation.

Validation macro-F1: 0.8926 ± 0.0201. Test macro-F1: 0.8586 ± 0.0238.

| Seed | Best epoch | Validation macro-F1 | Test macro-F1 | Updates | Evidence |

|---|---:|---:|---:|---:|---|

| 42 | 15 | 0.872085 | 0.836780 | 1245 | [Result](../../../runs/dedup_20261121_v1/cases/Bilinear/MobileViT-Small/Freeze_then_Fine-tune/size224/seed42/result.json) |

| 43 | 10 | 0.912316 | 0.855207 | 1245 | [Result](../../../runs/dedup_20261121_v1/cases/Bilinear/MobileViT-Small/Freeze_then_Fine-tune/size224/seed43/result.json) |

| 44 | 11 | 0.893442 | 0.883931 | 1245 | [Result](../../../runs/dedup_20261121_v1/cases/Bilinear/MobileViT-Small/Freeze_then_Fine-tune/size224/seed44/result.json) |

[Complete phase report, figures, class metrics and acceptance](../../../runs/dedup_20261121_v1/REPORT.md).

Historical pre-deduplication reports are preserved in the migration archive. This is an existing test split, not a new untouched holdout.
