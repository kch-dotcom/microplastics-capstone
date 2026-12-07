# Phase 2: deduplicated experiment results



Training: 2,654 unique originals (Hard 1,746; Line 477; Pellet 317; Foam 114). Validation: 674. Test: 772.

The original source-group split is retained. All checkpoints and validation ranking were locked before test evaluation.

Seeds 42/43/44; Adam; batch 32; 15 epochs. Only training images are augmented. No evaluation TTA.



| Configuration | Validation macro-F1 | Test macro-F1 | Entries/epoch | Updates |

|---|---:|---:|---:|---:|

| MobileViT-Small/Freeze_then_Fine-tune/Freeze_then_Fine-tune/224 | 0.8926 ± 0.0201 | 0.8586 ± 0.0238 | 2654 | 1245 |

| ResNet-18/Freeze/Freeze/224 | 0.8844 ± 0.0009 | 0.8538 ± 0.0097 | 2654 | 1245 |

| EfficientNet-B0/Freeze/Freeze/224 | 0.8838 ± 0.0037 | 0.8622 ± 0.0140 | 2654 | 1245 |

| ResNet-18/Fine-tune/Fine-tune/224 | 0.8836 ± 0.0177 | 0.8506 ± 0.0146 | 2654 | 1245 |

| EfficientNet-B0/Freeze_then_Fine-tune/Freeze_then_Fine-tune/224 | 0.8821 ± 0.0069 | 0.8675 ± 0.0094 | 2654 | 1245 |

| ResNet-18/Freeze_then_Fine-tune/Freeze_then_Fine-tune/224 | 0.8719 ± 0.0255 | 0.8376 ± 0.0242 | 2654 | 1245 |

| MobileViT-Small/Freeze/Freeze/224 | 0.8476 ± 0.0031 | 0.8249 ± 0.0053 | 2654 | 1245 |

| EfficientNet-B0/Fine-tune/Fine-tune/224 | 0.8379 ± 0.0379 | 0.8170 ± 0.0533 | 2654 | 1245 |

| MobileViT-Small/Fine-tune/Fine-tune/224 | 0.8356 ± 0.0210 | 0.8317 ± 0.0108 | 2654 | 1245 |



![Validation comparison](comparison.png)



The highest validation mean is a ranking within this retained matrix. Phases 3-5 preserve the original selected configurations; they do not establish a newly selected global optimum.

Removing duplicate Hard images changes both the class distribution and updates per epoch. Historical test scores are descriptive; this is an existing test set, not a new untouched holdout.

Frozen phase-3/4 runs use verified float32 feature caching, with the original sampler, classifier dropout and Adam updates retained. Cache construction is shared; cached-head timings cannot be interpreted as end-to-end speedups against the historical image-forward runs.

Three seeds quantify training variability on one split. Augmented views are not independent originals.



[Per-seed results](results.csv) · [Summary](summary.csv) · [Old versus new](old_vs_new.csv) · [Per-class metrics](per_class_metrics.csv) · [Acceptance](acceptance.json) · [Validation selection lock](evaluation_lock.json)


## Input-version audit

All 4,100 surviving images differ in decoded RGB pixels between the historical Bilinear export and the canonical raw-reconstructed Bilinear input. The historical resolution experiment already recorded these differences on 2026-11-03. Old/new comparisons in this phase therefore combine deduplication with an input-preprocessing revision; they do not isolate a causal effect of deleting duplicates.

[Per-image input audit](../../../deduplication_revision/legacy_input_pixel_audit.csv). The current batch uses the independently verified canonical input selected in phase 1.
