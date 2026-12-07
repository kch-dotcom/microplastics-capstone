# Phase 4: deduplicated experiment results



Training: 2,654 unique originals (Hard 1,746; Line 477; Pellet 317; Foam 114). Validation: 674. Test: 772.

The original source-group split is retained. All checkpoints and validation ranking were locked before test evaluation.

Seeds 42/43/44; Adam; batch 32; 15 epochs. Only training images are augmented. No evaluation TTA.



| Configuration | Validation macro-F1 | Test macro-F1 | Entries/epoch | Updates |

|---|---:|---:|---:|---:|

| EfficientNet-B0/Freeze/No_weighting_alpha_0/320 | 0.9518 ± 0.0010 | 0.9190 ± 0.0012 | 2654 | 1245 |

| EfficientNet-B0/Freeze/No_weighting_alpha_0/224 | 0.9395 ± 0.0054 | 0.9114 ± 0.0065 | 2654 | 1245 |



![Validation comparison](comparison.png)



The highest validation mean is a ranking within this retained matrix. Phases 3-5 preserve the original selected configurations; they do not establish a newly selected global optimum.

Removing duplicate Hard images changes both the class distribution and updates per epoch. Historical test scores are descriptive; this is an existing test set, not a new untouched holdout.

Frozen phase-3/4 runs use verified float32 feature caching, with the original sampler, classifier dropout and Adam updates retained. Cache construction is shared; cached-head timings cannot be interpreted as end-to-end speedups against the historical image-forward runs.

Three seeds quantify training variability on one split. Augmented views are not independent originals.



[Per-seed results](results.csv) · [Summary](summary.csv) · [Old versus new](old_vs_new.csv) · [Per-class metrics](per_class_metrics.csv) · [Acceptance](acceptance.json) · [Validation selection lock](evaluation_lock.json)


## Input-version audit

All 4,100 surviving images at both 224 and 320 are pixel-identical to the freshly reconstructed inputs retained from the historical resolution comparison.

[Per-image input audit](../../../deduplication_revision/legacy_input_pixel_audit.csv). The current batch uses the independently verified canonical input selected in phase 1.
