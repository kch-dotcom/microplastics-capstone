# Phase 3: deduplicated experiment results



Training: 2,654 unique originals (Hard 1,746; Line 477; Pellet 317; Foam 114). Validation: 674. Test: 772.

The original source-group split is retained. All checkpoints and validation ranking were locked before test evaluation.

Seeds 42/43/44; Adam; batch 32; 15 epochs. Only training images are augmented. No evaluation TTA.



| Configuration | Validation macro-F1 | Test macro-F1 | Entries/epoch | Updates |

|---|---:|---:|---:|---:|

| EfficientNet-B0/Freeze_then_Fine-tune/No_weighting_alpha_0/224 | 0.9397 ± 0.0044 | 0.8923 ± 0.0375 | 2654 | 1245 |

| EfficientNet-B0/Freeze/No_weighting_alpha_0/224 | 0.9395 ± 0.0054 | 0.9114 ± 0.0065 | 2654 | 1245 |

| EfficientNet-B0/Freeze_then_Fine-tune/Rotation_90/224 | 0.9329 ± 0.0096 | 0.8733 ± 0.0025 | 3562 | 1680 |

| EfficientNet-B0/Freeze_then_Fine-tune/Rotation_270/224 | 0.9329 ± 0.0134 | 0.8860 ± 0.0163 | 3562 | 1680 |

| MobileViT-Small/Freeze_then_Fine-tune/Rotation_90/224 | 0.9303 ± 0.0231 | 0.8854 ± 0.0206 | 3562 | 1680 |

| EfficientNet-B0/Freeze/Vertical_flip/224 | 0.9280 ± 0.0029 | 0.8890 ± 0.0037 | 3562 | 1680 |

| EfficientNet-B0/Freeze_then_Fine-tune/Vertical_flip/224 | 0.9272 ± 0.0027 | 0.8971 ± 0.0052 | 3562 | 1680 |

| EfficientNet-B0/Freeze/Horizontal_flip/224 | 0.9268 ± 0.0062 | 0.9017 ± 0.0043 | 3562 | 1680 |

| EfficientNet-B0/Freeze_then_Fine-tune/Horizontal_flip/224 | 0.9257 ± 0.0064 | 0.9029 ± 0.0023 | 3562 | 1680 |

| EfficientNet-B0/Freeze_then_Fine-tune/Rotation_180/224 | 0.9243 ± 0.0054 | 0.8925 ± 0.0133 | 3562 | 1680 |

| EfficientNet-B0/Freeze/Rotation_90/224 | 0.9235 ± 0.0017 | 0.8988 ± 0.0016 | 3562 | 1680 |

| MobileViT-Small/Freeze_then_Fine-tune/No_weighting_alpha_0/224 | 0.9234 ± 0.0063 | 0.8622 ± 0.0082 | 2654 | 1245 |

| MobileViT-Small/Freeze_then_Fine-tune/Horizontal_flip/224 | 0.9227 ± 0.0210 | 0.8605 ± 0.0096 | 3562 | 1680 |

| EfficientNet-B0/Freeze/Rotation_270/224 | 0.9227 ± 0.0031 | 0.9003 ± 0.0056 | 3562 | 1680 |

| EfficientNet-B0/Freeze/Rotation_180/224 | 0.9225 ± 0.0025 | 0.9013 ± 0.0043 | 3562 | 1680 |

| MobileViT-Small/Freeze_then_Fine-tune/Rotation_180/224 | 0.9189 ± 0.0087 | 0.8807 ± 0.0178 | 3562 | 1680 |

| MobileViT-Small/Freeze_then_Fine-tune/Vertical_flip/224 | 0.9178 ± 0.0022 | 0.8676 ± 0.0209 | 3562 | 1680 |

| MobileViT-Small/Freeze_then_Fine-tune/Balance_to_majority/224 | 0.9159 ± 0.0079 | 0.8671 ± 0.0199 | 6984 | 3285 |

| EfficientNet-B0/Freeze/Light_weighting_alpha_0.5/224 | 0.9117 ± 0.0143 | 0.8883 ± 0.0093 | 2654 | 1245 |

| EfficientNet-B0/Freeze_then_Fine-tune/Light_weighting_alpha_0.5/224 | 0.9106 ± 0.0047 | 0.8720 ± 0.0171 | 2654 | 1245 |

| ResNet-18/Freeze/Rotation_270/224 | 0.9090 ± 0.0020 | 0.8708 ± 0.0068 | 3562 | 1680 |

| ResNet-18/Freeze/Vertical_flip/224 | 0.9090 ± 0.0039 | 0.8808 ± 0.0080 | 3562 | 1680 |

| ResNet-18/Freeze/Rotation_90/224 | 0.9051 ± 0.0045 | 0.8798 ± 0.0063 | 3562 | 1680 |

| ResNet-18/Freeze/Rotation_180/224 | 0.9031 ± 0.0034 | 0.8751 ± 0.0094 | 3562 | 1680 |

| EfficientNet-B0/Freeze_then_Fine-tune/Balance_to_majority/224 | 0.9025 ± 0.0009 | 0.8609 ± 0.0280 | 6984 | 3285 |

| ResNet-18/Freeze/No_weighting_alpha_0/224 | 0.9017 ± 0.0057 | 0.8739 ± 0.0025 | 2654 | 1245 |

| ResNet-18/Freeze/Horizontal_flip/224 | 0.8988 ± 0.0049 | 0.8704 ± 0.0022 | 3562 | 1680 |

| MobileViT-Small/Freeze_then_Fine-tune/Rotation_270/224 | 0.8986 ± 0.0039 | 0.8481 ± 0.0117 | 3562 | 1680 |

| ResNet-18/Freeze/Light_weighting_alpha_0.5/224 | 0.8917 ± 0.0027 | 0.8558 ± 0.0043 | 2654 | 1245 |

| MobileViT-Small/Freeze_then_Fine-tune/Light_weighting_alpha_0.5/224 | 0.8906 ± 0.0171 | 0.8420 ± 0.0519 | 2654 | 1245 |

| EfficientNet-B0/Freeze/Current_weighting_alpha_1/224 | 0.8864 ± 0.0085 | 0.8466 ± 0.0065 | 2654 | 1245 |

| ResNet-18/Freeze/Balance_to_majority/224 | 0.8816 ± 0.0010 | 0.8363 ± 0.0043 | 6984 | 3285 |

| EfficientNet-B0/Freeze/Balance_to_majority/224 | 0.8785 ± 0.0070 | 0.8530 ± 0.0067 | 6984 | 3285 |

| ResNet-18/Freeze/Current_weighting_alpha_1/224 | 0.8752 ± 0.0146 | 0.8433 ± 0.0036 | 2654 | 1245 |

| EfficientNet-B0/Freeze_then_Fine-tune/Current_weighting_alpha_1/224 | 0.8669 ± 0.0036 | 0.8478 ± 0.0176 | 2654 | 1245 |

| MobileViT-Small/Freeze_then_Fine-tune/Current_weighting_alpha_1/224 | 0.8461 ± 0.0155 | 0.8211 ± 0.0160 | 2654 | 1245 |



![Validation comparison](comparison.png)



The highest validation mean is a ranking within this retained matrix. Phases 3-5 preserve the original selected configurations; they do not establish a newly selected global optimum.

Removing duplicate Hard images changes both the class distribution and updates per epoch. Historical test scores are descriptive; this is an existing test set, not a new untouched holdout.

Frozen phase-3/4 runs use verified float32 feature caching, with the original sampler, classifier dropout and Adam updates retained. Cache construction is shared; cached-head timings cannot be interpreted as end-to-end speedups against the historical image-forward runs.

Three seeds quantify training variability on one split. Augmented views are not independent originals.



[Per-seed results](results.csv) · [Summary](summary.csv) · [Old versus new](old_vs_new.csv) · [Per-class metrics](per_class_metrics.csv) · [Acceptance](acceptance.json) · [Validation selection lock](evaluation_lock.json)


## Input-version audit

All 4,100 surviving images differ in decoded RGB pixels between the historical Bilinear export and the canonical raw-reconstructed Bilinear input. The historical resolution experiment already recorded these differences on 2026-11-03. Old/new comparisons in this phase therefore combine deduplication with an input-preprocessing revision; they do not isolate a causal effect of deleting duplicates.

[Per-image input audit](../../../deduplication_revision/legacy_input_pixel_audit.csv). The current batch uses the independently verified canonical input selected in phase 1.
