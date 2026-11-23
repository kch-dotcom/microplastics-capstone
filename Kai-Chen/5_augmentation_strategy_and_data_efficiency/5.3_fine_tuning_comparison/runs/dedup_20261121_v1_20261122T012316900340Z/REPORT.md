# 5.3 — Training Augmentation Only

**Completed and verified. Only the training set is augmented. Validation and test evaluation use original images exclusively.** These deduplicated results replace the pre-deduplication results for current conclusions; historical runs remain unchanged.

## Fixed Evaluation Protocol

Validation contains **674 originals and 674 predictions**; test contains **772 originals and 772 predictions**. Every image appears exactly once, with view ID 0. There are no evaluation rotations, flips, repeated views or probability averaging. Existing RGB, Bilinear 224 × 224 images and ImageNet normalization are retained. Validation macro-F1 on originals selects checkpoints, retaining the earliest validation event on exact ties. Test predictions are produced only after validation choices and checkpoint hashes are locked.

## Training Policies

U1 uses originals only. U2–U5 retain Hard unchanged and expand Line, Pellet and Foam to 2–5 times the original counts, including originals. Each added training entry applies one fixed 90/180/270-degree counterclockwise rotation or horizontal/vertical flip. The seed fixes each original's transform order. A fixed entry list is shuffled each epoch. No class-weighted loss is used.

EfficientNet-B0 uses ImageNet pretrained weights, a Dropout(0.2) + Linear(1280,4) classifier, Adam, batch size 32 and seeds 42/43/44. Primary runs have 15 epochs. Training manifests are rebuilt from the 2,654 deduplicated training originals; every classifier is initialized afresh.

## Nested Training Subsets

Only training originals are reduced. Class counts are rounded as `(percentage × original class count + 50) // 100`. Each seed uses nested class-stratified subsets. The same original keeps the same training transforms across fractions. Validation and test remain fixed.

| Fraction | Hard | Line | Pellet | Foam | Original total |
|---|---|---|---|---|---|
| 100% | 1746 | 477 | 317 | 114 | 2654 |
| 75% | 1310 | 358 | 238 | 86 | 1992 |
| 50% | 873 | 239 | 159 | 57 | 1328 |
| 30% | 524 | 143 | 95 | 34 | 796 |
| 20% | 349 | 95 | 63 | 23 | 530 |
| 10% | 175 | 48 | 32 | 11 | 266 |

| Fraction | U1 entries/epoch | U2 entries/epoch | U3 entries/epoch | U4 entries/epoch | U5 entries/epoch |
|---|---|---|---|---|---|
| 100% | 2654 | 3562 | 4470 | 5378 | 6286 |
| 75% | 1992 | 2674 | 3356 | 4038 | 4720 |
| 50% | 1328 | 1783 | 2238 | 2693 | 3148 |
| 30% | 796 | 1068 | 1340 | 1612 | 1884 |
| 20% | 530 | 711 | 892 | 1073 | 1254 |
| 10% | 266 | 357 | 448 | 539 | 630 |

## Direct Fine-tune Strategy

All network parameters learn immediately, without frozen-head warmup, at learning rate 0.0001. BatchNorm running statistics update and backbone stochastic depth is active. Computation is FP32, with TF32 and automatic mixed precision disabled. Only uint8 training pixels are cached; frozen features are never used for Fine-tune. Every case has the same initial weights, augmented manifest and epoch shuffle order as its new original-only Freeze counterpart.

Freeze uses learning rate 0.001 and an evaluation-mode backbone. The comparison therefore concerns complete training recipes; it does not isolate parameter trainability alone.

Across the 30 matched fraction/policy conditions, Fine-tune has higher observed validation means in **15**, Freeze in **15**, and numerical ties in **0** (absolute difference ≤1e-12). These conditions share data and are not independent trials.

![Freeze versus Fine-tune under original-only evaluation](freeze_vs_fine_tune.png)

![Paired macro-F1 differences](paired_delta_heatmap.png)

*Positive differences favor Fine-tune. Test differences are descriptive and do not change any selection.*

## Freeze Validation: Mean ± Sample SD

| Training originals | U1 | U2 | U3 | U4 | U5 |
|---|---|---|---|---|---|
| 100% | 0.9381 ± 0.0094 | 0.9222 ± 0.0112 | 0.9131 ± 0.0069 | 0.9051 ± 0.0068 | 0.9007 ± 0.0074 |
| 75% | 0.9372 ± 0.0089 | 0.9259 ± 0.0106 | 0.9124 ± 0.0095 | 0.9065 ± 0.0121 | 0.9017 ± 0.0145 |
| 50% | 0.9288 ± 0.0081 | 0.9186 ± 0.0170 | 0.9033 ± 0.0257 | 0.9014 ± 0.0201 | 0.8951 ± 0.0226 |
| 30% | 0.9342 ± 0.0051 | 0.9227 ± 0.0165 | 0.9205 ± 0.0189 | 0.9096 ± 0.0196 | 0.9073 ± 0.0226 |
| 20% | 0.9143 ± 0.0065 | 0.9091 ± 0.0195 | 0.9088 ± 0.0252 | 0.9081 ± 0.0239 | 0.9020 ± 0.0261 |
| 10% | 0.8697 ± 0.0106 | 0.8878 ± 0.0194 | 0.8852 ± 0.0321 | 0.8823 ± 0.0301 | 0.8688 ± 0.0331 |

## Fine-tune Validation: Mean ± Sample SD

| Training originals | U1 | U2 | U3 | U4 | U5 |
|---|---|---|---|---|---|
| 100% | 0.9208 ± 0.0095 | 0.9178 ± 0.0133 | 0.9054 ± 0.0253 | 0.8955 ± 0.0494 | 0.8707 ± 0.0295 |
| 75% | 0.9163 ± 0.0194 | 0.8959 ± 0.0353 | 0.9204 ± 0.0304 | 0.9023 ± 0.0093 | 0.8834 ± 0.0300 |
| 50% | 0.9293 ± 0.0171 | 0.9262 ± 0.0133 | 0.9106 ± 0.0052 | 0.9044 ± 0.0334 | 0.8966 ± 0.0279 |
| 30% | 0.9230 ± 0.0131 | 0.9171 ± 0.0185 | 0.9207 ± 0.0165 | 0.9328 ± 0.0176 | 0.9166 ± 0.0327 |
| 20% | 0.9037 ± 0.0228 | 0.9051 ± 0.0124 | 0.9136 ± 0.0082 | 0.9140 ± 0.0120 | 0.9152 ± 0.0207 |
| 10% | 0.8709 ± 0.0341 | 0.8722 ± 0.0267 | 0.8846 ± 0.0085 | 0.8890 ± 0.0099 | 0.8989 ± 0.0135 |

## Freeze Test: Mean ± Sample SD

| Training originals | U1 | U2 | U3 | U4 | U5 |
|---|---|---|---|---|---|
| 100% | 0.9136 ± 0.0023 | 0.8975 ± 0.0009 | 0.8831 ± 0.0086 | 0.8828 ± 0.0078 | 0.8796 ± 0.0060 |
| 75% | 0.9148 ± 0.0022 | 0.8997 ± 0.0179 | 0.8849 ± 0.0118 | 0.8837 ± 0.0153 | 0.8783 ± 0.0120 |
| 50% | 0.9102 ± 0.0082 | 0.8959 ± 0.0199 | 0.8773 ± 0.0189 | 0.8739 ± 0.0253 | 0.8646 ± 0.0276 |
| 30% | 0.9117 ± 0.0120 | 0.8863 ± 0.0051 | 0.8874 ± 0.0020 | 0.8766 ± 0.0037 | 0.8770 ± 0.0115 |
| 20% | 0.9018 ± 0.0235 | 0.8756 ± 0.0062 | 0.8708 ± 0.0028 | 0.8665 ± 0.0080 | 0.8642 ± 0.0082 |
| 10% | 0.8809 ± 0.0070 | 0.8753 ± 0.0065 | 0.8720 ± 0.0090 | 0.8650 ± 0.0168 | 0.8628 ± 0.0203 |

## Fine-tune Test: Mean ± Sample SD

| Training originals | U1 | U2 | U3 | U4 | U5 |
|---|---|---|---|---|---|
| 100% | 0.9011 ± 0.0066 | 0.8746 ± 0.0041 | 0.8543 ± 0.0174 | 0.8487 ± 0.0245 | 0.8392 ± 0.0235 |
| 75% | 0.8713 ± 0.0115 | 0.8694 ± 0.0295 | 0.8762 ± 0.0327 | 0.8423 ± 0.0060 | 0.8466 ± 0.0333 |
| 50% | 0.8882 ± 0.0126 | 0.8894 ± 0.0226 | 0.8797 ± 0.0334 | 0.8767 ± 0.0374 | 0.8607 ± 0.0180 |
| 30% | 0.8685 ± 0.0248 | 0.8845 ± 0.0178 | 0.8779 ± 0.0262 | 0.8846 ± 0.0229 | 0.8743 ± 0.0325 |
| 20% | 0.8941 ± 0.0255 | 0.8749 ± 0.0188 | 0.8803 ± 0.0233 | 0.8793 ± 0.0144 | 0.8646 ± 0.0295 |
| 10% | 0.8777 ± 0.0071 | 0.8644 ± 0.0186 | 0.8702 ± 0.0062 | 0.8662 ± 0.0240 | 0.8787 ± 0.0061 |

## Separately Validation-Selected Pipelines

Both strategies use the original-only validation mean and the same 0.005 practical tolerance rule. Policies can differ in this table; the paired comparisons above hold policy fixed. Test scores are shown only after selection.

| Fraction | Freeze policy | Freeze validation | Freeze test | Fine-tune policy | Fine-tune validation | Fine-tune test |
|---|---|---|---|---|---|---|
| 100% | U1 | 0.9381 ± 0.0094 | 0.9136 ± 0.0023 | U1 | 0.9208 ± 0.0095 | 0.9011 ± 0.0066 |
| 75% | U1 | 0.9372 ± 0.0089 | 0.9148 ± 0.0022 | U1 | 0.9163 ± 0.0194 | 0.8713 ± 0.0115 |
| 50% | U1 | 0.9288 ± 0.0081 | 0.9102 ± 0.0082 | U1 | 0.9293 ± 0.0171 | 0.8882 ± 0.0126 |
| 30% | U1 | 0.9342 ± 0.0051 | 0.9117 ± 0.0120 | U4 | 0.9328 ± 0.0176 | 0.8846 ± 0.0229 |
| 20% | U1 | 0.9143 ± 0.0065 | 0.9018 ± 0.0235 | U3 | 0.9136 ± 0.0082 | 0.8803 ± 0.0233 |
| 10% | U2 | 0.8878 ± 0.0194 | 0.8753 ± 0.0065 | U5 | 0.8989 ± 0.0135 | 0.8787 ± 0.0061 |

## Interpretation Limits and Verification

Every matched condition retains the original split, seed, training manifests and budget. Fixed epochs give different update counts across policies and fractions. These experiments do not establish a universal optimal policy or a guaranteed benefit from less data. Training augmentation creates views, not additional independent originals. Some originals share source groups; original counts should not be confused with independent-source counts.

There is one existing group split. Foam has 38 validation originals from one recorded source group and 28 test originals from two. Some groups were inferred from filenames. Three seeds do not replace independent splits. The test set has been viewed in earlier experiments, including the historical TTA runs, and is not a new untouched external holdout. Error bars are sample standard deviations, not confidence intervals or significance tests. Cached-feature Freeze timings and full-network Fine-tune timings have different scopes and should not be divided into a direct speed ratio.

Acceptance reloads checkpoints, verifies training manifests and shuffle orders, checks earliest-best original-only validation selection, verifies the locked artifacts, and recomputes predictions and metrics from saved probabilities. Every evaluation manifest contains each original exactly once with view ID 0. Frozen backbones and BatchNorm buffers remain unchanged in Freeze; backbone, classifier and BatchNorm buffers update in Fine-tune.

## Data and Artifacts

[summary.csv](summary.csv) · [validation_selection.csv](validation_selection.csv) · [per_class_summary.csv](per_class_summary.csv) · [paired_comparison_runs.csv](paired_comparison_runs.csv) · [paired_comparison_summary.csv](paired_comparison_summary.csv) · [acceptance.json](acceptance.json)

Each condition retains its best weights, complete training history, fixed shuffle orders, original-image probabilities, predictions and confusion matrices. Historical TTA run directories remain available but are not mixed into these new summaries.


## Input-version audit

All 4,100 surviving images differ in decoded RGB pixels between the historical Bilinear export and the canonical raw-reconstructed Bilinear input. The historical resolution experiment already recorded these differences on 2026-11-03. Old/new comparisons in this phase therefore combine deduplication with an input-preprocessing revision; they do not isolate a causal effect of deleting duplicates.

[Per-image input audit](../../../../deduplication_revision/legacy_input_pixel_audit.csv). The current batch uses the independently verified canonical input selected in phase 1.
