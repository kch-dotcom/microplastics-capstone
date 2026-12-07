# 5.1 — Training Augmentation Only

**Completed and verified. Only the training set is augmented. Validation and test evaluation use original images exclusively.** These deduplicated results replace the pre-deduplication results for current conclusions; historical runs remain unchanged.

## Fixed Evaluation Protocol

Validation contains **674 originals and 674 predictions**; test contains **772 originals and 772 predictions**. Every image appears exactly once, with view ID 0. There are no evaluation rotations, flips, repeated views or probability averaging. Existing RGB, Bilinear 224 × 224 images and ImageNet normalization are retained. Validation macro-F1 on originals selects checkpoints, retaining the earliest validation event on exact ties. Test predictions are produced only after validation choices and checkpoint hashes are locked.

## Training Policies

U1 uses originals only. U2–U5 retain Hard unchanged and expand Line, Pellet and Foam to 2–5 times the original counts, including originals. Each added training entry applies one fixed 90/180/270-degree counterclockwise rotation or horizontal/vertical flip. The seed fixes each original's transform order. A fixed entry list is shuffled each epoch. No class-weighted loss is used.

EfficientNet-B0 uses ImageNet pretrained weights, a Dropout(0.2) + Linear(1280,4) classifier, Adam, batch size 32 and seeds 42/43/44. Primary runs have 15 epochs. Training manifests are rebuilt from the 2,654 deduplicated training originals; every classifier is initialized afresh.

B fully balances the four training classes to 1,746 entries each, with repeated minority source/transform pairs when the five transforms are exhausted. Hard remains original-only. There are 18 primary runs and six new matched-update runs (24 total); the three balanced primary runs also serve as matched-update runs.

## Result and Selection

The validation-selected policy is **U1**. The highest-mean augmented unbalanced candidate is **U2**. Selection uses the predeclared 0.005 validation-mean tolerance, then fewer entries, then lower sample SD. This is a practical rule, not a statistical equivalence claim.

Only the selected policy's three primary checkpoints are tested. Original-only test macro-F1: **0.9136 ± 0.0023**.

## 15-Epoch Primary Comparison

| Policy | Validation macro-F1 | Entries/cycle | Updates | Reads |
|---|---|---|---|---|
| U1 | 0.9381 ± 0.0094 | 2654 | 1245 | 39810 |
| U2 | 0.9222 ± 0.0112 | 3562 | 1680 | 53430 |
| U3 | 0.9131 ± 0.0069 | 4470 | 2100 | 67050 |
| U4 | 0.9051 ± 0.0068 | 5378 | 2535 | 80670 |
| U5 | 0.9007 ± 0.0074 | 6286 | 2955 | 94290 |
| B | 0.8732 ± 0.0030 | 6984 | 3285 | 104760 |

## Equal-Update Confirmation

| Policy | Validation macro-F1 | Entries/cycle | Updates | Reads |
|---|---|---|---|---|
| U1 | 0.9384 ± 0.0033 | 2654 | 3285 | 105042 |
| U2 | 0.9166 ± 0.0053 | 3562 | 3285 | 104482 |
| B | 0.8732 ± 0.0030 | 6984 | 3285 | 104760 |

Confirmation uses 3,285 updates and validation every 219 updates for U1, U2 and B. Pairwise ranking reversal: **False**. If rankings reverse, conclusions depend on the training budget; the recommendation still follows the primary selection rule.

![Original-only validation comparison](comparison.png)

![Training transform examples; Hard transforms are not used](augmentation_preview.png)

*Training-only transform examples. These transformations are never applied to validation or test images.*

## Training Originals, Views and Repeated Entries

| Policy | Originals | Entries/cycle | Unique source/view pairs | Repeated pairs |
|---|---|---|---|---|
| U1 | 2654 | 2654 | 2654 | 0 |
| U2 | 2654 | 3562 | 3562 | 0 |
| U3 | 2654 | 4470 | 4470 | 0 |
| U4 | 2654 | 5378 | 5378 | 0 |
| U5 | 2654 | 6286 | 6286 | 0 |
| B | 2654 | 6984 | 5922 | 1062 |

## Selected Policy: Test Per-Class Results

| Class | Precision | Recall | F1 | Originals |
|---|---|---|---|---|
| foam | 0.9438 | 0.7976 | 0.8645 ± 0.0193 | 28 |
| hard | 0.9714 | 0.9663 | 0.9688 ± 0.0032 | 574 |
| line | 0.9758 | 0.9965 | 0.9860 ± 0.0029 | 94 |
| pellet | 0.8083 | 0.8640 | 0.8350 ± 0.0223 | 76 |

## Interpretation Limits and Verification

Every matched condition retains the original split, seed, training manifests and budget. Fixed epochs give different update counts across policies and fractions. These experiments do not establish a universal optimal policy or a guaranteed benefit from less data. Training augmentation creates views, not additional independent originals. Some originals share source groups; original counts should not be confused with independent-source counts.

There is one existing group split. Foam has 38 validation originals from one recorded source group and 28 test originals from two. Some groups were inferred from filenames. Three seeds do not replace independent splits. The test set has been viewed in earlier experiments, including the historical TTA runs, and is not a new untouched external holdout. Error bars are sample standard deviations, not confidence intervals or significance tests. Cached-feature Freeze timings and full-network Fine-tune timings have different scopes and should not be divided into a direct speed ratio.

Acceptance reloads checkpoints, verifies training manifests and shuffle orders, checks earliest-best original-only validation selection, verifies the locked artifacts, and recomputes predictions and metrics from saved probabilities. Every evaluation manifest contains each original exactly once with view ID 0. Frozen backbones and BatchNorm buffers remain unchanged in Freeze; backbone, classifier and BatchNorm buffers update in Fine-tune.

## Data and Artifacts

[primary_summary.csv](primary_summary.csv) · [matched_summary.csv](matched_summary.csv) · [selection.json](selection.json) · [per_class_summary.csv](per_class_summary.csv) · [acceptance.json](acceptance.json)

Each condition retains its best weights, complete training history, fixed shuffle orders, original-image probabilities, predictions and confusion matrices. Historical TTA run directories remain available but are not mixed into these new summaries.


## Input-version audit

All 4,100 surviving images differ in decoded RGB pixels between the historical Bilinear export and the canonical raw-reconstructed Bilinear input. The historical resolution experiment already recorded these differences on 2026-11-03. Old/new comparisons in this phase therefore combine deduplication with an input-preprocessing revision; they do not isolate a causal effect of deleting duplicates.

[Per-image input audit](../../../../deduplication_revision/legacy_input_pixel_audit.csv). The current batch uses the independently verified canonical input selected in phase 1.
