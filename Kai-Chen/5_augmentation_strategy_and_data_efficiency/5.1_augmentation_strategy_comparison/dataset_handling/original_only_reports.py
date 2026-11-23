"""English reports for the accepted train-only-augmentation revision."""

# Shared deduplicated data contract; recorded code snapshots resolve the same project root.
import sys
from pathlib import Path
_DATASET_ROOT = next(p for p in Path(__file__).resolve().parents if (p / "dataset_protocol.py").is_file())
if str(_DATASET_ROOT) not in sys.path:
    sys.path.insert(0, str(_DATASET_ROOT))
from dataset_protocol import (load_dataset, dataset_provenance, require_upstream, require_feature, project_root, file_hash)
_FRAME, CURRENT_DATA, CURRENT_RAW, CURRENT_MANIFEST, CURRENT_COUNTS = load_dataset()
import json
from pathlib import Path
import re

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


def table(headers, rows):
    return "\n".join(["| " + " | ".join(headers) + " |", "|" + "|".join("---" for _ in headers) + "|"] +
                     ["| " + " | ".join(map(str, row)) + " |" for row in rows])


def score(mean, sd):
    return f"{mean:.4f} ± {sd:.4f}"


def matrix(data, split, schemes):
    indexed = data[data.split == split].set_index(["fraction_percent", "scheme"])
    return table(["Training originals", *schemes], [[f"{p}%", *[
        score(indexed.loc[(p, s), "macro_f1_mean"], indexed.loc[(p, s), "macro_f1_std"])
        for s in schemes]] for p in (100, 75, 50, 30, 20, 10)])


def write_report(run, stage):
    run = Path(run).resolve()
    root = run.parents[1]
    receipt = json.loads((run / "acceptance.json").read_text(encoding="utf-8"))
    assert receipt["passed"] and receipt["augment_train_only"]
    config = json.loads((run / "config.json").read_text(encoding="utf-8"))
    assert config["evaluation_views"] == ["original"]
    pieces = [f"# {stage} — Training Augmentation Only",
        "**Completed and verified. Only the training set is augmented. Validation and test evaluation use original images exclusively.** These deduplicated results replace the pre-deduplication results for current conclusions; historical runs remain unchanged.",
        "## Fixed Evaluation Protocol",
        "Validation contains **674 originals and 674 predictions**; test contains **772 originals and 772 predictions**. Every image appears exactly once, with view ID 0. There are no evaluation rotations, flips, repeated views or probability averaging. Existing RGB, Bilinear 224 × 224 images and ImageNet normalization are retained. Validation macro-F1 on originals selects checkpoints, retaining the earliest validation event on exact ties. Test predictions are produced only after validation choices and checkpoint hashes are locked.",
        "## Training Policies",
        "U1 uses originals only. U2–U5 retain Hard unchanged and expand Line, Pellet and Foam to 2–5 times the original counts, including originals. Each added training entry applies one fixed 90/180/270-degree counterclockwise rotation or horizontal/vertical flip. The seed fixes each original's transform order. A fixed entry list is shuffled each epoch. No class-weighted loss is used.",
        "EfficientNet-B0 uses ImageNet pretrained weights, a Dropout(0.2) + Linear(1280,4) classifier, Adam, batch size 32 and seeds 42/43/44. Primary runs have 15 epochs. Training manifests are rebuilt from the 2,654 deduplicated training originals; every classifier is initialized afresh."]
    schemes = ("U1", "U2", "U3", "U4", "U5")
    if stage == "5.1":
        selection = json.loads((run / "selection.json").read_text())
        primary, matched = [pd.read_csv(run / name) for name in ("primary_summary.csv", "matched_summary.csv")]
        tests = pd.read_csv(run / "selected_test_results.csv")
        pieces += ["B fully balances the four training classes to 1,746 entries each, with repeated minority source/transform pairs when the five transforms are exhausted. Hard remains original-only. There are 18 primary runs and six new matched-update runs (24 total); the three balanced primary runs also serve as matched-update runs.",
            "## Result and Selection",
            f"The validation-selected policy is **{selection['selected_scheme']}**. The highest-mean augmented unbalanced candidate is **{selection['best_augmented_unbalanced']}**. Selection uses the predeclared 0.005 validation-mean tolerance, then fewer entries, then lower sample SD. This is a practical rule, not a statistical equivalence claim.",
            f"Only the selected policy's three primary checkpoints are tested. Original-only test macro-F1: **{score(tests.macro_f1.mean(), tests.macro_f1.std())}**."]
        for data, title in ((primary, "15-Epoch Primary Comparison"), (matched, "Equal-Update Confirmation")):
            pieces += [f"## {title}", table(["Policy", "Validation macro-F1", "Entries/cycle", "Updates", "Reads"], [
                [r.scheme, score(r.validation_macro_f1_mean, r.validation_macro_f1_std), r.entries_per_cycle,
                 f"{r.train_updates_mean:.0f}", f"{r.train_reads_mean:.0f}"] for r in data.itertuples(index=False)])]
        pieces += [f"Confirmation uses 3,285 updates and validation every 219 updates for U1, {selection['best_augmented_unbalanced']} and B. Pairwise ranking reversal: **{selection['matched_ranking_reversal']}**. If rankings reverse, conclusions depend on the training budget; the recommendation still follows the primary selection rule.",
            "![Original-only validation comparison]({P}comparison.png)",
            "![Training transform examples; Hard transforms are not used]({P}augmentation_preview.png)",
            "*Training-only transform examples. These transformations are never applied to validation or test images.*"]
        counts = pd.read_csv(run / "training_manifest_summary.csv")
        pieces += ["## Training Originals, Views and Repeated Entries", table(
            ["Policy", "Originals", "Entries/cycle", "Unique source/view pairs", "Repeated pairs"],
            [[r.scheme, r.original_images, r.entries_per_cycle, r.unique_source_view_pairs, r.repeated_source_view_entries]
             for r in counts[counts.seed == 42].itertuples(index=False)])]
        classes = pd.read_csv(run / "per_class_summary.csv")
        classes = classes[(classes.split == "test") & (classes.evaluation == "original")]
        pieces += ["## Selected Policy: Test Per-Class Results", table(["Class", "Precision", "Recall", "F1", "Originals"], [
            [r["class"], f"{r.precision_mean:.4f}", f"{r.recall_mean:.4f}", score(r.f1_mean, r.f1_std), int(r.original_support)]
            for _, r in classes.iterrows()])]
        files = ("primary_summary.csv", "matched_summary.csv", "selection.json", "per_class_summary.csv")
    else:
        data = pd.read_csv(run / "summary.csv")
        audit = pd.read_csv(run / "subset_audit.csv")
        counts = pd.read_csv(run / "training_manifest_summary.csv")
        pieces += ["## Nested Training Subsets", "Only training originals are reduced. Class counts are rounded as `(percentage × original class count + 50) // 100`. Each seed uses nested class-stratified subsets. The same original keeps the same training transforms across fractions. Validation and test remain fixed.",
            table(["Fraction", "Hard", "Line", "Pellet", "Foam", "Original total"], [[f"{r.fraction_percent}%", r.hard, r.line, r.pellet, r.foam, r.original_images]
                  for r in audit[audit.seed == 42].sort_values("fraction_percent", ascending=False).itertuples(index=False)]),
            table(["Fraction", *[f"{s} entries/epoch" for s in schemes]], [[f"{p}%", *[int(counts[(counts.fraction_percent == p) & (counts.seed == 42) & (counts.scheme == s)].iloc[0].entries_per_cycle)
                  for s in schemes]] for p in (100, 75, 50, 30, 20, 10)])]
        if stage == "5.2":
            pieces += ["## Freeze Strategy", "The backbone and BatchNorm buffers stay fixed in evaluation mode. Only the classifier learns, with learning rate 0.001. Float32 frozen features accelerate execution; classifier dropout and Adam updates remain active. All 90 conditions are freshly trained, including 100%.",
                "![Original-only data-efficiency comparison]({P}data_efficiency_curves.png)"]
            for split in ("validation", "test"):
                pieces += [f"## {split.title()} Macro-F1: Mean ± Sample SD", matrix(data, split, schemes)]
            choices = pd.read_csv(run / "validation_selection.csv")
            pieces += ["## Validation-Selected Policies", "At each fraction, retain policies within 0.005 of the highest validation mean, prefer fewer entries, then lower sample SD. No minimum sufficient fraction is declared without an acceptable-loss criterion.",
                table(["Training fraction", "Policy"], [[f"{r.fraction_percent}%", r.selected_scheme] for r in choices.sort_values("fraction_percent", ascending=False).itertuples(index=False)])]
            files = ("summary.csv", "validation_selection.csv", "per_class_summary.csv", "relative_to_100.csv", "adjacent_gains.csv")
        else:
            freeze = pd.read_csv(run / "freeze_reference/summary.csv")
            paired = pd.read_csv(run / "paired_comparison_summary.csv")
            values = paired[paired.split == "validation"].delta_mean
            positive, negative = int((values > 1e-12).sum()), int((values < -1e-12).sum())
            pieces += ["## Direct Fine-tune Strategy",
                "All network parameters learn immediately, without frozen-head warmup, at learning rate 0.0001. BatchNorm running statistics update and backbone stochastic depth is active. Computation is FP32, with TF32 and automatic mixed precision disabled. Only uint8 training pixels are cached; frozen features are never used for Fine-tune. Every case has the same initial weights, augmented manifest and epoch shuffle order as its new original-only Freeze counterpart.",
                "Freeze uses learning rate 0.001 and an evaluation-mode backbone. The comparison therefore concerns complete training recipes; it does not isolate parameter trainability alone.",
                f"Across the 30 matched fraction/policy conditions, Fine-tune has higher observed validation means in **{positive}**, Freeze in **{negative}**, and numerical ties in **{30-positive-negative}** (absolute difference ≤1e-12). These conditions share data and are not independent trials.",
                "![Freeze versus Fine-tune under original-only evaluation]({P}freeze_vs_fine_tune.png)"]
            fig, axes = plt.subplots(1, 2, figsize=(12, 5.4))
            bound = max(.001, float(paired.delta_mean.abs().max()))
            for axis, split in zip(axes, ("validation", "test")):
                grid = paired[paired.split == split].pivot(index="fraction_percent", columns="scheme", values="delta_mean").reindex(index=(100,75,50,30,20,10), columns=schemes)
                display = axis.imshow(grid, cmap="RdBu", vmin=-bound, vmax=bound, aspect="auto")
                axis.set_xticks(range(5), schemes)
                axis.set_yticks(range(6), [f"{p}%" for p in (100,75,50,30,20,10)])
                axis.set_title(split.title() + ": Fine-tune minus Freeze")
                axis.set_xlabel("Training policy")
                axis.set_ylabel("Training-original fraction")
                for i in range(6):
                    for j in range(5):
                        value = grid.iloc[i, j]
                        axis.text(j, i, f"{value:+.3f}", ha="center", va="center", color="white" if abs(value) > bound*.55 else "black")
            fig.subplots_adjust(left=.08, right=.84, bottom=.12, top=.9, wspace=.3)
            fig.colorbar(display, cax=fig.add_axes([.89,.19,.018,.58]), label="Difference in mean macro-F1")
            fig.savefig(run / "paired_delta_heatmap.png", dpi=170)
            plt.close(fig)
            pieces += ["![Paired macro-F1 differences]({P}paired_delta_heatmap.png)", "*Positive differences favor Fine-tune. Test differences are descriptive and do not change any selection.*"]
            for split in ("validation", "test"):
                for source, title in ((freeze, "Freeze"), (data, "Fine-tune")):
                    pieces += [f"## {title} {split.title()}: Mean ± Sample SD", matrix(source, split, schemes)]
            baseline_choices = pd.read_csv(run / "freeze_reference/validation_selection.csv")
            fine_choices = pd.read_csv(run / "validation_selection.csv")
            selected = []
            for p in (100,75,50,30,20,10):
                b = baseline_choices[baseline_choices.fraction_percent == p].iloc[0].selected_scheme
                f = fine_choices[fine_choices.fraction_percent == p].iloc[0].selected_scheme
                def selected_score(source, scheme, split):
                    r = source[(source.fraction_percent == p) & (source.scheme == scheme) & (source.split == split)].iloc[0]
                    return score(r.macro_f1_mean, r.macro_f1_std)
                selected.append([f"{p}%", b, selected_score(freeze,b,"validation"), selected_score(freeze,b,"test"), f,
                                 selected_score(data,f,"validation"), selected_score(data,f,"test")])
            pieces += ["## Separately Validation-Selected Pipelines", "Both strategies use the original-only validation mean and the same 0.005 practical tolerance rule. Policies can differ in this table; the paired comparisons above hold policy fixed. Test scores are shown only after selection.",
                table(["Fraction", "Freeze policy", "Freeze validation", "Freeze test", "Fine-tune policy", "Fine-tune validation", "Fine-tune test"], selected)]
            files = ("summary.csv", "validation_selection.csv", "per_class_summary.csv", "paired_comparison_runs.csv", "paired_comparison_summary.csv")
    pieces += ["## Interpretation Limits and Verification",
        "Every matched condition retains the original split, seed, training manifests and budget. Fixed epochs give different update counts across policies and fractions. These experiments do not establish a universal optimal policy or a guaranteed benefit from less data. Training augmentation creates views, not additional independent originals. Some originals share source groups; original counts should not be confused with independent-source counts.",
        "There is one existing group split. Foam has 38 validation originals from one recorded source group and 28 test originals from two. Some groups were inferred from filenames. Three seeds do not replace independent splits. The test set has been viewed in earlier experiments, including the historical TTA runs, and is not a new untouched external holdout. Error bars are sample standard deviations, not confidence intervals or significance tests. Cached-feature Freeze timings and full-network Fine-tune timings have different scopes and should not be divided into a direct speed ratio.",
        "Acceptance reloads checkpoints, verifies training manifests and shuffle orders, checks earliest-best original-only validation selection, verifies the locked artifacts, and recomputes predictions and metrics from saved probabilities. Every evaluation manifest contains each original exactly once with view ID 0. Frozen backbones and BatchNorm buffers remain unchanged in Freeze; backbone, classifier and BatchNorm buffers update in Fine-tune.",
        "## Data and Artifacts", " · ".join(f"[{name}]({{P}}{name})" for name in (*files, "acceptance.json")),
        "Each condition retains its best weights, complete training history, fixed shuffle orders, original-image probabilities, predictions and confusion matrices. Historical TTA run directories remain available but are not mixed into these new summaries."]
    text = "\n\n".join(pieces) + "\n"
    for target, prefix in ((run / "REPORT.md", ""), (root / "REPORT.md", f"runs/{run.name}/")):
        target.write_text(text.replace("{P}", prefix), encoding="utf-8")
        for link in re.findall(r"\]\(([^)]+)\)", target.read_text(encoding="utf-8")):
            assert (target.parent / link).exists(), (target, link)
    (root / "README.md").write_text(f"# {stage} — Training Augmentation Only\n\n[English report, data tables and figures](REPORT.md)\n\nValidation: 674 original images only. Test: 772 original images only. No TTA. Best weights and policies are selected by original-only validation macro-F1.\n\nAccepted run: `runs/{run.name}/`. Historical TTA runs are retained separately under `runs/`.\n\n[Acceptance](runs/{run.name}/acceptance.json)\n", encoding="utf-8")
    (run / "report_acceptance.json").write_text(json.dumps({"passed":True,"english_report":True,"augment_train_only":True,"links_checked":True}, indent=2), encoding="utf-8")
