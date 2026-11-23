"""Six dataset policies, fixed original-only evaluation, and matched-update confirmation.

Run: .venv/Scripts/python scripts/dataset_handling_comparison.py
Audit an existing run: ... dataset_handling_comparison.py --check RUN_DIRECTORY
"""

# Shared deduplicated data contract; recorded code snapshots resolve the same project root.
import sys
from pathlib import Path
_DATASET_ROOT = next(p for p in Path(__file__).resolve().parents if (p / "dataset_protocol.py").is_file())
if str(_DATASET_ROOT) not in sys.path:
    sys.path.insert(0, str(_DATASET_ROOT))
from dataset_protocol import (load_dataset, dataset_provenance, require_upstream, require_feature, project_root, file_hash)
_FRAME, CURRENT_DATA, CURRENT_RAW, CURRENT_MANIFEST, CURRENT_COUNTS = load_dataset()
import argparse
from collections import Counter
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import platform
import shutil
import sys
import time

import numpy as np
import pandas as pd
import torch
from torch import nn
from PIL import Image
from sklearn.metrics import classification_report, confusion_matrix, f1_score
from torchvision.transforms.functional import pil_to_tensor

from augmentation_comparison import (
    CLASSES, COUNTS, SEEDS, VIEWS, SPLIT_SHA256, apply_view,
    build_model, state_hash, digest_arrays, write_json,
)

ROOT = project_root()
DATA = CURRENT_DATA
SPLIT = CURRENT_MANIFEST
SCHEMES = ("U1", "U2", "U3", "U4", "U5", "B")
BATCH, EPOCHS = 32, 15
INTERVAL = (len(CLASSES) * max(COUNTS) + BATCH - 1) // BATCH
MATCHED_UPDATES = EPOCHS * INTERVAL
TOTALS = {s: (4 * max(COUNTS) if s == "B" else COUNTS[0] + int(s[1]) * sum(COUNTS[1:])) for s in SCHEMES}
TOLERANCE = .005


def check_original_manifest(directory, frame, split):
    """Evaluation contains each original exactly once, without any augmentation."""
    reference = frame.loc[frame.split == split].reset_index(drop=True)
    fixed = pd.read_csv(Path(directory) / "manifests" / f"{split}_originals.csv")
    assert len(fixed) == len(reference) == {"validation": 674, "test": 772}[split]
    assert fixed.path.is_unique and fixed.view_id.eq(0).all() and fixed["view"].eq("original").all()
    assert fixed.original_index.tolist() == list(range(len(reference)))
    assert fixed[["path", "class", "source_group", "split"]].equals(reference[["path", "class", "source_group", "split"]])


def training_entries(labels, seed, scheme):
    """Return original-row indices and views; same per-original view order in all policies."""
    rng = np.random.default_rng(np.random.SeedSequence([seed, 101]))
    orders = np.array([rng.permutation(np.arange(1, 6)) for _ in labels])
    indices, views = list(range(len(labels))), [0] * len(labels)
    for label in range(1, 4):
        originals = np.flatnonzero(labels == label)
        extras = int(COUNTS[0] - len(originals)) if scheme == "B" else (int(scheme[1]) - 1) * len(originals)
        # Balanced round-robin: every source gets floor(extras/n) or ceil(extras/n) extras.
        order = rng.permutation(originals)
        for k in range(extras):
            source = int(order[k % len(order)])
            indices.append(source)
            views.append(int(orders[source, (k // len(order)) % 5]))
    return np.asarray(indices, dtype=np.int32), np.asarray(views, dtype=np.uint8)


def metrics(truth, probabilities):
    predictions = probabilities.argmax(1)
    report = classification_report(truth, predictions, labels=range(4), target_names=CLASSES,
                                   output_dict=True, zero_division=0)
    return {"macro_f1": float(f1_score(truth, predictions, labels=range(4), average="macro", zero_division=0)),
            "accuracy": float(np.mean(truth == predictions)),
            "per_class": {name: report[name] for name in CLASSES},
            "confusion_matrix": confusion_matrix(truth, predictions, labels=range(4)).tolist()}


def select_scheme(summary):
    highest = summary.validation_macro_f1_mean.max()
    close = summary.loc[summary.validation_macro_f1_mean >= highest - TOLERANCE]
    return close.sort_values(["entries_per_cycle", "validation_macro_f1_std", "scheme"]).iloc[0].scheme


class Comparison:
    def __init__(self, output_root=None):
        if not torch.cuda.is_available():
            raise RuntimeError("This experiment requires CUDA.")
        torch.set_num_threads(2)
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False
        torch.backends.cudnn.allow_tf32 = False
        torch.backends.cuda.matmul.allow_tf32 = False
        torch.set_float32_matmul_precision("highest")
        self.device = torch.device("cuda")
        output_root = Path(output_root).resolve() if output_root is not None else ROOT / "results/dataset_handling_comparison"
        self.directory = output_root / "runs" / datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ")
        self.directory.mkdir(parents=True, exist_ok=False)
        self.started = time.perf_counter()
        self.records, self.initial_hashes, self.cache = [], {}, {}
        self.mean = torch.tensor((.485, .456, .406), device=self.device).view(1, 3, 1, 1)
        self.std = torch.tensor((.229, .224, .225), device=self.device).view(1, 3, 1, 1)
        self.status("preflight")

    def status(self, phase, **extra):
        write_json(self.directory / "status.json", {"phase": phase, "utc": datetime.now(timezone.utc).isoformat(),
                                                    "completed_training_runs": len(self.records), **extra})

    def clock(self):
        torch.cuda.synchronize()
        return time.perf_counter()

    def normalize(self, tensor):
        return tensor.to(self.device, dtype=torch.float32).div_(255).sub_(self.mean).div_(self.std)

    def prepare(self):
        assert hashlib.sha256(SPLIT.read_bytes()).hexdigest() == SPLIT_SHA256
        frame = pd.read_csv(SPLIT)
        assert not frame[["path", "class", "source_group", "split"]].isna().any().any()
        assert not frame.path.duplicated().any()
        assert not frame.groupby("source_group").split.nunique().gt(1).any()
        assert frame.split.value_counts().to_dict() == {"train": 2654, "test": 772, "validation": 674}
        actual = {p.relative_to(DATA).as_posix() for name in CLASSES for p in (DATA / name).glob("*.png")}
        assert actual == set(frame.path)
        self.rows = {split: frame.loc[frame.split == split].reset_index(drop=True)
                     for split in ("train", "validation", "test")}
        self.labels = {split: rows["class"].map(dict(zip(CLASSES, range(4)))).to_numpy()
                       for split, rows in self.rows.items()}
        assert np.bincount(self.labels["train"], minlength=4).tolist() == list(COUNTS)
        shutil.copyfile(SPLIT, self.directory / "split_manifest.csv")
        self.images = {}
        audit = []
        for split, rows in self.rows.items():
            self.images[split] = []
            for row_index, row in enumerate(rows.itertuples(index=False)):
                assert Path(row.path).parts[0] == rows.iloc[row_index]["class"] and ".." not in Path(row.path).parts
                path = DATA / row.path
                with Image.open(path) as source:
                    source.load()
                    assert source.size == (224, 224) and source.mode == "RGB", str(path)
                    self.images[split].append(source.copy())
                audit.append({"path": row.path, "split": split, "sha256": hashlib.sha256(path.read_bytes()).hexdigest()})
        pd.DataFrame(audit).to_csv(self.directory / "input_audit.csv", index=False)
        split_counts = frame.groupby(["split", "class"]).size().unstack().reindex(columns=CLASSES)
        split_counts.to_csv(self.directory / "original_counts.csv")
        self.config = {
            "classes": list(CLASSES), "seeds": list(SEEDS), "schemes": list(SCHEMES),
            "split_reference": str(SPLIT), "split_sha256": SPLIT_SHA256, "data_dir": str(DATA),
            "image_size": 224, "resize": "existing Bilinear RGB images; never resized again",
            "normalization_mean": [.485, .456, .406], "normalization_std": [.229, .224, .225],
            "pretrained_weights": "EfficientNet_B0_Weights.IMAGENET1K_V1",
            "backbone": "EfficientNet-B0; frozen parameters and BatchNorm buffers; eval mode",
            "classifier": "Dropout(0.2), Linear(1280,4)", "optimizer": "Adam", "learning_rate": .001,
            "batch_size": BATCH, "loss": "unweighted cross entropy", "epochs": EPOCHS,
            "matched_updates": MATCHED_UPDATES, "matched_validation_interval": INTERVAL,
            "views": list(VIEWS), "evaluation": "one float32 softmax probability vector per original; no test-time augmentation",
            "evaluation_views": ["original"], "augment_train_only": True,
            "training_augmentation": "one seeded fixed manifest per scheme/seed; hard original only; five nonidentity views cycled",
            "rng": {"entries": "SeedSequence([seed,101]); PCG64", "shuffle": "SeedSequence([seed,cycle,202]); PCG64", "dropout": "torch.manual_seed(seed) via model initialization"},
            "selection_tolerance": TOLERANCE, "checkpoint_selection": "highest validation original-only macro-F1; earliest on exact ties",
            "selection": "within 0.005 of maximum mean, lowest entries/cycle, then lowest std",
            "feature_cache": "float32 output of frozen features + avgpool + flatten; classifier dropout and Adam remain active",
            "tf32": False, "automatic_mixed_precision": False,
            "timing": "shared extraction separately; training-loop times include head optimization and validation, not repeated backbone forwards",
            "test_policy": "test probabilities only after validation-only selection; three selected primary checkpoints",
            "historical_test_access": True, "python": platform.python_version(), "torch": str(torch.__version__),
            "gpu": torch.cuda.get_device_name(), "torch_threads": torch.get_num_threads(),
            "script_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        }
        self.config.update(dataset_provenance())
        write_json(self.directory / "config.json", self.config)
        shutil.copy2(_DATASET_ROOT / "dataset_protocol.py", self.directory / "executed_dataset_protocol.py")
        shutil.copyfile(Path(__file__), self.directory / "executed_runner.py")
        shutil.copyfile(Path(__file__).with_name("augmentation_comparison.py"), self.directory / "executed_helpers.py")
        shutil.copyfile(Path(__file__).with_name("original_only_reports.py"), self.directory / "executed_reports.py")
        manifests = self.directory / "manifests"
        manifests.mkdir()
        summaries = []
        self.entries = {}
        for seed in SEEDS:
            previous = None
            for scheme in SCHEMES:
                indices, views = training_entries(self.labels["train"], seed, scheme)
                repeated = training_entries(self.labels["train"], seed, scheme)
                assert all(np.array_equal(a, b) for a, b in zip((indices, views), repeated))
                assert len(indices) == TOTALS[scheme] and np.unique(indices).size == 2654
                assert not views[self.labels["train"][indices] == 0].any()
                pairs = Counter(zip(indices.tolist(), views.tolist()))
                expected = [1746] * 4 if scheme == "B" else [1746, *[n * int(scheme[1]) for n in COUNTS[1:]]]
                assert np.bincount(self.labels["train"][indices], minlength=4).tolist() == expected
                if scheme.startswith("U"):
                    assert previous is None or all(pairs[p] >= n for p, n in previous.items())
                    previous = pairs
                rows = self.rows["train"].iloc[indices].reset_index(drop=True).copy()
                rows.insert(0, "original_index", indices)
                rows.insert(0, "entry_id", np.arange(len(rows)))
                rows["view_id"], rows["view"] = views, [VIEWS[v] for v in views]
                rows.to_csv(manifests / f"{scheme}_seed{seed}.csv", index=False)
                self.entries[seed, scheme] = indices, views
                summaries.append({"scheme": scheme, "seed": seed, "original_images": 2654,
                                  "entries_per_cycle": len(indices), "unique_source_view_pairs": len(pairs),
                                  "repeated_source_view_entries": len(indices) - len(pairs),
                                  **dict(zip(CLASSES, expected)), "manifest_sha256": digest_arrays(indices, views)})
        pd.DataFrame(summaries).to_csv(self.directory / "training_manifest_summary.csv", index=False)
        for split in ("validation", "test"):
            rows = self.rows[split].iloc[np.repeat(np.arange(len(self.rows[split])), 1)].reset_index(drop=True).copy()
            rows.insert(0, "original_index", np.repeat(np.arange(len(self.rows[split])), 1))
            rows["view_id"] = np.tile(np.arange(1), len(self.rows[split]))
            rows["view"] = rows.view_id.map(dict(enumerate(VIEWS)))
            assert rows.groupby("path").view_id.apply(list).map(lambda x: x == [0]).all()
            rows.to_csv(manifests / f"{split}_originals.csv", index=False)
        self.preview()
        self.status("preflight_passed")
        print(f"Preflight passed. Output: {self.directory}", flush=True)

    def preview(self):
        import matplotlib.pyplot as plt
        figure, axes = plt.subplots(4, 6, figsize=(12, 8))
        for label in range(4):
            image = self.images["train"][int(np.flatnonzero(self.labels["train"] == label)[0])]
            for view in range(6):
                if label == 0 and view != 0:
                    axes[label, view].text(.5, .5, "Not used", ha="center", va="center")
                else:
                    axes[label, view].imshow(apply_view(image, view))
                axes[label, view].set_xticks([])
                axes[label, view].set_yticks([])
                if label == 0:
                    axes[label, view].set_title(VIEWS[view], fontsize=8)
                if view == 0:
                    axes[label, view].set_ylabel(CLASSES[label])
        figure.tight_layout()
        figure.savefig(self.directory / "augmentation_preview.png", dpi=130)
        plt.close(figure)

    def extract(self, split):
        self.status("extracting_features", split=split)
        model = build_model(42, self.device)
        model.eval()
        result = torch.full((len(self.rows[split]), 6 if split == "train" else 1, 1280), float("nan"), device=self.device)
        pairs = [(i, view) for i in range(len(self.rows[split]))
                 for view in (range(6) if split == "train" and self.labels[split][i] != 0 else (0,))]
        started = self.clock()
        with torch.inference_mode():
            for offset in range(0, len(pairs), BATCH):
                batch = pairs[offset:offset + BATCH]
                inputs = self.normalize(torch.stack([pil_to_tensor(apply_view(self.images[split][i], v)) for i, v in batch]))
                features = model.avgpool(model.features(inputs)).flatten(1)
                if offset == 0:
                    direct = model(inputs)
                    cached = model.classifier(features)
                    assert torch.allclose(direct, cached, atol=1e-6, rtol=1e-5)
                result[[i for i, _ in batch], [v for _, v in batch]] = features
                if offset % (BATCH * 50) == 0:
                    print(f"Features {split}: {offset}/{len(pairs)}", flush=True)
        seconds = self.clock() - started
        self.cache[split] = result
        folder = self.directory / "features"
        folder.mkdir(exist_ok=True)
        np.save(folder / f"{split}.npy", result.cpu().numpy())
        write_json(folder / f"{split}.json", {"seconds": seconds, "computed_views": len(pairs),
                    "unused_train_hard_views": "NaN; never read", "direct_logits_match_cached": True,
                    "frozen_backbone_sha256": state_hash(model.features.state_dict()),
                    "data_identity_sha256": dataset_provenance()["data_identity_sha256"],
                    "array_sha256": file_hash(folder / f"{split}.npy")})
        del model
        print(f"Features {split} complete: {seconds:.1f}s", flush=True)

    @torch.inference_mode()
    def evaluate(self, model, split, folder=None):
        model.eval()
        features = self.cache[split].reshape(-1, 1280)
        probabilities = torch.cat([model.classifier(x).softmax(1) for x in features.split(1024)]).cpu().numpy().reshape(-1, 1, 4)
        means = probabilities[:, 0].astype(np.float64)
        truth = self.labels[split]
        scores = {"original": metrics(truth, means), "single_view": metrics(truth, probabilities[:, 0]),
                  "original_images": len(truth), "view_count": int(len(truth))}
        if folder is not None:
            base = self.rows[split]
            versions = base.iloc[np.repeat(np.arange(len(base)), 1)].reset_index(drop=True).copy()
            versions.insert(0, "original_index", np.repeat(np.arange(len(base)), 1))
            versions["view_id"] = np.tile(np.arange(1), len(base))
            versions["view"] = versions.view_id.map(dict(enumerate(VIEWS)))
            # Preserve each float32 probability exactly when read as float64 from CSV.
            versions[[f"p_{name}" for name in CLASSES]] = probabilities.astype(np.float64).reshape(-1, 4)
            versions.to_csv(folder / f"{split}_view_probabilities.csv", index=False)
            originals = base.copy()
            originals[[f"p_{name}" for name in CLASSES]] = means
            originals["prediction"] = [CLASSES[x] for x in means.argmax(1)]
            originals["single_view_prediction"] = [CLASSES[x] for x in probabilities[:, 0].argmax(1)]
            originals.to_csv(folder / f"{split}_original_predictions.csv", index=False)
            pd.DataFrame(scores["original"]["confusion_matrix"], index=CLASSES, columns=CLASSES).to_csv(folder / f"{split}_confusion_matrix.csv")
        return scores

    def train(self, scheme, seed, phase):
        folder = self.directory / phase / scheme / f"seed{seed}"
        folder.mkdir(parents=True, exist_ok=False)
        model = build_model(seed, self.device)
        initial_hash, frozen_hash = state_hash(model.state_dict()), state_hash(model.features.state_dict())
        assert self.initial_hashes.setdefault(seed, initial_hash) == initial_hash
        head_before = state_hash(model.classifier.state_dict())
        optimizer = torch.optim.Adam(model.classifier.parameters(), lr=.001)
        indices, views = self.entries[seed, scheme]
        features = self.cache["train"][indices.astype(np.int64), views.astype(np.int64)]
        assert torch.isfinite(features).all()
        labels = torch.tensor(self.labels["train"][indices], dtype=torch.long, device=self.device)
        limit = EPOCHS * int(np.ceil(len(indices) / BATCH)) if phase == "primary" else MATCHED_UPDATES
        interval = int(np.ceil(len(indices) / BATCH)) if phase == "primary" else INTERVAL
        updates, reads, cycle, best_score, best_step = 0, 0, 0, -1., 0
        history, schedule = [], []
        best_head = None
        started = self.clock()
        while updates < limit:
            cycle += 1
            order = np.random.default_rng(np.random.SeedSequence([seed, cycle, 202])).permutation(len(indices)).astype(np.int32)
            schedule.append(order)
            for offset in range(0, len(order), BATCH):
                model.eval()
                model.classifier.train()
                positions = torch.as_tensor(order[offset:offset + BATCH].astype(np.int64), device=self.device)
                optimizer.zero_grad(set_to_none=True)
                loss = nn.functional.cross_entropy(model.classifier(features[positions]), labels[positions])
                if not torch.isfinite(loss):
                    raise RuntimeError(f"Nonfinite loss: {phase}/{scheme}/{seed}")
                loss.backward()
                optimizer.step()
                reads += len(positions)
                updates += 1
                if updates % interval == 0:
                    score = self.evaluate(model, "validation")["original"]["macro_f1"]
                    if score > best_score:
                        best_score, best_step = score, updates
                        best_head = {k: v.detach().cpu().clone() for k, v in model.classifier.state_dict().items()}
                    history.append({"validation_index": len(history) + 1, "cycle": cycle, "updates": updates,
                                    "train_reads": reads, "validation_macro_f1": score,
                                    "last_batch_loss": float(loss.item()), "elapsed_seconds": self.clock() - started})
                    self.status("training", phase_name=phase, scheme=scheme, seed=seed, updates=updates,
                                validation_macro_f1=score)
                    print(f"{phase} {scheme} seed{seed} check{len(history):02d}/15 updates={updates} val={score:.6f}", flush=True)
                if updates == limit:
                    break
        seconds = self.clock() - started
        assert len(history) == 15
        assert state_hash(model.features.state_dict()) == frozen_hash
        assert all(not m.training for m in model.features.modules())
        assert all(p.grad is None for p in model.features.parameters())
        assert state_hash(model.classifier.state_dict()) != head_before
        model.classifier.load_state_dict(best_head)
        validation = self.evaluate(model, "validation", folder)
        assert validation["original"]["macro_f1"] == best_score
        # Independently rerun a complete original-only original directly through the image model.
        model.eval()
        with torch.inference_mode():
            image = self.images["validation"][0]
            inputs = self.normalize(torch.stack([pil_to_tensor(image)]))
            direct = model(inputs).softmax(1)
            cached = model.classifier(self.cache["validation"][0]).softmax(1)
            difference = float((direct - cached).abs().max().item())
            assert torch.allclose(direct, cached, rtol=1e-4, atol=1e-5), difference
        pd.DataFrame(history).to_csv(folder / "history.csv", index=False)
        np.savez_compressed(folder / "shuffle_orders.npz", **{f"cycle{i+1}": x for i, x in enumerate(schedule)})
        checkpoint = {"state_dict": {k: v.detach().cpu() for k, v in model.state_dict().items()},
                      "classes": list(CLASSES), "scheme": scheme, "seed": seed, "phase": phase,
                      "best_updates": best_step, "validation_macro_f1": best_score, "config": self.config}
        torch.save(checkpoint, folder / "best.pt")
        reloaded = torch.load(folder / "best.pt", map_location="cpu", weights_only=True)
        assert state_hash(reloaded["state_dict"]) == state_hash(checkpoint["state_dict"])
        result = {"scheme": scheme, "seed": seed, "phase": phase,
                  "entries_per_cycle": len(indices), "train_reads": reads, "train_updates": updates,
                  "validation": validation, "best_updates": best_step, "training_loop_seconds": seconds,
                  "initial_model_sha256": initial_hash, "frozen_backbone_sha256": frozen_hash,
                  "frozen_backbone_unchanged": True, "classifier_updated": True,
                  "direct_cached_max_probability_difference": difference,
                  "manifest_sha256": digest_arrays(indices, views),
                  "shuffle_sha256": digest_arrays(*schedule),
                  "checkpoint": str((folder / "best.pt").relative_to(self.directory))}
        write_json(folder / "result.json", result)
        self.records.append(result)
        del model, optimizer, features
        return result

    def summary(self, records, filename):
        table = pd.DataFrame([{"scheme": r["scheme"], "seed": r["seed"],
                               "validation_macro_f1": r["validation"]["original"]["macro_f1"],
                               "single_view_macro_f1": r["validation"]["single_view"]["macro_f1"],
                               "entries_per_cycle": r["entries_per_cycle"], "train_updates": r["train_updates"],
                               "train_reads": r["train_reads"], "seconds": r["training_loop_seconds"]}
                              for r in records])
        table.to_csv(self.directory / filename.replace("summary", "runs"), index=False)
        result = table.groupby("scheme", sort=False).agg(
            validation_macro_f1_mean=("validation_macro_f1", "mean"),
            validation_macro_f1_std=("validation_macro_f1", "std"),
            single_view_macro_f1_mean=("single_view_macro_f1", "mean"),
            entries_per_cycle=("entries_per_cycle", "first"),
            train_updates_mean=("train_updates", "mean"), train_reads_mean=("train_reads", "mean"),
            seconds_mean=("seconds", "mean")).reset_index()
        result.to_csv(self.directory / filename, index=False)
        return result

    def run(self):
        self.prepare()
        self.extract("train")
        self.extract("validation")
        for seed in SEEDS:
            for scheme in SCHEMES:
                self.train(scheme, seed, "primary")
        primary = self.summary(self.records, "primary_summary.csv")
        chosen = select_scheme(primary)
        best_u = primary.loc[primary.scheme.isin(("U2", "U3", "U4", "U5"))].sort_values(
            ["validation_macro_f1_mean", "entries_per_cycle"], ascending=[False, True]).iloc[0].scheme
        selection = {"selected_scheme": chosen, "best_augmented_unbalanced": best_u,
                     "selection_uses_test": False, "selection_basis": "primary 15-cycle original-only validation",
                     "matched_schemes": ["U1", best_u, "B"]}
        write_json(self.directory / "selection.json", selection)
        for seed in SEEDS:
            for scheme in ("U1", best_u):
                self.train(scheme, seed, "matched")
        balanced = [r for r in self.records if r["phase"] == "primary" and r["scheme"] == "B"]
        assert all(r["train_updates"] == MATCHED_UPDATES for r in balanced)
        for seed in SEEDS:
            history = pd.read_csv(self.directory / "primary/B" / f"seed{seed}/history.csv")
            assert history.updates.tolist() == list(range(INTERVAL, MATCHED_UPDATES + 1, INTERVAL))
        matched = self.summary([r for r in self.records if r["phase"] == "matched"] + balanced, "matched_summary.csv")
        selection["balanced_reuse_verified"] = True
        selection["matched_ranking_reversal"] = any(
            np.sign(float(primary.set_index("scheme").loc[a, "validation_macro_f1_mean"] - primary.set_index("scheme").loc[b, "validation_macro_f1_mean"])) !=
            np.sign(float(matched.set_index("scheme").loc[a, "validation_macro_f1_mean"] - matched.set_index("scheme").loc[b, "validation_macro_f1_mean"]))
            for a, b in (("U1", best_u), ("U1", "B"), (best_u, "B")))
        write_json(self.directory / "selection.json", selection)
        locked = [self.directory / name for name in ("selection.json", "primary_summary.csv", "matched_summary.csv")]
        locked += list(self.directory.glob("*/**/best.pt")) + list(self.directory.glob("*/**/result.json"))
        write_json(self.directory / "evaluation_lock.json", {
            "utc": datetime.now(timezone.utc).isoformat(), "test_evaluations_before_lock": 0,
            "files": {str(p.relative_to(self.directory)): hashlib.sha256(p.read_bytes()).hexdigest() for p in locked}})
        self.status("selection_locked", **selection)
        self.extract("test")
        tests = []
        for seed in SEEDS:
            model = build_model(seed, self.device)
            folder = self.directory / "primary" / chosen / f"seed{seed}"
            saved = torch.load(folder / "best.pt", map_location=self.device, weights_only=True)
            model.load_state_dict(saved["state_dict"])
            scores = self.evaluate(model, "test", folder)
            write_json(folder / "test_metrics.json", scores)
            tests.append({"seed": seed, "macro_f1": scores["original"]["macro_f1"],
                          "single_view_macro_f1": scores["single_view"]["macro_f1"]})
            del model
        pd.DataFrame(tests).to_csv(self.directory / "selected_test_results.csv", index=False)
        self.report(primary, matched, selection, tests)
        self.status("checking", **selection)
        check_run(self.directory)
        from original_only_reports import write_report
        write_report(self.directory, "5.1")
        self.status("complete", **selection, total_elapsed_seconds=time.perf_counter() - self.started)
        parent = self.directory.parents[1]
        write_json(parent / "latest_run.json", {"directory": str(self.directory), **selection})
        print(f"COMPLETE: {self.directory}\nSelected: {chosen}", flush=True)

    def report(self, primary, matched, selection, tests):
        import matplotlib.pyplot as plt
        class_rows = []
        for path in self.directory.glob("*/**/result.json"):
            result = json.loads(path.read_text(encoding="utf-8"))
            for split in ("validation", "test"):
                if split == "test":
                    test_path = path.parent / "test_metrics.json"
                    if not test_path.exists():
                        continue
                    scores = json.loads(test_path.read_text(encoding="utf-8"))
                else:
                    scores = result["validation"]
                for kind in ("original", "single_view"):
                    for label in CLASSES:
                        class_rows.append({"phase": result["phase"], "scheme": result["scheme"],
                                           "seed": result["seed"], "split": split, "evaluation": kind,
                                           "class": label, **scores[kind]["per_class"][label]})
        class_runs = pd.DataFrame(class_rows)
        class_runs.to_csv(self.directory / "per_class_runs.csv", index=False)
        class_summary = class_runs.groupby(["phase", "scheme", "split", "evaluation", "class"]).agg(
            precision_mean=("precision", "mean"), recall_mean=("recall", "mean"),
            f1_mean=("f1-score", "mean"), f1_std=("f1-score", "std"), original_support=("support", "first")).reset_index()
        class_summary.to_csv(self.directory / "per_class_summary.csv", index=False)
        test_classes = class_summary.loc[(class_summary.phase == "primary") & (class_summary.split == "test") & (class_summary.evaluation == "original")].set_index("class").reindex(CLASSES)
        class_table = ["| 类别 | Precision均值 | Recall均值 | F1均值±标准差 | 原图数 |",
                       "|---|---:|---:|---:|---:|"]
        for label, row in test_classes.iterrows():
            class_table.append(f"| {label} | {row.precision_mean:.6f} | {row.recall_mean:.6f} | {row.f1_mean:.6f} ± {row.f1_std:.6f} | {row.original_support:.0f} |")
        fig, axes = plt.subplots(1, 2, figsize=(12, 4))
        for ax, table, title in zip(axes, (primary, matched), ("15 training cycles", "3285 optimizer updates")):
            ax.bar(table.scheme, table.validation_macro_f1_mean, yerr=table.validation_macro_f1_std, capsize=4)
            ax.set_ylim(0, 1)
            ax.set_ylabel("Validation original-only macro-F1")
            ax.set_title(title)
        fig.tight_layout()
        fig.savefig(self.directory / "comparison.png", dpi=160)
        plt.close(fig)
        counts = pd.read_csv(self.directory / "training_manifest_summary.csv")
        feature_seconds = {split: json.loads((self.directory / "features" / f"{split}.json").read_text())["seconds"]
                           for split in ("train", "validation", "test")}
        def table_text(frame):
            lines = ["| 方案 | 验证Macro-F1（均值±标准差） | 单版本验证均分 | 每轮条目 | 平均更新数 | 分类层训练与验证秒数 |",
                     "|---|---:|---:|---:|---:|---:|"]
            for row in frame.itertuples(index=False):
                lines.append(f"| {row.scheme} | {row.validation_macro_f1_mean:.6f} ± {row.validation_macro_f1_std:.6f} | {row.single_view_macro_f1_mean:.6f} | {row.entries_per_cycle} | {row.train_updates_mean:.0f} | {row.seconds_mean:.2f} |")
            return "\n".join(lines)
        test_frame = pd.DataFrame(tests)
        lines = ["# 数据集处理对比实验报告", "", f"实验目录：`{self.directory.name}`", "",
                 f"## 推荐结果\n\n按预先固定的15轮规则，推荐 **{selection['selected_scheme']}**。最佳不平衡增强候选为 **{selection['best_augmented_unbalanced']}**。",
                 "选择依据为三个种子的平均原图验证Macro-F1；距离最高均分不超过0.005时优先选择条目较少者，再比较标准差。容差是实用选择规则，不代表统计等效。",
                 "\n## 固定条件\n\nEfficientNet-B0，ImageNet预训练，冻结骨干参数和BatchNorm缓冲区；分类层Dropout(0.2)+Linear(1280,4)。Adam、学习率0.001、batch size 32、未加权交叉熵。种子42、43、44。沿用Bilinear 224×224 RGB与ImageNet归一化。",
                 "每张少数类原图的变换顺序由种子固定；U2—U5具有包含关系。B将新增条目均匀分配给原图并循环使用五种非原始变换。Hard训练时只使用原图。每轮仅重新打乱条目顺序。",
                 "\n## 仅原图评估\n\n只增强训练集。验证674张、测试772张原图均不旋转、不翻转，每张图片只有一次预测。Foam分别为38张和28张。RGB、Bilinear 224×224及ImageNet归一化保持不变。",
                 "原图验证Macro-F1用于权重和方案选择。所有方案共用相同的原图评估清单，不进行测试时增强或多版本汇总。",
                 "\n## 15轮结果\n", table_text(primary), "\n## 相同更新次数复核\n", table_text(matched),
                 f"\n三组统一4590次更新、每219次验证。B的三次primary训练时点完全相同，已核验并复用；另有六次重新初始化的matched训练。存在配对均分排名反转：**{selection['matched_ranking_reversal']}**。若发生反转，说明结论依赖预算；推荐仍按预定15轮规则，不使用测试成绩改变选择。",
                 "\n## 选定方案的测试结果\n",
                 f"仅评估推荐方案的三个primary最佳权重。原图测试Macro-F1：**{test_frame.macro_f1.mean():.6f} ± {test_frame.macro_f1.std():.6f}**。测试不参与方案或权重选择。",
                 "\n".join(class_table),
                 "全部方案的逐种子类别指标见`per_class_runs.csv`，均值与样本标准差见`per_class_summary.csv`。各运行目录另存混淆矩阵。",
                 "\n## 原图、增强版本与重复条目\n",
                 "| 方案 | 训练原图数 | 每轮条目 | 不同原图-变换组合 | 重复组合条目 |", "|---|---:|---:|---:|---:|"]
        count_table_start = len(lines) - 2
        for row in counts.loc[counts.seed == 42].itertuples(index=False):
            lines.append(f"| {row.scheme} | {row.original_images} | {row.entries_per_cycle} | {row.unique_source_view_pairs} | {row.repeated_source_view_entries} |")
        lines[count_table_start:] = ["\n".join(lines[count_table_start:])]
        lines += ["\n组合数指原图ID与变换ID的不同组合，不保证像素级不同；旋转对称图片可能得到相同像素。训练原图仍为3349张，同一来源的原图之间也可能相关。",
                  "\n## 特征缓存与耗时\n",
                  f"冻结骨干的特征预先计算，训练仍逐batch执行分类层Dropout、交叉熵反传及Adam更新。训练特征提取{feature_seconds['train']:.2f}秒，验证特征提取{feature_seconds['validation']:.2f}秒，选定后测试提取{feature_seconds['test']:.2f}秒。",
                  "直接图片推理与缓存特征推理已进行概率数值核对。运行时显式禁止自动混合精度；缓存为float32。计时表为分类层训练与验证时间，不能与历史完整骨干前向训练耗时直接比较。相同步数仍可能因末批大小不同而读取不同图片数，详见runs表。",
                  "\n## 局限与检查\n\n只有一次固定来源分组划分；三个训练种子不能替代独立划分。Foam验证原图来自1个来源组，测试来自2个来源组。现有来源分组部分由文件名推导，不保证完全恢复真实独立来源。测试集在历史实验中已被查看，不能声称是从未接触的最终独立测试集。训练增强不能增加独立原图证据，也不保证提升成绩。",
                  "每次训练后检查骨干参数和BatchNorm状态不变、分类层更新；核对初始权重一致、条目可复现、各集合来源互斥。独立验收程序从保存的逐版本概率重算原图预测、指标及选择，并重载全部24份权重。",
                  "\n## 文件说明\n\n`manifests/`为固定条目清单；`features/`为冻结特征；`primary/`为18次主实验；`matched/`为6次补充训练。各运行保留完整最佳权重、训练历史、打乱顺序、逐版本概率及原图汇总预测。`selection.json`记录验证选择，`acceptance.json`记录验收结果。"]
        (self.directory / "REPORT_ZH.md").write_text("\n\n".join(lines) + "\n", encoding="utf-8")


def check_run(directory):
    """Read-only scientific acceptance checks (writes only its acceptance receipt)."""
    directory = Path(directory)
    assert hashlib.sha256((directory / "split_manifest.csv").read_bytes()).hexdigest() == SPLIT_SHA256
    frame = pd.read_csv(directory / "split_manifest.csv")
    assert not frame.groupby("source_group").split.nunique().gt(1).any()
    config = json.loads((directory / "config.json").read_text(encoding="utf-8"))
    assert config["augment_train_only"] and config["evaluation_views"] == ["original"]
    for split in ("validation", "test"):
        check_original_manifest(directory, frame, split)
    lock = json.loads((directory / "evaluation_lock.json").read_text(encoding="utf-8"))
    assert lock["test_evaluations_before_lock"] == 0
    for relative, digest in lock["files"].items():
        assert hashlib.sha256((directory / relative).read_bytes()).hexdigest() == digest
    train = frame.loc[frame.split == "train"].reset_index(drop=True)
    labels = train["class"].map(dict(zip(CLASSES, range(4)))).to_numpy()
    for seed in SEEDS:
        for scheme in SCHEMES:
            manifest = pd.read_csv(directory / "manifests" / f"{scheme}_seed{seed}.csv")
            indices, views = training_entries(labels, seed, scheme)
            assert np.array_equal(manifest.original_index, indices)
            assert np.array_equal(manifest.view_id, views)
            assert manifest.path.tolist() == train.iloc[indices].path.tolist()
            assert manifest.source_group.tolist() == train.iloc[indices].source_group.tolist()
            assert manifest.split.eq("train").all()
    selection = json.loads((directory / "selection.json").read_text())
    records, hashes = [], {}
    for path in sorted(directory.glob("*/**/result.json")):
        result = json.loads(path.read_text())
        if "phase" not in result:
            continue
        records.append(result)
        seed, scheme, phase = result["seed"], result["scheme"], result["phase"]
        assert hashes.setdefault(seed, result["initial_model_sha256"]) == result["initial_model_sha256"]
        history = pd.read_csv(path.parent / "history.csv")
        assert len(history) == 15 and history.updates.iloc[-1] == result["train_updates"]
        best = history.iloc[history.validation_macro_f1.to_numpy().argmax()]
        assert int(best.updates) == result["best_updates"]
        assert result["classifier_updated"] and result["frozen_backbone_unchanged"]
        saved = torch.load(path.parent / "best.pt", map_location="cpu", weights_only=True)
        backbone = {k.removeprefix("features."): v for k, v in saved["state_dict"].items() if k.startswith("features.")}
        assert state_hash(backbone) == result["frozen_backbone_sha256"]
        assert saved["best_updates"] == result["best_updates"]
        assert saved["validation_macro_f1"] == result["validation"]["original"]["macro_f1"]
        intervals = int(np.ceil(TOTALS[scheme] / BATCH)) if phase == "primary" else INTERVAL
        assert history.updates.tolist() == list(range(intervals, intervals * 15 + 1, intervals))
        with np.load(path.parent / "shuffle_orders.npz") as schedules:
            order_list = []
            for cycle, key in enumerate(schedules.files, 1):
                actual = schedules[key]
                expected = np.random.default_rng(np.random.SeedSequence([seed, cycle, 202])).permutation(TOTALS[scheme]).astype(np.int32)
                assert np.array_equal(actual, expected)
                order_list.append(actual)
            assert digest_arrays(*order_list) == result["shuffle_sha256"]
        for split in ("validation", "test"):
            probability_file = path.parent / f"{split}_view_probabilities.csv"
            if split == "test" and not probability_file.exists():
                continue
            if split == "test":
                assert phase == "primary" and scheme == selection["selected_scheme"]
            versions = pd.read_csv(probability_file, float_precision="round_trip")
            originals = pd.read_csv(path.parent / f"{split}_original_predictions.csv", float_precision="round_trip")
            reference = frame.loc[frame.split == split].reset_index(drop=True)
            fixed = pd.read_csv(directory / "manifests" / f"{split}_originals.csv")
            assert versions[["path", "class", "source_group", "split", "view_id"]].equals(fixed[["path", "class", "source_group", "split", "view_id"]])
            assert originals.path.tolist() == reference.path.tolist()
            probs = versions[[f"p_{x}" for x in CLASSES]].to_numpy().reshape(-1, 1, 4)
            assert np.isfinite(probs).all() and (probs >= 0).all()
            assert np.allclose(probs.sum(2), 1., atol=1e-6)
            means = probs[:, 0]
            assert np.array_equal(means, originals[[f"p_{x}" for x in CLASSES]].to_numpy())
            truth = reference["class"].map(dict(zip(CLASSES, range(4)))).to_numpy()
            scores = result["validation"] if split == "validation" else json.loads((path.parent / "test_metrics.json").read_text())
            for kind, values in (("original", means), ("single_view", probs[:, 0])):
                recomputed = metrics(truth, values)
                assert recomputed == scores[kind]
            assert originals.prediction.tolist() == [CLASSES[x] for x in means.argmax(1)]
        del saved
    assert len(records) == 24
    assert {(r["scheme"], r["seed"]) for r in records if r["phase"] == "primary"} == {(s, seed) for s in SCHEMES for seed in SEEDS}
    assert {(r["scheme"], r["seed"]) for r in records if r["phase"] == "matched"} == {(s, seed) for s in ("U1", selection["best_augmented_unbalanced"]) for seed in SEEDS}
    summary = pd.read_csv(directory / "primary_summary.csv")
    for row in summary.itertuples(index=False):
        runs = [r for r in records if r["phase"] == "primary" and r["scheme"] == row.scheme]
        values = [r["validation"]["original"]["macro_f1"] for r in runs]
        assert np.isclose(np.mean(values), row.validation_macro_f1_mean, atol=1e-14, rtol=0)
        assert np.isclose(np.std(values, ddof=1), row.validation_macro_f1_std, atol=1e-14, rtol=0)
    assert select_scheme(summary) == selection["selected_scheme"]
    assert len(list(directory.glob("primary/*/seed*/test_metrics.json"))) == 3
    acceptance = {"passed": True, "augment_train_only": True, "evaluation_views": ["original"],
                  "validation_prediction_rows": 674, "test_prediction_rows": 772,
                  "training_runs": 24, "primary_runs": 18, "matched_new_runs": 6,
                  "balanced_primary_runs_reused": 3, "checkpoints_loaded": 24,
                  "selected_scheme": selection["selected_scheme"], "probabilities_reaggregated": True,
                  "split_sha256": SPLIT_SHA256}
    write_json(directory / "acceptance.json", acceptance)
    print(json.dumps(acceptance), flush=True)
    return acceptance


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    sys.stderr.reconfigure(encoding="utf-8")
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", type=Path, help="Verify an existing experiment without training")
    parser.add_argument("--output-root", type=Path, help="Write new runs beneath this folder; existing runs and README are preserved")
    args = parser.parse_args()
    if args.check:
        check_run(args.check)
    else:
        experiment = Comparison(output_root=args.output_root)
        try:
            experiment.run()
        except BaseException as error:
            experiment.status("failed", error=repr(error))
            raise
