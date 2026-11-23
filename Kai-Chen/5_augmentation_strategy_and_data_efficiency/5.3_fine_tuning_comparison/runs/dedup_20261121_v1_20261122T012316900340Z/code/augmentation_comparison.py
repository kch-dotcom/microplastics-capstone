"""Paired Hard-augmentation experiment; see the accompanying notebook."""

# Shared deduplicated data contract; recorded code snapshots resolve the same project root.
import sys
from pathlib import Path
_DATASET_ROOT = next(p for p in Path(__file__).resolve().parents if (p / "dataset_protocol.py").is_file())
if str(_DATASET_ROOT) not in sys.path:
    sys.path.insert(0, str(_DATASET_ROOT))
from dataset_protocol import (load_dataset, dataset_provenance, require_upstream, require_feature, project_root, file_hash)
_FRAME, CURRENT_DATA, CURRENT_RAW, CURRENT_MANIFEST, CURRENT_COUNTS = load_dataset()

from pathlib import Path
from datetime import datetime, timezone
import copy
import hashlib
import json
import platform
import random
import shutil
import time

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from PIL import Image
import PIL
import sklearn
from sklearn.metrics import classification_report, confusion_matrix, f1_score
import torch
from torch import nn
from torch.utils.data import DataLoader, Dataset
import torchvision
from torchvision.models import EfficientNet_B0_Weights, efficientnet_b0
from torchvision.transforms.functional import pil_to_tensor


CLASSES = ("hard", "line", "pellet", "foam")
COUNTS = CURRENT_COUNTS
SEEDS = (42, 43, 44)
EPOCHS, BATCH_SIZE, TARGET = 15, 32, max(COUNTS)
READS = len(CLASSES) * max(COUNTS)
UPDATES = (READS + BATCH_SIZE - 1) // BATCH_SIZE
SPLIT_SHA256 = file_hash(CURRENT_MANIFEST)
VIEWS = ("original", "rotate_90_ccw", "rotate_180_ccw", "rotate_270_ccw", "horizontal_flip", "vertical_flip")
PROBABILITIES = (.5, .1, .1, .1, .1, .1)
OPERATIONS = (None, Image.Transpose.ROTATE_90, Image.Transpose.ROTATE_180,
              Image.Transpose.ROTATE_270, Image.Transpose.FLIP_LEFT_RIGHT,
              Image.Transpose.FLIP_TOP_BOTTOM)


def write_json(path, value):
    Path(path).write_text(json.dumps(value, indent=2, ensure_ascii=False), encoding="utf-8")


def digest_arrays(*arrays):
    digest = hashlib.sha256()
    for array in arrays:
        array = np.asarray(array)
        digest.update(str((array.shape, array.dtype.str)).encode())
        digest.update(array.tobytes())
    return digest.hexdigest()


def state_hash(state):
    digest = hashlib.sha256()
    for name, tensor in state.items():
        digest.update(name.encode())
        value = tensor.detach().cpu().contiguous().numpy()
        digest.update(str((value.shape, value.dtype.str)).encode())
        digest.update(value.tobytes())
    return digest.hexdigest()


def apply_view(image, view):
    return image if view == 0 else image.transpose(OPERATIONS[int(view)])


def epoch_schedule(labels, seed, epoch):
    # Separate streams: replacement sampling, order, and per-read augmentation.
    sampling, ordering, augmentation = [
        np.random.default_rng(np.random.SeedSequence([seed, epoch, stream]))
        for stream in (0, 1, 2)
    ]
    parts = []
    for label in range(4):
        originals = np.flatnonzero(labels == label)
        extra = sampling.choice(originals, TARGET - len(originals), replace=True)
        parts.append(np.concatenate((originals, extra)))
    indices = ordering.permutation(np.concatenate(parts)).astype(np.int32)
    views = augmentation.choice(6, size=READS, p=PROBABILITIES).astype(np.uint8)
    return indices, views


class ReadDataset(Dataset):
    def __init__(self, images, labels, indices=None, views=None, strategy="A"):
        self.images, self.labels = images, labels
        self.indices = np.arange(len(labels)) if indices is None else indices
        self.views = np.zeros(len(self.indices), dtype=np.uint8) if views is None else views
        self.strategy = strategy

    def __len__(self):
        return len(self.indices)

    def __getitem__(self, position):
        index, view = int(self.indices[position]), int(self.views[position])
        label = int(self.labels[index])
        if self.strategy == "B" and label == 0:
            view = 0
        return pil_to_tensor(apply_view(self.images[index], view)), label


def make_loader(dataset, seed):
    # Explicit generator prevents DataLoader bookkeeping from consuming dropout RNG.
    return DataLoader(dataset, batch_size=BATCH_SIZE, shuffle=False, drop_last=False,
                      num_workers=0, pin_memory=True,
                      generator=torch.Generator().manual_seed(seed))


def build_model(seed, device):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    model = efficientnet_b0(weights=EfficientNet_B0_Weights.IMAGENET1K_V1)
    model.classifier[1] = nn.Linear(model.classifier[1].in_features, 4)
    model.requires_grad_(False)
    model.classifier.requires_grad_(True)
    return model.to(device)


class Experiment:
    def __init__(self, experiment_dir):
        self.experiment_dir = Path(experiment_dir).resolve()
        candidates = (self.experiment_dir, *self.experiment_dir.parents)
        self.root = next(p for p in candidates
                         if (p / "dataset_protocol.py").is_file())
        self.data_dir = CURRENT_DATA
        self.reference = CURRENT_MANIFEST
        self.device = torch.device("cuda")
        if not torch.cuda.is_available():
            raise RuntimeError("CUDA is required; no silent switch to CPU.")
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False
        self.mean = torch.tensor((.485, .456, .406), device=self.device).view(1, 3, 1, 1)
        self.std = torch.tensor((.229, .224, .225), device=self.device).view(1, 3, 1, 1)
        self.run_dir = self.experiment_dir / "runs" / datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ")
        self.run_dir.mkdir(parents=True, exist_ok=False)
        self.runs = []
        self.status("preflight")

    def status(self, phase, **kwargs):
        write_json(self.run_dir / "status.json", {
            "phase": phase, "updated_at": datetime.now(timezone.utc).isoformat(), **kwargs})

    def now(self):
        torch.cuda.synchronize(self.device)
        return time.perf_counter()

    def inputs(self, tensor):
        # Augmentation precedes conversion; batching normalization on GPU saves CPU work.
        return tensor.to(self.device, dtype=torch.float32, non_blocking=True).mul_(1 / 255).sub_(self.mean).div_(self.std)

    def prepare(self):
        if hashlib.sha256(self.reference.read_bytes()).hexdigest() != SPLIT_SHA256:
            raise RuntimeError("Historical split hash changed; stop before training.")
        self.frame = pd.read_csv(self.reference)
        frame = self.frame
        columns = ["path", "class", "source_group", "split"]
        assert set(columns) <= set(frame.columns)
        assert not frame[columns].isna().any().any()
        assert not frame.path.duplicated().any()
        assert set(frame["class"]) == set(CLASSES)
        assert frame.split.value_counts().to_dict() == {"train": 2654, "test": 772, "validation": 674}
        assert not frame.groupby("source_group").split.nunique().gt(1).any()
        actual = {p.relative_to(self.data_dir).as_posix()
                  for label in CLASSES for p in (self.data_dir / label).glob("*.png")}
        assert actual == set(frame.path), "Prepared image identities differ from historical split."
        for relative, label in frame[["path", "class"]].itertuples(index=False, name=None):
            parts = Path(relative).parts
            assert len(parts) == 2 and parts[0] == label and ".." not in parts
        self.rows = {split: frame.loc[frame.split == split].reset_index(drop=True)
                     for split in ("train", "validation")}
        assert self.rows["train"]["class"].value_counts().reindex(CLASSES).tolist() == list(COUNTS)
        self.labels = {split: rows["class"].map(dict(zip(CLASSES, range(4)))).to_numpy()
                       for split, rows in self.rows.items()}
        # Cache only original RGB training/validation images (~0.6 GB), never transformed copies.
        self.images = {"train": [], "validation": []}
        audit = []
        for relative, label, split in frame[["path", "class", "split"]].itertuples(index=False, name=None):
            path = self.data_dir / relative
            with Image.open(path) as source:
                source.load()
                if source.size != (224, 224):
                    raise ValueError(f"Expected existing 224x224 image; no resizing: {path}")
                if split in self.images:
                    self.images[split].append(source.convert("RGB"))
                audit.append({"path": relative, "class": label,
                              "split": split, "width": source.width, "height": source.height,
                              "source_mode": source.mode,
                              "sha256": hashlib.sha256(path.read_bytes()).hexdigest()})
        pd.DataFrame(audit).to_csv(self.run_dir / "input_audit.csv", index=False)
        shutil.copyfile(self.reference, self.run_dir / "split_manifest.csv")
        self.rows["train"].rename_axis("training_index").to_csv(self.run_dir / "training_index.csv")
        self.schedules = {}
        checks = []
        labels = self.labels["train"]
        for seed in SEEDS:
            pairs = [epoch_schedule(labels, seed, epoch) for epoch in range(1, EPOCHS + 1)]
            indices, views = map(np.stack, zip(*pairs))
            self.schedules[seed] = (indices, views)
            np.savez_compressed(self.run_dir / f"schedule_seed{seed}.npz", indices=indices, views=views)
            for epoch, (reads, marks) in enumerate(zip(indices, views), 1):
                assert len(reads) == READS and np.unique(reads).size == 2654
                assert np.array_equal(np.bincount(labels[reads], minlength=4), [TARGET] * 4)
                assert set(np.unique(marks)) == set(range(6))
                effective_b = marks.copy()
                effective_b[labels[reads] == 0] = 0
                minority = labels[reads] != 0
                assert np.array_equal(marks[minority], effective_b[minority])
                assert not effective_b[~minority].any()
                checks.append({"seed": seed, "epoch": epoch, "reads": len(reads),
                               "originals_covered": np.unique(reads).size,
                               "updates": int(np.ceil(len(reads) / BATCH_SIZE)),
                               "schedule_sha256": digest_arrays(reads, marks),
                               "minority_views_sha256": digest_arrays(reads[minority], marks[minority])})
            repeat = epoch_schedule(labels, seed, 1)
            assert all(np.array_equal(a, b) for a, b in zip(repeat, pairs[0]))
            assert not np.array_equal(indices[0], indices[1])
        pd.DataFrame(checks).to_csv(self.run_dir / "schedule_audit.csv", index=False)
        all_marks = np.concatenate([v.ravel() for _, v in self.schedules.values()])
        frequencies = np.bincount(all_marks, minlength=6) / len(all_marks)
        assert np.all(np.abs(frequencies - PROBABILITIES) < .01)
        self.validation_loader = make_loader(ReadDataset(self.images["validation"], self.labels["validation"]), 100)
        first = self.validation_loader.dataset[0][0]
        assert torch.equal(first, self.validation_loader.dataset[0][0])
        assert len(make_loader(ReadDataset(self.images["train"], labels,
                                         *[a[0] for a in self.schedules[42]]), 42)) == UPDATES
        self.preview()
        self.check_frozen_model()
        config = {
            "classes": CLASSES, "seeds": SEEDS, "strategies": {"A": "all classes", "B": "hard unchanged"},
            "image_size": 224, "data_dir": str(self.data_dir), "input_policy": "existing Bilinear RGB; never regenerate",
            "split_reference": str(self.reference), "split_sha256": SPLIT_SHA256,
            "split_counts": frame.split.value_counts().to_dict(),
            "original_training_counts": dict(zip(CLASSES, COUNTS)),
            "reads_per_class_per_epoch": TARGET, "reads_per_epoch": READS,
            "updates_per_epoch": UPDATES, "epochs": EPOCHS, "batch_size": BATCH_SIZE,
            "optimizer": "Adam", "learning_rate": .001, "loss": "unweighted cross entropy",
            "backbone": "EfficientNet-B0", "strategy": "Freeze; backbone including buffers in eval mode",
            "pretrained_weights": "EfficientNet_B0_Weights.IMAGENET1K_V1",
            "classifier": "Dropout(p=0.2), Linear(1280, 4)",
            "normalization_mean": [.485, .456, .406], "normalization_std": [.229, .224, .225],
            "views": VIEWS, "view_probabilities": PROBABILITIES,
            "observed_view_frequencies": frequencies.tolist(),
            "rng": {"algorithm": "numpy default_rng / PCG64 / SeedSequence([seed, epoch, stream])",
                    "streams": {"replacement_sampling": 0, "ordering": 1, "augmentation": 2},
                    "epoch_index": "1..15", "model_initialization": "torch seed=run seed",
                    "loader": "own torch Generator; shuffle=False; stored schedule defines order"},
            "checkpoint_selection": "highest validation macro F1, earliest epoch on exact ties",
            "strategy_selection": "highest unrounded mean validation macro F1; B on exact tie",
            "test_evaluation": False, "num_workers": 0, "torch_threads": torch.get_num_threads(),
            "normalization_execution": "uint8 batches transferred to GPU, float32 conversion and ImageNet normalization",
            "deterministic_cudnn": True, "cudnn_benchmark": False,
            "python": platform.python_version(), "torch": str(torch.__version__),
            "torchvision": str(torchvision.__version__), "numpy": np.__version__,
            "pandas": pd.__version__, "pillow": PIL.__version__, "sklearn": sklearn.__version__,
            "device": torch.cuda.get_device_name(0), "cuda": torch.version.cuda,
        }
        self.config = config
        write_json(self.run_dir / "config.json", config)
        write_json(self.run_dir / "preflight.json", {
            "passed": True, "images_checked": len(audit), "schedule_epochs_checked": len(checks),
            "validation_deterministic": True, "frozen_probe": self.frozen_probe,
            "observed_view_frequencies": dict(zip(VIEWS, frequencies.tolist()))})
        self.status("ready", planned_runs=6)
        print(f"Preflight passed: {len(audit)} images; 45 paired schedules.\nRun directory: {self.run_dir}", flush=True)
        return config

    def preview(self):
        fig, axes = plt.subplots(4, 6, figsize=(12, 8))
        for label in range(4):
            index = int(np.flatnonzero(self.labels["train"] == label)[0])
            original = self.images["train"][index]
            for view in range(6):
                image = apply_view(original, view)
                assert image.size == (224, 224) and image.mode == "RGB"
                axes[label, view].imshow(image)
                axes[label, view].set_xticks([])
                axes[label, view].set_yticks([])
                if label == 0:
                    axes[label, view].set_title(VIEWS[view], fontsize=9)
                if view == 0:
                    axes[label, view].set_ylabel(CLASSES[label])
            assert np.array_equal(np.asarray(original), np.asarray(apply_view(apply_view(original, 1), 3)))
            for view in (2, 4, 5):
                assert np.array_equal(np.asarray(original), np.asarray(apply_view(apply_view(original, view), view)))
        fig.tight_layout()
        fig.savefig(self.run_dir / "augmentation_preview.png", dpi=140)
        plt.close(fig)
        reads, marks = (a[0] for a in self.schedules[42])
        a = ReadDataset(self.images["train"], self.labels["train"], reads, marks, "A")
        b = ReadDataset(self.images["train"], self.labels["train"], reads, marks, "B")
        for label in range(4):
            position = int(np.flatnonzero((self.labels["train"][reads] == label) & (marks != 0))[0])
            ta, la = a[position]
            tb, lb = b[position]
            assert la == lb == label
            if label:
                assert torch.equal(ta, tb)
            else:
                assert torch.equal(tb, pil_to_tensor(self.images["train"][int(reads[position])]))
        # Same original can receive independently different view marks on repeated reads.
        assert any(len(set(marks[reads == i].tolist())) > 1
                   for i in np.flatnonzero(self.labels["train"] == 3)[:10])

    def check_frozen_model(self):
        model = build_model(42, self.device)
        model.eval()
        model.classifier.train()
        before = state_hash(model.features.state_dict())
        head_before = state_hash(model.classifier.state_dict())
        probe = make_loader(ReadDataset(self.images["train"], self.labels["train"]), 42)
        inputs, targets = next(iter(probe))
        optimizer = torch.optim.Adam(model.classifier.parameters(), lr=.001)
        loss = nn.CrossEntropyLoss()(model(self.inputs(inputs)), targets.to(self.device))
        loss.backward()
        optimizer.step()
        assert state_hash(model.features.state_dict()) == before
        assert state_hash(model.classifier.state_dict()) != head_before
        assert all(p.grad is None for p in model.features.parameters())
        assert all(not module.training for module in model.features.modules())
        self.frozen_probe = {"parameters_and_buffers_unchanged": True, "head_updated": True}
        del model, optimizer
        torch.cuda.empty_cache()

    def evaluate(self, model):
        model.eval()
        truth, predictions, numerator = [], [], 0.
        criterion = nn.CrossEntropyLoss()
        with torch.inference_mode():
            for images, targets in self.validation_loader:
                targets_gpu = targets.to(self.device, non_blocking=True)
                logits = model(self.inputs(images))
                numerator += criterion(logits, targets_gpu).item() * len(targets)
                truth.extend(targets.tolist())
                predictions.extend(logits.argmax(1).cpu().tolist())
        report = classification_report(truth, predictions, labels=list(range(4)),
                                       target_names=CLASSES, output_dict=True, zero_division=0)
        return {"loss": numerator / len(truth),
                "macro_f1": float(f1_score(truth, predictions, labels=list(range(4)), average="macro", zero_division=0)),
                "per_class": {label: report[label] for label in CLASSES},
                "confusion_matrix": confusion_matrix(truth, predictions, labels=list(range(4))).tolist(),
                "truth": truth, "predictions": predictions}

    def train_one(self, seed, strategy):
        assert seed in SEEDS and strategy in ("A", "B")
        assert not any(r["seed"] == seed and r["strategy"] == strategy for r in self.runs)
        destination = self.run_dir / strategy / f"seed{seed}"
        destination.mkdir(parents=True, exist_ok=False)
        model = build_model(seed, self.device)
        initial_hash = state_hash(model.state_dict())
        frozen_hash = state_hash(model.features.state_dict())
        counterpart = next((r for r in self.runs if r["seed"] == seed), None)
        if counterpart:
            assert initial_hash == counterpart["initial_model_sha256"]
        optimizer = torch.optim.Adam(model.classifier.parameters(), lr=.001)
        criterion = nn.CrossEntropyLoss()
        indices, views = self.schedules[seed]
        best_score, best_epoch, best_state = -1., 0, None
        history = []
        started = self.now()
        for epoch in range(1, EPOCHS + 1):
            epoch_started = self.now()
            model.eval()
            model.classifier.train()
            assert all(not module.training for module in model.features.modules())
            loader = make_loader(ReadDataset(self.images["train"], self.labels["train"],
                                             indices[epoch - 1], views[epoch - 1], strategy), seed)
            train_loss, seen, updates = 0., 0, 0
            for images, targets in loader:
                optimizer.zero_grad(set_to_none=True)
                logits = model(self.inputs(images))
                loss = criterion(logits, targets.to(self.device, non_blocking=True))
                if not torch.isfinite(loss):
                    raise RuntimeError(f"Nonfinite loss: {strategy}, seed={seed}, epoch={epoch}")
                loss.backward()
                optimizer.step()
                seen += len(targets)
                updates += 1
                train_loss += loss.item() * len(targets)
            train_seconds = self.now() - epoch_started
            assert seen == READS and updates == UPDATES
            validation_started = self.now()
            validation = self.evaluate(model)
            validation_seconds = self.now() - validation_started
            if validation["macro_f1"] > best_score:
                best_score, best_epoch = validation["macro_f1"], epoch
                best_state = copy.deepcopy(model.state_dict())
            history.append({"strategy": strategy, "seed": seed, "epoch": epoch,
                            "train_loss": train_loss / seen, "train_reads": seen,
                            "train_updates": updates, "validation_loss": validation["loss"],
                            "validation_macro_f1": validation["macro_f1"],
                            "train_seconds": train_seconds, "validation_seconds": validation_seconds,
                            "epoch_seconds": self.now() - epoch_started})
            pd.DataFrame(history).to_csv(destination / "history.csv", index=False)
            self.status("training", strategy=strategy, seed=seed, epoch=epoch,
                        validation_macro_f1=validation["macro_f1"], best_macro_f1=best_score,
                        completed_runs=len(self.runs))
            print(f"{strategy} seed={seed} epoch={epoch:02d}/15 val_macro_f1={validation['macro_f1']:.6f} "
                  f"best={best_score:.6f} seconds={history[-1]['epoch_seconds']:.1f}", flush=True)
        elapsed = self.now() - started
        assert state_hash(model.features.state_dict()) == frozen_hash
        assert all(p.grad is None for p in model.features.parameters())
        model.load_state_dict(best_state)
        validation = self.evaluate(model)
        assert validation["macro_f1"] == best_score
        checkpoint = destination / "best.pt"
        torch.save({"state_dict": {k: v.detach().cpu() for k, v in best_state.items()},
                    "classes": CLASSES, "model": "efficientnet_b0", "image_size": 224,
                    "seed": seed, "augmentation_strategy": strategy,
                    "best_epoch": best_epoch, "validation_macro_f1": best_score,
                    "split_sha256": SPLIT_SHA256, "config": self.config}, checkpoint)
        reloaded = torch.load(checkpoint, map_location="cpu", weights_only=True)
        assert state_hash(reloaded["state_dict"]) == state_hash(best_state)
        schedule_hash = digest_arrays(indices, views)
        if counterpart:
            assert schedule_hash == counterpart["schedule_sha256"]
        result = {"strategy": strategy, "seed": seed, "best_epoch": best_epoch,
                  "validation": validation, "training_loop_seconds": elapsed,
                  "initial_model_sha256": initial_hash, "frozen_backbone_sha256": frozen_hash,
                  "frozen_backbone_unchanged": True, "schedule_sha256": schedule_hash,
                  "checkpoint": str(checkpoint.relative_to(self.run_dir)),
                  "total_train_reads": READS * EPOCHS, "total_train_updates": UPDATES * EPOCHS}
        write_json(destination / "result.json", result)
        pd.DataFrame(validation["confusion_matrix"], index=CLASSES, columns=CLASSES).to_csv(destination / "validation_confusion_matrix.csv")
        pd.DataFrame({"path": self.rows["validation"].path,
                      "truth": [CLASSES[i] for i in validation["truth"]],
                      "prediction": [CLASSES[i] for i in validation["predictions"]]}).to_csv(destination / "validation_predictions.csv", index=False)
        self.runs.append(result)
        self.status("run_completed", completed_runs=len(self.runs), strategy=strategy, seed=seed)
        del model, optimizer, best_state
        torch.cuda.empty_cache()
        return {"strategy": strategy, "seed": seed, "best_epoch": best_epoch,
                "validation_macro_f1": best_score, "training_loop_seconds": elapsed}

    def summarize(self):
        assert {(r["strategy"], r["seed"]) for r in self.runs} == {(s, seed) for s in ("A", "B") for seed in SEEDS}
        results = pd.DataFrame([{
            "strategy": r["strategy"], "seed": r["seed"], "best_epoch": r["best_epoch"],
            "validation_macro_f1": r["validation"]["macro_f1"],
            "training_loop_seconds": r["training_loop_seconds"],
            "checkpoint": r["checkpoint"], "initial_model_sha256": r["initial_model_sha256"],
            "schedule_sha256": r["schedule_sha256"]} for r in self.runs])
        results.to_csv(self.run_dir / "validation_results.csv", index=False)
        summary = results.groupby("strategy").agg(
            macro_f1_mean=("validation_macro_f1", "mean"),
            macro_f1_std=("validation_macro_f1", "std"),
            seconds_mean=("training_loop_seconds", "mean"),
            seconds_std=("training_loop_seconds", "std"))
        paired = results.pivot(index="seed", columns="strategy", values="validation_macro_f1")
        paired["delta_A_minus_B"] = paired.A - paired.B
        assert np.isclose(paired.delta_A_minus_B.mean(), summary.loc["A", "macro_f1_mean"] - summary.loc["B", "macro_f1_mean"])
        selected = "A" if summary.loc["A", "macro_f1_mean"] > summary.loc["B", "macro_f1_mean"] else "B"
        unstable = bool((paired.delta_A_minus_B > 0).any() and (paired.delta_A_minus_B < 0).any())
        summary.to_csv(self.run_dir / "validation_summary.csv")
        paired.to_csv(self.run_dir / "paired_differences.csv")
        per_class = pd.DataFrame([{"strategy": r["strategy"], "seed": r["seed"], "class": label,
                                   **r["validation"]["per_class"][label]}
                                  for r in self.runs for label in CLASSES])
        per_class.to_csv(self.run_dir / "per_class_metrics.csv", index=False)
        class_summary = per_class.groupby(["strategy", "class"])[["precision", "recall", "f1-score"]].agg(["mean", "std"])
        class_summary.to_csv(self.run_dir / "per_class_summary.csv")
        class_comparison = pd.DataFrame({"class": CLASSES})
        for strategy in ("A", "B"):
            for statistic in ("mean", "std"):
                class_comparison[f"{strategy}_f1_{statistic}"] = [
                    class_summary.loc[(strategy, label), ("f1-score", statistic)] for label in CLASSES]
        class_comparison["delta_A_minus_B"] = class_comparison.A_f1_mean - class_comparison.B_f1_mean
        class_comparison.to_csv(self.run_dir / "per_class_comparison.csv", index=False)
        self.comparison_plots(summary, paired)
        write_json(self.run_dir / "experiment_results.json", {"config": self.config, "runs": self.runs,
                   "selected_strategy": selected, "mixed_pair_directions": unstable})
        report = ["# 5.1 Augmentation Strategy Comparison", "",
                  "Configuration: Bilinear 224×224, EfficientNet-B0 / Freeze, class-balanced sampling, and online random geometric augmentation.",
                  "A: augmentation enabled for all four classes. B: Hard unchanged. All other settings and paired reads are identical.", "",
                  f"**Selected default strategy: {selected}**. Selection uses the unrounded mean validation macro F1; exact ties select B.",
                  "**Unstable result: the winning strategy changes across seeds.**" if unstable else "The paired differences do not change sign across the three seeds.",
                  "Three training seeds on one fixed source-group split; no claim of statistically significant superiority.", "",
                  "## Validation summary (mean and sample standard deviation, ddof=1)", markdown_table(summary.reset_index()),
                  "## Paired differences", markdown_table(paired.reset_index()),
                  "## All six runs", markdown_table(results.iloc[:, :5]),
                  "## Per-class F1 means, sample standard deviations, and differences", markdown_table(class_comparison),
                  "## Per-class F1 by seed", markdown_table(per_class[["strategy", "seed", "class", "f1-score"]]),
                  "## Configuration and reproducibility", "Original split: 2654 training, 674 validation, and 772 test images. Original training class counts: 1746, 477, 317, and 114.",
                  "Each epoch includes every original training image and samples additional minority images with replacement to reach 1746 reads per class: 6984 reads and 219 updates per epoch, for 15 epochs.",
                  "Each eligible read has a 50% probability of remaining unchanged; each of the five rotations/flips has a 10% probability. No augmented image files are created, and prepared inputs are unchanged.",
                  "RNG rules and environment versions are in config.json; training row indices are in training_index.csv. The three schedule_seed*.npz files store per-epoch read indices and view markers shared by both strategies.",
                  "Each run stores history.csv, result.json, best.pt, and validation predictions under A/seed* or B/seed*.",
                  "Checkpoints maximize validation macro F1, with exact ties retaining the earliest epoch. No early stopping, learning-rate scheduler, or class weights are used.",
                  "Frozen backbone parameters and running statistics were verified unchanged during preflight and after every complete run. Paired initial-model and sampling-schedule hashes match.",
                  "Runtime is CUDA-synchronized training-loop wall time, including loading, training, per-epoch validation, best-state copies, and progress logging. It excludes preflight, final validation verification, and artifact export.",
                  "## Interpretation limits", "No new test-set metrics were computed. Historical results are not a matched control for this experiment.",
                  "The conclusion applies to the current model, 224×224 inputs, class-balanced sampling, the full training set, and the specified augmentation policy. Other architectures, training approaches, and low-data fractions have not been evaluated here.",
                  "## Figures", "![Paired comparison](paired_comparison.png)",
                  "![Validation confusion matrices](validation_confusion_matrices.png)",
                  "Confusion matrices sum counts over three seeds evaluated on the same validation images; repeated observations do not add independent validation samples.", ""]
        (self.run_dir / "REPORT.md").write_text("\n\n".join(report), encoding="utf-8")
        (self.experiment_dir / "REPORT.md").write_text(
            f"# 5.1 Augmentation Strategy Comparison\n\nLatest complete results: [Experiment report](runs/{self.run_dir.name}/REPORT.md).\n\n"
            f"Default strategy: **{selected}**. {'The winning strategy changes across seeds; results are unstable.' if unstable else 'The conclusion is limited to the current experimental conditions.'}\n", encoding="utf-8")
        self.status("complete", completed_runs=6, selected_strategy=selected, mixed_pair_directions=unstable)
        print(summary.to_string(), flush=True)
        print(paired.to_string(), flush=True)
        print(f"Selected {selected}. Report: {self.run_dir / 'REPORT.md'}", flush=True)
        return summary, paired

    def comparison_plots(self, summary, paired):
        fig, axes = plt.subplots(1, 2, figsize=(10, 4))
        for seed, row in paired.iterrows():
            axes[0].plot([0, 1], [row.A, row.B], marker="o", label=f"seed {seed}")
        axes[0].errorbar([0, 1], summary.macro_f1_mean, yerr=summary.macro_f1_std,
                         fmt="ks", capsize=5, label="mean +/- sample SD")
        axes[0].set_xticks([0, 1], ["A: all classes", "B: no Hard"])
        axes[0].set_ylabel("Validation macro F1")
        axes[0].legend(fontsize=8)
        axes[1].bar([str(s) for s in paired.index], paired.delta_A_minus_B)
        axes[1].axhline(0, color="black", linewidth=1)
        axes[1].set_xlabel("Paired training seed")
        axes[1].set_ylabel("Macro F1(A) - Macro F1(B)")
        fig.tight_layout()
        fig.savefig(self.run_dir / "paired_comparison.png", dpi=170)
        plt.close(fig)
        fig, axes = plt.subplots(1, 2, figsize=(11, 4.5))
        for strategy, axis in zip(("A", "B"), axes):
            matrix = np.sum([r["validation"]["confusion_matrix"] for r in self.runs if r["strategy"] == strategy], axis=0)
            pd.DataFrame(matrix, index=CLASSES, columns=CLASSES).to_csv(self.run_dir / f"pooled_validation_confusion_{strategy}.csv")
            axis.imshow(matrix, cmap="Blues")
            axis.set_xticks(range(4), CLASSES)
            axis.set_yticks(range(4), CLASSES)
            axis.set_xlabel("Predicted")
            axis.set_ylabel("True")
            axis.set_title(f"{strategy}: pooled validation counts (same 674 images x 3)")
            for i in range(4):
                for j in range(4):
                    axis.text(j, i, str(matrix[i, j]), ha="center", va="center",
                              color="white" if matrix[i, j] > matrix.max() / 2 else "black")
        fig.tight_layout()
        fig.savefig(self.run_dir / "validation_confusion_matrices.png", dpi=170)
        plt.close(fig)


def markdown_table(frame):
    lines = ["| " + " | ".join(map(str, frame.columns)) + " |",
             "| " + " | ".join(["---"] * len(frame.columns)) + " |"]
    for row in frame.itertuples(index=False, name=None):
        lines.append("| " + " | ".join(f"{v:.6f}" if isinstance(v, float) else str(v) for v in row) + " |")
    return "\n".join(lines)
