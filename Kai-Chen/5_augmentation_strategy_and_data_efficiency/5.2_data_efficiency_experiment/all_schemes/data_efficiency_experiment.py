"""Final-model data efficiency; common helpers retained from phase 5.1."""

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
EPOCHS, BATCH_SIZE = 15, 32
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




class ReadDataset(Dataset):
    def __init__(self, images, labels, indices=None, views=None):
        self.images, self.labels = images, labels
        self.indices = np.arange(len(labels)) if indices is None else indices
        self.views = np.zeros(len(self.indices), dtype=np.uint8) if views is None else views

    def __len__(self):
        return len(self.indices)

    def __getitem__(self, position):
        index, view = int(self.indices[position]), int(self.views[position])
        label = int(self.labels[index])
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



# The build script prepends the unchanged 5.1 imports/model/data helpers.
FRACTIONS = (10, 20, 30, 50, 75, 100)
EXPECTED = {p: (sum((p*n+50)//100 for n in COUNTS), (p*COUNTS[3]+50)//100, max((p*n+50)//100 for n in COUNTS), 4*max((p*n+50)//100 for n in COUNTS), (4*max((p*n+50)//100 for n in COUNTS)+BATCH_SIZE-1)//BATCH_SIZE) for p in FRACTIONS}


def nested_subsets(labels, seed):
    orders = [np.random.default_rng(np.random.SeedSequence([seed, 1000, c])).permutation(
        np.flatnonzero(labels == c)) for c in range(4)]
    return {percent: np.sort(np.concatenate([
        order[:(percent * len(order) + 50) // 100] for order in orders])).astype(np.int32)
        for percent in FRACTIONS}


def epoch_schedule(labels, subset, seed, epoch):
    sampling, ordering, augmentation = [
        np.random.default_rng(np.random.SeedSequence([seed, epoch, stream]))
        for stream in (0, 1, 2)]
    classes = [subset[labels[subset] == c] for c in range(4)]
    target = max(map(len, classes))
    ordered = np.concatenate([np.concatenate((originals, sampling.choice(
        originals, target - len(originals), replace=True))) for originals in classes])
    indices = ordering.permutation(ordered).astype(np.int32)
    views = augmentation.choice(6, size=len(indices), p=PROBABILITIES).astype(np.uint8)
    return indices, views


def markdown_table(frame):
    lines = ["| " + " | ".join(map(str, frame.columns)) + " |",
             "| " + " | ".join(["---"] * len(frame.columns)) + " |"]
    for row in frame.itertuples(index=False, name=None):
        lines.append("| " + " | ".join(f"{v:.6f}" if isinstance(v, float) else str(v) for v in row) + " |")
    return "\n".join(lines)


class Experiment:
    def __init__(self, experiment_dir):
        self.experiment_dir = Path(experiment_dir).resolve()
        self.root = next(p for p in (self.experiment_dir, *self.experiment_dir.parents)
                         if (p / "dataset_protocol.py").is_file())
        self.data_dir = CURRENT_DATA
        self.reference = CURRENT_MANIFEST
        if not torch.cuda.is_available():
            raise RuntimeError("CUDA required; no automatic CPU fallback.")
        self.device = torch.device("cuda")
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False
        self.mean = torch.tensor((.485, .456, .406), device=self.device).view(1, 3, 1, 1)
        self.std = torch.tensor((.229, .224, .225), device=self.device).view(1, 3, 1, 1)
        self.run_dir = self.experiment_dir / "runs" / datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ")
        self.run_dir.mkdir(parents=True, exist_ok=False)
        self.runs, self.initial_hashes = [], {}
        self.status("preflight")

    def status(self, phase, **values):
        write_json(self.run_dir / "status.json", {
            "phase": phase, "updated_at": datetime.now(timezone.utc).isoformat(), **values})

    def now(self):
        torch.cuda.synchronize(self.device)
        return time.perf_counter()

    def inputs(self, tensor):
        return tensor.to(self.device, dtype=torch.float32, non_blocking=True).mul_(1 / 255).sub_(self.mean).div_(self.std)

    def folder(self, percent, seed):
        return self.run_dir / f"fraction_{percent}" / f"seed{seed}"

    def prepare(self):
        assert hashlib.sha256(self.reference.read_bytes()).hexdigest() == SPLIT_SHA256
        self.frame = pd.read_csv(self.reference)
        f = self.frame
        required = ["path", "class", "source_group", "split"]
        assert set(required) <= set(f.columns) and not f[required].isna().any().any()
        assert not f.path.duplicated().any()
        assert set(f["class"]) == set(CLASSES)
        assert f.split.value_counts().to_dict() == {"train": 2654, "test": 772, "validation": 674}
        assert not f.groupby("source_group").split.nunique().gt(1).any()
        actual = {p.relative_to(self.data_dir).as_posix()
                  for label in CLASSES for p in (self.data_dir / label).glob("*.png")}
        assert actual == set(f.path)
        for relative, label in f[["path", "class"]].itertuples(index=False, name=None):
            parts = Path(relative).parts
            assert len(parts) == 2 and parts[0] == label and ".." not in parts
        self.rows = {split: f[f.split == split].reset_index(drop=True)
                     for split in ("train", "validation", "test")}
        self.labels = {split: rows["class"].map(dict(zip(CLASSES, range(4)))).to_numpy()
                       for split, rows in self.rows.items()}
        assert np.bincount(self.labels["train"]).tolist() == list(COUNTS)
        # Cache originals only, including deterministic test preprocessing; no test inference yet.
        self.images = {split: [] for split in self.rows}
        audit = []
        for relative, label, split in f[["path", "class", "split"]].itertuples(index=False, name=None):
            path = self.data_dir / relative
            with Image.open(path) as source:
                source.load()
                if source.size != (224, 224):
                    raise ValueError(f"Expected existing 224x224 input; no resizing: {path}")
                self.images[split].append(source.convert("RGB"))
                audit.append({"path": relative, "class": label, "split": split,
                              "width": source.width, "height": source.height, "source_mode": source.mode,
                              "sha256": hashlib.sha256(path.read_bytes()).hexdigest()})
        pd.DataFrame(audit).to_csv(self.run_dir / "input_audit.csv", index=False)
        shutil.copyfile(self.reference, self.run_dir / "split_manifest.csv")
        self.rows["train"].rename_axis("training_index").to_csv(self.run_dir / "training_index.csv")
        source = Path(__file__).resolve()
        shutil.copyfile(source, self.run_dir / "experiment_source.py")
        self.source_hash = hashlib.sha256(source.read_bytes()).hexdigest()
        self.subsets, self.schedules = {}, {}
        subset_audit, schedule_audit = [], []
        labels = self.labels["train"]
        excluded_groups = set(f[f.split != "train"].source_group)
        for seed in SEEDS:
            ladder = nested_subsets(labels, seed)
            assert all(np.array_equal(a, b) for a, b in zip(ladder.values(), nested_subsets(labels, seed).values()))
            previous = set()
            for percent in FRACTIONS:
                subset = ladder[percent]
                n, foam, target, reads, updates = EXPECTED[percent]
                counts = np.bincount(labels[subset], minlength=4)
                assert counts.tolist() == ((np.asarray(COUNTS) * percent + 50) // 100).tolist()
                assert len(subset) == n and counts[3] == foam and counts.max() == target
                assert previous <= set(subset.tolist())
                previous = set(subset.tolist())
                assert set(self.rows["train"].iloc[subset].source_group).isdisjoint(excluded_groups)
                folder = self.folder(percent, seed)
                folder.mkdir(parents=True, exist_ok=False)
                self.rows["train"].iloc[subset].rename_axis("training_index").to_csv(folder / "subset_manifest.csv")
                self.subsets[percent, seed] = subset
                schedules = [epoch_schedule(labels, subset, seed, e) for e in range(1, EPOCHS + 1)]
                indices, views = map(np.stack, zip(*schedules))
                self.schedules[percent, seed] = indices, views
                np.savez_compressed(folder / "epoch_schedule.npz", indices=indices, views=views)
                for epoch, (order, marks) in enumerate(schedules, 1):
                    assert set(order.tolist()) == set(subset.tolist()) and len(order) == reads
                    assert np.bincount(labels[order], minlength=4).tolist() == [target] * 4
                    assert int(np.ceil(len(order) / BATCH_SIZE)) == updates
                    assert marks.shape == order.shape and set(np.unique(marks)) <= set(range(6))
                    schedule_audit.append({"percent": percent, "seed": seed, "epoch": epoch,
                                           "originals_covered": len(np.unique(order)), "reads": reads,
                                           "updates": updates, "schedule_sha256": digest_arrays(order, marks)})
                assert all(np.array_equal(a, b) for a, b in zip(schedules[0], epoch_schedule(labels, subset, seed, 1)))
                assert not np.array_equal(indices[0], indices[1])
                assert any(np.unique(views[0][indices[0] == i]).size > 1 for i in subset[labels[subset] == 3])
                subset_audit.append({"percent": percent, "seed": seed, "originals": n,
                                     **dict(zip(CLASSES, counts.tolist())), "reads_per_class": target,
                                     "reads_per_epoch": reads, "updates_per_epoch": updates,
                                     "source_groups": int(self.rows["train"].iloc[subset].source_group.nunique()),
                                     "subset_sha256": digest_arrays(subset),
                                     "schedule_sha256": digest_arrays(indices, views)})
            assert len(previous) == 2654
        for percent in FRACTIONS[:-1]:
            assert len({digest_arrays(self.subsets[percent, s]) for s in SEEDS}) == 3
        pd.DataFrame(subset_audit).to_csv(self.run_dir / "subset_audit.csv", index=False)
        pd.DataFrame(schedule_audit).to_csv(self.run_dir / "schedule_audit.csv", index=False)
        self.validation_loader = make_loader(ReadDataset(self.images["validation"], self.labels["validation"]), 100)
        for split in ("validation", "test"):
            ds = ReadDataset(self.images[split], self.labels[split])
            assert torch.equal(ds[0][0], ds[0][0])
        self.preview_and_probe()
        self.config = {
            "experiment": "5.2_data_efficiency_experiment", "fractions_percent": FRACTIONS,
            "seeds": SEEDS, "classes": CLASSES, "backbone": "EfficientNet-B0", "strategy": "Freeze",
            "pretrained_weights": "EfficientNet_B0_Weights.IMAGENET1K_V1", "classifier": "Dropout(0.2), Linear(1280,4)",
            "input_policy": "Existing RGB Bilinear 224x224; no resizing or regeneration", "data_dir": str(self.data_dir),
            "normalization_mean": [.485, .456, .406], "normalization_std": [.229, .224, .225],
            "split_sha256": SPLIT_SHA256, "split_reference": str(self.reference),
            "split_counts": {k: len(v) for k, v in self.rows.items()}, "original_training_counts": dict(zip(CLASSES, COUNTS)),
            "subset_rounding": "(percent * original_class_count + 50) // 100",
            "subset_rng": "PCG64 / SeedSequence([seed,1000,class_index]); nested class-wise prefixes; original manifest order",
            "epoch_rng": "PCG64 / SeedSequence([seed,epoch,stream]); streams 0=replacement,1=order,2=view",
            "sampling": "all subset originals once, fill minority classes with replacement to subset majority count; reshuffle each epoch",
            "view_names": VIEWS, "view_probabilities": PROBABILITIES, "augment_classes": CLASSES,
            "epochs": EPOCHS, "batch_size": BATCH_SIZE, "optimizer": "Adam", "learning_rate": .001,
            "loss": "unweighted cross entropy", "early_stopping": False, "scheduler": None,
            "fresh_initialization_for_every_run": True, "all_18_runs_fresh": True,
            "backbone_statistics": "eval; parameters and buffers verified fixed", "num_workers": 0,
            "torch_threads": torch.get_num_threads(), "cudnn_deterministic": True, "cudnn_benchmark": False,
            "checkpoint_selection": "highest validation macro F1; earliest epoch on exact ties",
            "python": platform.python_version(), "torch": str(torch.__version__), "torchvision": str(torchvision.__version__),
            "numpy": np.__version__, "pandas": pd.__version__, "pillow": PIL.__version__, "sklearn": sklearn.__version__,
            "device": torch.cuda.get_device_name(0), "cuda": torch.version.cuda, "source_sha256": self.source_hash,
        }
        self.analysis_rules = {
            "primary_metric": "macro F1; explicit labels 0..3; zero_division=0", "sample_sd_ddof": 1,
            "relative_delta": "metric(percent,seed)-metric(100,seed)",
            "adjacent_delta": "metric(next_percent,seed)-metric(previous_percent,seed)",
            "adjacent_gain_per_100_originals": "100 * adjacent_delta / change_in_original_count",
            "curves": "unmodified means +/- sample SD; no monotonic fitting or fixed saturation threshold",
            "test_gate": "all 18 validation results, analysis rules and checkpoint hashes locked before any test inference",
            "test_policy": "all 18 locked checkpoints on same 772 images once; no retraining or reselection based on test",
            "limits": "fixed 15 epochs gives fewer updates at small fractions; historical test access; no independent external validation",
        }
        self.config.update(dataset_provenance())
        write_json(self.run_dir / "config.json", self.config)
        write_json(self.run_dir / "analysis_rules.json", self.analysis_rules)
        write_json(self.run_dir / "preflight.json", {"passed": True, "images_checked": len(audit),
                   "subsets_checked": 18, "epoch_schedules_checked": 270,
                   "nesting_checked": True, "evaluation_deterministic": True, "frozen_probe_passed": True})
        self.status("ready", planned_runs=18)
        print(f"Preflight passed: {len(audit)} images, 18 nested subsets, 270 epoch schedules.\nRun directory: {self.run_dir}", flush=True)
        return pd.DataFrame(subset_audit)

    def preview_and_probe(self):
        fig, axes = plt.subplots(4, 6, figsize=(12, 8))
        for label in range(4):
            original = self.images["train"][int(np.flatnonzero(self.labels["train"] == label)[0])]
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
        model = build_model(42, self.device)
        model.eval()
        model.classifier.train()
        before, head = state_hash(model.features.state_dict()), state_hash(model.classifier.state_dict())
        images, targets = next(iter(make_loader(ReadDataset(self.images["train"], self.labels["train"]), 42)))
        optimizer = torch.optim.Adam(model.classifier.parameters(), lr=.001)
        nn.CrossEntropyLoss()(model(self.inputs(images)), targets.to(self.device)).backward()
        optimizer.step()
        assert state_hash(model.features.state_dict()) == before
        assert state_hash(model.classifier.state_dict()) != head
        assert all(p.grad is None for p in model.features.parameters())
        assert all(not m.training for m in model.features.modules())
        del model, optimizer
        torch.cuda.empty_cache()

    def evaluate(self, model, loader):
        model.eval()
        truth, predictions, numerator = [], [], 0.
        with torch.inference_mode():
            for images, targets in loader:
                logits = model(self.inputs(images))
                numerator += nn.functional.cross_entropy(logits, targets.to(self.device)).item() * len(targets)
                truth.extend(targets.tolist())
                predictions.extend(logits.argmax(1).cpu().tolist())
        report = classification_report(truth, predictions, labels=list(range(4)),
                                       target_names=CLASSES, output_dict=True, zero_division=0)
        return {"loss": numerator / len(truth),
                "macro_f1": float(f1_score(truth, predictions, labels=list(range(4)), average="macro", zero_division=0)),
                "per_class": {label: report[label] for label in CLASSES},
                "confusion_matrix": confusion_matrix(truth, predictions, labels=list(range(4))).tolist(),
                "truth": truth, "predictions": predictions}

    def save_metrics(self, folder, split, metrics):
        pd.DataFrame(metrics["confusion_matrix"], index=CLASSES, columns=CLASSES).to_csv(folder / f"{split}_confusion_matrix.csv")
        pd.DataFrame({"path": self.rows[split].path,
                      "truth": [CLASSES[i] for i in metrics["truth"]],
                      "prediction": [CLASSES[i] for i in metrics["predictions"]]}).to_csv(folder / f"{split}_predictions.csv", index=False)

    def train_one(self, percent, seed):
        assert percent in FRACTIONS and seed in SEEDS
        assert not (self.run_dir / "evaluation_lock.json").exists(), "Validation has already been locked."
        folder = self.folder(percent, seed)
        assert not (folder / "history.csv").exists(), "Training already started; use a fresh experiment for a new run."
        model = build_model(seed, self.device)
        initial_hash = state_hash(model.state_dict())
        frozen_hash = state_hash(model.features.state_dict())
        assert self.initial_hashes.setdefault(seed, initial_hash) == initial_hash
        indices, views = self.schedules[percent, seed]
        reads, updates = EXPECTED[percent][3:]
        optimizer = torch.optim.Adam(model.classifier.parameters(), lr=.001)
        criterion = nn.CrossEntropyLoss()
        best_score, best_epoch, best_state = -1., 0, None
        history = []
        started = self.now()
        for epoch in range(1, EPOCHS + 1):
            epoch_started = self.now()
            model.eval()
            model.classifier.train()
            assert all(not m.training for m in model.features.modules())
            loader = make_loader(ReadDataset(self.images["train"], self.labels["train"],
                                             indices[epoch - 1], views[epoch - 1]), seed)
            seen, batches, numerator = 0, 0, 0.
            for images, targets in loader:
                optimizer.zero_grad(set_to_none=True)
                loss = criterion(model(self.inputs(images)), targets.to(self.device))
                if not torch.isfinite(loss):
                    raise RuntimeError(f"Nonfinite loss: {percent}%, seed {seed}, epoch {epoch}")
                loss.backward()
                optimizer.step()
                seen += len(targets)
                batches += 1
                numerator += loss.item() * len(targets)
            training_seconds = self.now() - epoch_started
            assert seen == reads and batches == updates
            validation_started = self.now()
            validation = self.evaluate(model, self.validation_loader)
            validation_seconds = self.now() - validation_started
            if validation["macro_f1"] > best_score:
                best_score, best_epoch = validation["macro_f1"], epoch
                best_state = copy.deepcopy(model.state_dict())
            history.append({"percent": percent, "seed": seed, "epoch": epoch,
                            "train_reads": seen, "train_updates": batches, "train_loss": numerator / seen,
                            "validation_loss": validation["loss"], "validation_macro_f1": validation["macro_f1"],
                            "train_seconds": training_seconds, "validation_seconds": validation_seconds,
                            "epoch_seconds": self.now() - epoch_started})
            pd.DataFrame(history).to_csv(folder / "history.csv", index=False)
            self.status("training", percent=percent, seed=seed, epoch=epoch,
                        validation_macro_f1=validation["macro_f1"], best_macro_f1=best_score,
                        completed_runs=len(self.runs))
            print(f"{percent:3d}% seed={seed} epoch={epoch:02d}/15 val_macro_f1={validation['macro_f1']:.6f} "
                  f"best={best_score:.6f} seconds={history[-1]['epoch_seconds']:.1f}", flush=True)
        elapsed = self.now() - started
        assert state_hash(model.features.state_dict()) == frozen_hash
        assert all(p.grad is None for p in model.features.parameters())
        model.load_state_dict(best_state)
        validation = self.evaluate(model, self.validation_loader)
        assert validation["macro_f1"] == best_score
        checkpoint = folder / "best.pt"
        torch.save({"state_dict": {k: v.detach().cpu() for k, v in best_state.items()},
                    "classes": CLASSES, "model": "efficientnet_b0", "image_size": 224,
                    "percent": percent, "seed": seed, "best_epoch": best_epoch,
                    "validation_macro_f1": best_score, "split_sha256": SPLIT_SHA256,
                    "source_sha256": self.source_hash, "config": self.config}, checkpoint)
        reloaded = torch.load(checkpoint, map_location="cpu", weights_only=True)
        assert state_hash(reloaded["state_dict"]) == state_hash(best_state)
        result = {"percent": percent, "seed": seed, "originals": len(self.subsets[percent, seed]),
                  "best_epoch": best_epoch, "validation": validation,
                  "reads_per_epoch": reads, "updates_per_epoch": updates,
                  "total_train_reads": reads * EPOCHS, "total_train_updates": updates * EPOCHS,
                  "training_loop_seconds": elapsed, "initial_model_sha256": initial_hash,
                  "frozen_backbone_sha256": frozen_hash, "frozen_backbone_unchanged": True,
                  "subset_sha256": digest_arrays(self.subsets[percent, seed]),
                  "schedule_sha256": digest_arrays(indices, views),
                  "checkpoint": str(checkpoint.relative_to(self.run_dir)),
                  "checkpoint_sha256": hashlib.sha256(checkpoint.read_bytes()).hexdigest()}
        write_json(folder / "result.json", result)
        self.save_metrics(folder, "validation", validation)
        self.runs.append(result)
        self.status("run_completed", completed_runs=len(self.runs), percent=percent, seed=seed)
        del model, optimizer, best_state, reloaded
        torch.cuda.empty_cache()
        return {k: result[k] for k in ("percent", "seed", "best_epoch", "training_loop_seconds")} | {"validation_macro_f1": best_score}

    def aggregate(self, splits):
        results, classes = [], []
        for run in self.runs:
            for split in splits:
                metrics = run[split]
                results.append({"split": split, "percent": run["percent"], "seed": run["seed"],
                                "originals": run["originals"], "macro_f1": metrics["macro_f1"],
                                "best_epoch": run["best_epoch"], "reads_per_epoch": run["reads_per_epoch"],
                                "updates_per_epoch": run["updates_per_epoch"],
                                "training_loop_seconds": run["training_loop_seconds"]})
                classes.extend({"split": split, "percent": run["percent"], "seed": run["seed"],
                                "class": label, **metrics["per_class"][label]} for label in CLASSES)
        results, classes = pd.DataFrame(results), pd.DataFrame(classes)
        summary = results.groupby(["split", "percent"], as_index=False).agg(
            macro_f1_mean=("macro_f1", "mean"), macro_f1_std=("macro_f1", "std"),
            training_seconds_mean=("training_loop_seconds", "mean"), training_seconds_std=("training_loop_seconds", "std"))
        class_summary = classes.groupby(["split", "percent", "class"])[["precision", "recall", "f1-score"]].agg(["mean", "std"])
        class_summary.columns = ["_".join(pair) for pair in class_summary.columns]
        class_summary = class_summary.reset_index()
        relative, adjacent = [], []
        for split in splits:
            pivot = results[results.split == split].pivot(index="seed", columns="percent", values="macro_f1")
            for seed in SEEDS:
                for percent in FRACTIONS:
                    relative.append({"split": split, "percent": percent, "seed": seed,
                                     "delta_vs_100": float(pivot.loc[seed, percent] - pivot.loc[seed, 100])})
                for left, right in zip(FRACTIONS[:-1], FRACTIONS[1:]):
                    delta = float(pivot.loc[seed, right] - pivot.loc[seed, left])
                    count_delta = EXPECTED[right][0] - EXPECTED[left][0]
                    adjacent.append({"split": split, "from_percent": left, "to_percent": right,
                                     "seed": seed, "additional_originals": count_delta,
                                     "macro_f1_gain": delta, "gain_per_100_originals": 100 * delta / count_delta})
        return results, summary, classes, class_summary, pd.DataFrame(relative), pd.DataFrame(adjacent)

    def freeze_validation_analysis(self):
        assert {(r["percent"], r["seed"]) for r in self.runs} == {(p, s) for p in FRACTIONS for s in SEEDS}
        assert all("test" not in r for r in self.runs)
        assert not (self.run_dir / "evaluation_lock.json").exists()
        results, summary, classes, class_summary, relative, adjacent = self.aggregate(("validation",))
        tables = {"validation_results.csv": results, "validation_summary.csv": summary,
                  "validation_per_class_metrics.csv": classes, "validation_per_class_summary.csv": class_summary,
                  "validation_relative_to_100.csv": relative, "validation_adjacent_gains.csv": adjacent}
        for name, table in tables.items():
            table.to_csv(self.run_dir / name, index=False)
        self.plot_overall(summary, ("validation",), "validation_curve.png")
        # The lock is written last, after all validation analysis and checkpoint selection.
        protected = [self.run_dir / name for name in tables]
        protected += [self.run_dir / "analysis_rules.json", self.run_dir / "config.json", self.run_dir / "experiment_source.py"]
        for run in self.runs:
            folder = self.folder(run["percent"], run["seed"])
            protected += [folder / name for name in ("best.pt", "result.json", "history.csv", "subset_manifest.csv", "epoch_schedule.npz")]
        self.lock = {"locked_at": datetime.now(timezone.utc).isoformat(), "checkpoints": 18,
                     "files": {str(p.relative_to(self.run_dir)): hashlib.sha256(p.read_bytes()).hexdigest() for p in protected},
                     "policy": "No training or checkpoint selection after this lock; test is final reporting only."}
        write_json(self.run_dir / "evaluation_lock.json", self.lock)
        self.lock_hash = hashlib.sha256((self.run_dir / "evaluation_lock.json").read_bytes()).hexdigest()
        self.status("validation_locked", completed_runs=18, test_evaluations=0)
        print("All 18 runs and validation analysis locked. Test inference may now begin.", flush=True)
        return summary

    def check_lock(self):
        assert hashlib.sha256((self.run_dir / "evaluation_lock.json").read_bytes()).hexdigest() == self.lock_hash
        for relative, expected in self.lock["files"].items():
            assert hashlib.sha256((self.run_dir / relative).read_bytes()).hexdigest() == expected, relative

    def evaluate_final_test(self):
        self.check_lock()
        assert all("test" not in run for run in self.runs), "Test evaluation already performed."
        loader = make_loader(ReadDataset(self.images["test"], self.labels["test"]), 101)
        for index, run in enumerate(self.runs, 1):
            checkpoint = self.run_dir / run["checkpoint"]
            assert hashlib.sha256(checkpoint.read_bytes()).hexdigest() == run["checkpoint_sha256"]
            saved = torch.load(checkpoint, map_location=self.device, weights_only=True)
            model = build_model(run["seed"], self.device)
            model.load_state_dict(saved["state_dict"])
            evaluated_state = state_hash(model.state_dict())
            started = self.now()
            metrics = self.evaluate(model, loader)
            seconds = self.now() - started
            assert len(metrics["truth"]) == 772 and state_hash(model.state_dict()) == evaluated_state
            run["test"] = metrics
            run["test_seconds"] = seconds
            folder = self.folder(run["percent"], run["seed"])
            write_json(folder / "test_metrics.json", {"percent": run["percent"], "seed": run["seed"],
                       "checkpoint_sha256": run["checkpoint_sha256"], "evaluation_lock_sha256": self.lock_hash,
                       "evaluated_state_sha256": evaluated_state, "evaluated_at": datetime.now(timezone.utc).isoformat(),
                       "test_seconds": seconds, "metrics": metrics})
            self.save_metrics(folder, "test", metrics)
            self.status("test_evaluation", completed_runs=18, test_evaluations=index)
            print(f"Final test {index:02d}/18: {run['percent']}% seed={run['seed']} macro_f1={metrics['macro_f1']:.6f}", flush=True)
            del model, saved
            torch.cuda.empty_cache()
        self.check_lock()
        return pd.DataFrame({"percent": r["percent"], "seed": r["seed"], "test_macro_f1": r["test"]["macro_f1"]} for r in self.runs)

    def plot_overall(self, summary, splits, filename):
        fig, axes = plt.subplots(1, len(splits), figsize=(6 * len(splits), 4.5), squeeze=False, sharey=True)
        low = max(0, float((summary.macro_f1_mean - summary.macro_f1_std).min()) - .03)
        high = min(1, float((summary.macro_f1_mean + summary.macro_f1_std).max()) + .03)
        for axis, split in zip(axes[0], splits):
            rows = summary[summary.split == split].sort_values("percent")
            axis.errorbar(rows.percent, rows.macro_f1_mean, yerr=rows.macro_f1_std,
                          marker="o", capsize=4, color="tab:blue" if split == "validation" else "tab:orange")
            axis.set_xticks(FRACTIONS, [f"{p}%" for p in FRACTIONS])
            axis.set_ylim(low, high)
            axis.set_xlabel("Original training-data fraction")
            axis.set_ylabel("Macro F1 (mean +/- sample SD)")
            axis.set_title(f"{split.title()} data-efficiency curve")
            axis.grid(alpha=.25)
        fig.tight_layout()
        fig.savefig(self.run_dir / filename, dpi=170)
        plt.close(fig)

    def final_report(self):
        assert len(self.runs) == 18 and all("test" in r for r in self.runs)
        self.check_lock()
        results, summary, classes, class_summary, relative, adjacent = self.aggregate(("validation", "test"))
        relative_summary = relative.groupby(["split", "percent"], as_index=False).delta_vs_100.agg(["mean", "std"]).reset_index()
        adjacent_summary = adjacent.groupby(["split", "from_percent", "to_percent"], as_index=False).agg(
            gain_mean=("macro_f1_gain", "mean"), gain_std=("macro_f1_gain", "std"),
            gain_per_100_originals_mean=("gain_per_100_originals", "mean"),
            additional_originals=("additional_originals", "first"))
        tables = {"results.csv": results, "summary.csv": summary, "per_class_metrics.csv": classes,
                  "per_class_summary.csv": class_summary, "relative_to_100.csv": relative,
                  "relative_to_100_summary.csv": relative_summary,
                  "adjacent_gains.csv": adjacent, "adjacent_gains_summary.csv": adjacent_summary}
        for name, table in tables.items():
            table.to_csv(self.run_dir / name, index=False)
        self.plot_overall(summary, ("validation", "test"), "data_efficiency_curves.png")
        fig, axes = plt.subplots(2, 2, figsize=(11, 8))
        for axis, label in zip(axes.flat, CLASSES):
            for split in ("validation", "test"):
                rows = class_summary[(class_summary["class"] == label) & (class_summary.split == split)].sort_values("percent")
                axis.errorbar(rows.percent, rows["f1-score_mean"], yerr=rows["f1-score_std"],
                              marker="o", capsize=3, label=split.title())
            axis.set_title(label.title())
            axis.set_xticks(FRACTIONS, [f"{p}%" for p in FRACTIONS])
            axis.set_xlabel("Original training-data fraction")
            axis.set_ylabel("Class F1 (mean +/- sample SD)")
            axis.legend()
            axis.grid(alpha=.25)
        fig.tight_layout()
        fig.savefig(self.run_dir / "per_class_f1_curves.png", dpi=170)
        plt.close(fig)
        # Each run already has its own confusion matrix; pooled counts are descriptive only.
        for split in ("validation", "test"):
            for percent in FRACTIONS:
                matrix = np.sum([r[split]["confusion_matrix"] for r in self.runs if r["percent"] == percent], axis=0)
                pd.DataFrame(matrix, index=CLASSES, columns=CLASSES).to_csv(
                    self.run_dir / f"pooled_{split}_confusion_{percent}.csv")
        val = summary[summary.split == "validation"].set_index("percent")
        test = summary[summary.split == "test"].set_index("percent")
        findings = []
        for split, table in (("Validation", val), ("Test", test)):
            full, small = table.loc[100], table.loc[10]
            peak = int(table.macro_f1_mean.idxmax())
            findings.append(f"- {split}: 10% = {small.macro_f1_mean:.4f} +/- {small.macro_f1_std:.4f}; "
                            f"100% = {full.macro_f1_mean:.4f} +/- {full.macro_f1_std:.4f}. "
                            f"The highest observed mean is at {peak}% ({table.loc[peak, 'macro_f1_mean']:.4f}).")
        decreases = adjacent_summary[adjacent_summary.gain_mean < 0]
        if decreases.empty:
            findings.append("- All observed adjacent mean changes are nonnegative; this alone does not establish a saturation threshold.")
        else:
            findings.append("- Non-monotonic mean changes are retained: " + "; ".join(
                f"{r.split} {r.from_percent}%->{r.to_percent}% ({r.gain_mean:+.4f})"
                for r in decreases.itertuples(index=False)) + ".")
        report = ["# 5.2 Final-Model Data-Efficiency Experiment", "",
                  "## Main findings", *findings,
                  "These are descriptive results from three seeds on one fixed source-group split. No statistical superiority or equivalence claim is made.",
                  "## Validation and final test results", markdown_table(summary),
                  "## Original subsets and exposure per epoch",
                  markdown_table(pd.DataFrame([{"percent": p, "originals": EXPECTED[p][0], "foam_originals": EXPECTED[p][1],
                                                "reads_per_class": EXPECTED[p][2], "total_reads": EXPECTED[p][3],
                                                "updates": EXPECTED[p][4]} for p in FRACTIONS])),
                  "Counts are rounded separately within each class using (percent * class_count + 50) // 100. Totals can differ slightly from rounding the global image count.",
                  "## Paired changes relative to 100%", markdown_table(relative_summary),
                  "## Paired adjacent gains", markdown_table(adjacent_summary),
                  "Adjacent gain is the higher-fraction score minus the lower-fraction score for the same seed. Gain per 100 additional originals accounts for unequal spacing of the tested fractions.",
                  "## Per-class means and sample standard deviations", markdown_table(class_summary),
                  "## Training recipe", "EfficientNet-B0 / Freeze with historical ImageNet1K_V1 weights and Dropout(0.2) + Linear(1280,4) classifier. Existing RGB Bilinear 224x224 inputs are used without resizing or regeneration. ImageNet normalization is applied after augmentation.",
                  "All 18 runs are freshly initialized, including 100%. Each seed shares the same initial model across fractions. No trained weights are inherited from another fraction or phase 5.1.",
                  "Adam 0.001, unweighted cross-entropy, batch size 32 with the final partial batch retained, and exactly 15 epochs; no early stopping or learning-rate scheduler. Frozen backbone parameters and running statistics are verified unchanged.",
                  "Each seed has class-stratified nested subsets. The image set is fixed throughout each run. Each epoch retains all subset originals, resamples minority images with replacement to the subset majority count, and shuffles. Sampling never reads outside that subset.",
                  "All four classes use online augmentation: unchanged 50%, counterclockwise 90/180/270-degree rotation and horizontal/vertical flip each 10%. Repeated reads receive independently drawn view markers. No augmented files are generated.",
                  "## Evaluation order and reproducibility", "The fixed historical split contains 2654 training, 674 validation, and 772 test images. Source groups do not overlap. All prepared images were checked for readability and 224x224 size.",
                  "Checkpoints maximize validation macro F1, retaining the earliest epoch on exact ties. All 18 validation results, analysis rules, and checkpoint hashes were saved and locked before any test inference. Final test evaluation used only these locked weights and did not trigger retraining or checkpoint reselection.",
                  "config.json records software, CUDA, GPU, and RNG settings. training_index.csv maps global training indices. Each fraction/seed folder contains subset_manifest.csv, epoch_schedule.npz, history.csv, best.pt, result.json, validation/test predictions, metrics, and confusion matrices. experiment_source.py snapshots the exact source for this execution.",
                  "Means and sample standard deviations use ddof=1. Training-loop wall time synchronizes CUDA and includes training data loading, per-epoch validation, best-state copies, and progress logging. Preflight, final validation verification, checkpoint export, and test evaluation are excluded and test time is recorded separately.",
                  "## Interpretation limits", "Low-fraction variability combines subset composition and training randomness; the 100% subsets are identical, so their variation is training randomness only. Separate seeds can contain overlapping original images.",
                  "The fixed 15-epoch recipe gives smaller subsets fewer optimizer updates. Results describe data efficiency under this recipe, rather than isolating data quantity at an equal compute budget. The 10% condition contains only 11 original Foam images; augmentation and repeated sampling do not add independent visual diversity.",
                  "Validation/test images are deterministically preprocessed and never resampled. The test set has been inspected historically; this final evaluation is not independent external validation. Pooled confusion matrices repeat the same evaluation images across seeds and do not increase independent sample size.",
                  "No monotonic fit, interpolation-based saturation point, or unplanned threshold is imposed. Architecture, input resolution, loss, and augmentation are fixed for this final study.",
                  "## Figures", "![Validation and final test data-efficiency curves](data_efficiency_curves.png)",
                  "![Per-class F1 curves](per_class_f1_curves.png)", ""]
        (self.run_dir / "REPORT.md").write_text("\n\n".join(report), encoding="utf-8")
        (self.experiment_dir / "REPORT.md").write_text(
            f"# 5.2 Final-Model Data-Efficiency Experiment\n\nLatest completed [experiment report](runs/{self.run_dir.name}/REPORT.md).\n\n"
            "18 fresh training runs; all validation analysis locked before 18 final test evaluations.\n", encoding="utf-8")
        write_json(self.run_dir / "experiment_results.json", {"config": self.config, "analysis_rules": self.analysis_rules,
                   "evaluation_lock_sha256": self.lock_hash, "runs": self.runs})
        self.check_lock()
        self.status("complete", completed_runs=18, test_evaluations=18)
        print(summary.to_string(index=False), flush=True)
        print(f"Report: {self.run_dir / 'REPORT.md'}", flush=True)
        return summary
