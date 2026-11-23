"""Stage 5.3: 90 full-network fine-tuning runs paired with the accepted stage-5.2 Freeze runs."""

# Shared deduplicated data contract; recorded code snapshots resolve the same project root.
import sys
from pathlib import Path
_DATASET_ROOT = next(p for p in Path(__file__).resolve().parents if (p / "dataset_protocol.py").is_file())
if str(_DATASET_ROOT) not in sys.path:
    sys.path.insert(0, str(_DATASET_ROOT))
from dataset_protocol import (load_dataset, dataset_provenance, require_upstream, require_feature, project_root, file_hash)
_FRAME, CURRENT_DATA, CURRENT_RAW, CURRENT_MANIFEST, CURRENT_COUNTS = load_dataset()
import argparse
from datetime import datetime, timezone
import json
from pathlib import Path
import shutil
import sys
import time

import numpy as np
import pandas as pd
from PIL import Image
import torch
from torchvision.transforms.functional import pil_to_tensor

from data_efficiency_all_schemes import AllSchemes, FRACTIONS, SCHEMES, file_hash, folder, latest_original_run
from dataset_handling_comparison import (
    ROOT, DATA, CLASSES, SEEDS, BATCH, SPLIT_SHA256, VIEWS,
    build_model, state_hash, digest_arrays, write_json, apply_view, metrics, check_original_manifest,
)

SOURCE_FILES = ("fine_tune_comparison.py", "data_efficiency_all_schemes.py", "dataset_handling_comparison.py",
                "data_efficiency_experiment.py", "augmentation_comparison.py", "original_only_reports.py")


def cpu_state(module):
    return {name: value.detach().cpu().clone() for name, value in module.state_dict().items()}


def parameter_hash(module):
    return state_hash(dict(module.named_parameters()))


def buffer_hash(module):
    return state_hash(dict(module.named_buffers()))


class FineTune(AllSchemes):
    def __init__(self, output_root=None, baseline=None, resume=None, smoke=False):
        if not torch.cuda.is_available():
            raise RuntimeError("CUDA is required.")
        torch.set_num_threads(2)
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False
        torch.backends.cudnn.allow_tf32 = False
        torch.backends.cuda.matmul.allow_tf32 = False
        torch.set_float32_matmul_precision("highest")
        self.device = torch.device("cuda")
        output = Path(output_root or ROOT / "results/fine_tune_comparison").resolve()
        self.resuming = resume is not None
        self.run_dir = Path(resume).resolve() if resume else output / "runs" / datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ")
        if not resume:
            self.run_dir.mkdir(parents=True, exist_ok=False)
        self.directory = self.run_dir
        self.baseline = Path(baseline).resolve() if baseline else latest_original_run("5.2_data_efficiency_experiment")
        self.smoke, self.epochs = smoke, 1 if smoke else 15
        self.matrix = [(10, "U1", 42)] if smoke else [(p, s, seed) for p in FRACTIONS for seed in SEEDS for s in SCHEMES]
        self.current_fraction, self.records = None, []
        self.pixel_cache, self.started = {}, time.perf_counter()
        self.mean = torch.tensor((.485, .456, .406), device=self.device).view(1, 3, 1, 1)
        self.std = torch.tensor((.229, .224, .225), device=self.device).view(1, 3, 1, 1)
        self.status("initializing", resuming=self.resuming)

    def status(self, phase, **extra):
        write_json(self.run_dir / "status.json", {"phase": phase, "utc": datetime.now(timezone.utc).isoformat(),
            "completed_training_runs": len(self.records), "fraction_percent": self.current_fraction, **extra})

    def prepare(self):
        require_upstream(self.baseline)
        assert file_hash(self.baseline / "split_manifest.csv") == SPLIT_SHA256
        baseline_config = json.loads((self.baseline / "config.json").read_text(encoding="utf-8"))
        assert baseline_config["augment_train_only"] and baseline_config["evaluation_views"] == ["original"]
        source_hashes = {name: file_hash(Path(__file__).with_name(name)) for name in SOURCE_FILES}
        if self.resuming:
            self.config = json.loads((self.run_dir / "config.json").read_text(encoding="utf-8"))
            assert self.config["source_hashes"] == source_hashes, "Source changed; resume requires the recorded code."
            assert self.config["baseline"] == str(self.baseline)
            self.smoke = self.config["smoke_only"]
            self.epochs = self.config["epochs"]
            self.matrix = [tuple(x) for x in self.config["matrix"]]
        else:
            self.config = {
                "stage": "5.3", "strategy": "direct full-network fine-tuning; no frozen-head warmup",
                "baseline": str(self.baseline), "matrix": self.matrix, "smoke_only": self.smoke,
                "fractions_percent": list(FRACTIONS), "schemes": list(SCHEMES), "seeds": list(SEEDS),
                "epochs": self.epochs, "batch_size": BATCH, "evaluation_batch_size": 128,
                "optimizer": "Adam", "learning_rate": .0001, "loss": "unweighted cross entropy",
                "pretrained_weights": "EfficientNet_B0_Weights.IMAGENET1K_V1",
                "classifier": "Dropout(0.2), Linear(1280,4)", "image_size": 224,
                "backbone_mode": "train: all parameters learn; BatchNorm buffers and stochastic depth active",
                "evaluation_mode": "eval: one untransformed original and one softmax vector; no TTA",
                "augment_train_only": True, "evaluation_views": ["original"],
                "normalization_mean": [.485, .456, .406], "normalization_std": [.229, .224, .225],
                "tf32": False, "automatic_mixed_precision": False, "memory_format": "contiguous NCHW",
                "input_cache": "uint8 transformed input pixels only; NO frozen features",
                "initialization": "same initial ImageNet model and random classifier as paired Freeze seed",
                "checkpoint_selection": "highest validation original-only macro-F1; earliest epoch on exact ties",
                "comparison": "paired by fraction, scheme, seed; training manifests and batch order identical",
                "test_policy": "lock all validation choices and weight hashes before test predictions",
                "comparison_limits": "strategy recipes differ in learning rate and backbone training mode; historical test access",
                "split_sha256": SPLIT_SHA256, "source_hashes": source_hashes,
                "gpu": torch.cuda.get_device_name(), "torch": str(torch.__version__),
            }
            self.config.update(dataset_provenance())
            write_json(self.run_dir / "config.json", self.config)
            self.analysis_rules = {
                "primary_metric": "original-only per-original validation macro-F1",
                "within_strategy_scheme_selection": "same .005 mean tolerance as 5.2; fewer entries then lower SD",
                "paired_difference": "Fine-tune minus Freeze at the same fraction, scheme and seed",
                "strategy_comparison": "report observed validation means and paired deltas; no significance claim or new equivalence threshold",
                "test_gate": "all validation results and checkpoint hashes locked before any new test prediction",
                "runtime": "full image forward/backward timing is not a matched denominator for cached Freeze-head timings",
            }
            write_json(self.run_dir / "analysis_rules.json", self.analysis_rules)
            for name in ("split_manifest.csv", "input_audit.csv", "original_counts.csv", "subset_audit.csv", "training_manifest_summary.csv", "augmentation_preview.png"):
                shutil.copy2(self.baseline / name, self.run_dir / name)
            shutil.copytree(self.baseline / "manifests", self.run_dir / "manifests")
            reference = self.run_dir / "freeze_reference"
            reference.mkdir()
            for name in ("summary.csv", "validation_selection.csv", "config.json", "acceptance.json"):
                shutil.copy2(self.baseline / name, reference / name)
            for percent, scheme, seed in self.matrix:
                destination = folder(reference, percent, scheme, seed)
                destination.mkdir(parents=True)
                for name in ("result.json", "test_metrics.json", "shuffle_orders.npz"):
                    shutil.copy2(folder(self.baseline, percent, scheme, seed) / name, destination / name)
            manifest_hashes = {str(p.relative_to(self.run_dir)): file_hash(p) for p in (self.run_dir / "manifests").iterdir()}
            write_json(self.run_dir / "manifest_hashes.json", manifest_hashes)
            code = self.run_dir / "code"
            code.mkdir()
            shutil.copy2(_DATASET_ROOT / "dataset_protocol.py", code / "dataset_protocol.py")
            for name in SOURCE_FILES:
                shutil.copy2(Path(__file__).with_name(name), code / name)
            requirements = Path(__file__).with_name("requirements.txt")
            shutil.copy2(requirements if requirements.exists() else ROOT / "requirements.txt", code / "requirements.txt")
        self.frame = pd.read_csv(self.run_dir / "split_manifest.csv")
        assert not self.frame.groupby("source_group").split.nunique().gt(1).any()
        self.rows = {split: self.frame.loc[self.frame.split == split].reset_index(drop=True) for split in ("train", "validation", "test")}
        self.labels = {split: x["class"].map(dict(zip(CLASSES, range(4)))).to_numpy() for split, x in self.rows.items()}
        self.images = {"train": [], "validation": []}
        audit = pd.read_csv(self.run_dir / "input_audit.csv")
        for row in audit.itertuples(index=False):
            assert file_hash(DATA / row.path) == row.sha256, f"Input changed: {row.path}"
        for split in self.images:
            for row in self.rows[split].itertuples(index=False):
                with Image.open(DATA / row.path) as image:
                    assert image.mode == "RGB" and image.size == (224, 224)
                    self.images[split].append(image.copy())
        for relative, digest in json.loads((self.run_dir / "manifest_hashes.json").read_text()).items():
            assert file_hash(self.run_dir / relative) == digest
        self.cache_pixels("train")
        self.cache_pixels("validation")
        self.check_evaluation_parity()
        write_json(self.run_dir / "preflight.json", {"passed": True, "training_cases": len(self.matrix),
            "input_images_hashed": len(audit), "identical_baseline_manifests": True, "raw_pixel_cache_only": True})
        self.status("ready", planned_training_runs=len(self.matrix))
        print(f"Preflight passed: {len(self.matrix)} cases. Run: {self.run_dir}", flush=True)

    def cache_pixels(self, split):
        if split == "test":
            self.images[split] = []
            for row in self.rows[split].itertuples(index=False):
                with Image.open(DATA / row.path) as image:
                    self.images[split].append(image.convert("RGB"))
        pairs = [(i, v) for i in range(len(self.rows[split]))
                 for v in (range(6) if split == "train" and self.labels[split][i] != 0 else (0,))]
        cache = torch.empty((len(pairs), 3, 224, 224), dtype=torch.uint8, device=self.device)
        lookup = np.full((len(self.rows[split]), 6), -1, dtype=np.int32)
        for offset in range(0, len(pairs), 128):
            batch = pairs[offset:offset + 128]
            values = torch.stack([pil_to_tensor(apply_view(self.images[split][i], v)) for i, v in batch])
            cache[offset:offset + len(batch)].copy_(values)
            for position, (i, v) in enumerate(batch, offset):
                lookup[i, v] = position
        self.pixel_cache[split] = cache
        if split == "train":
            self.train_lookup = lookup
        print(f"Cached uint8 input pixels: {split}, {len(pairs)} views", flush=True)

    @torch.inference_mode()
    def evaluate(self, model, split, target=None, return_probabilities=False):
        model.eval()
        probabilities = torch.cat([model(self.normalize(batch)).softmax(1) for batch in self.pixel_cache[split].split(128)]).cpu().numpy().reshape(-1, 1, 4)
        means = probabilities[:, 0].astype(np.float64)
        truth = self.labels[split]
        scores = {"original": metrics(truth, means), "single_view": metrics(truth, probabilities[:, 0]),
                  "original_images": len(truth), "view_count": len(truth)}
        if target is not None:
            base = self.rows[split]
            versions = base.iloc[np.repeat(np.arange(len(base)), 1)].reset_index(drop=True).copy()
            versions.insert(0, "original_index", np.repeat(np.arange(len(base)), 1))
            versions["view_id"] = np.tile(np.arange(1), len(base))
            versions["view"] = versions.view_id.map(dict(enumerate(VIEWS)))
            versions[[f"p_{name}" for name in CLASSES]] = probabilities.astype(np.float64).reshape(-1, 4)
            versions.to_csv(target / f"{split}_view_probabilities.csv", index=False)
            originals = base.copy()
            originals[[f"p_{name}" for name in CLASSES]] = means
            originals["prediction"] = [CLASSES[x] for x in means.argmax(1)]
            originals["single_view_prediction"] = [CLASSES[x] for x in probabilities[:, 0].argmax(1)]
            originals.to_csv(target / f"{split}_original_predictions.csv", index=False)
            pd.DataFrame(scores["original"]["confusion_matrix"], index=CLASSES, columns=CLASSES).to_csv(target / f"{split}_confusion_matrix.csv")
        return (scores, means) if return_probabilities else scores

    def check_evaluation_parity(self):
        target = folder(self.baseline, 100, "U1", 42)
        model = build_model(42, self.device)
        checkpoint = torch.load(target / "best.pt", map_location=self.device, weights_only=True)
        model.load_state_dict(checkpoint["state_dict"])
        scores, probabilities = self.evaluate(model, "validation", return_probabilities=True)
        expected = pd.read_csv(target / "validation_original_predictions.csv", float_precision="round_trip")[[f"p_{name}" for name in CLASSES]].to_numpy()
        assert np.allclose(probabilities, expected, atol=1e-5, rtol=1e-4)
        assert scores["original"] == json.loads((target / "result.json").read_text())["validation"]["original"]
        write_json(self.run_dir / "evaluation_parity.json", {"passed": True,
            "max_probability_difference": float(np.max(np.abs(probabilities - expected))), "macro_f1": scores["original"]["macro_f1"]})
        del model, checkpoint
        torch.cuda.empty_cache()

    def train_case(self, percent, scheme, seed):
        target = folder(self.run_dir, percent, scheme, seed)
        target.mkdir(parents=True, exist_ok=True)
        model = build_model(seed, self.device).requires_grad_(True)
        initial_hash = state_hash(model.state_dict())
        reference = json.loads((folder(self.run_dir / "freeze_reference", percent, scheme, seed) / "result.json").read_text())
        assert initial_hash == reference["initial_model_sha256"]
        initial_parameters = parameter_hash(model.features)
        initial_buffers = buffer_hash(model.features)
        initial_head = parameter_hash(model.classifier)
        optimizer = torch.optim.Adam(model.parameters(), lr=.0001)
        manifest = pd.read_csv(self.run_dir / "manifests" / f"entries_{percent}_{scheme}_seed{seed}.csv")
        indices = manifest.original_index.to_numpy(dtype=np.int32)
        views = manifest.view_id.to_numpy(dtype=np.uint8)
        pixel_indices = self.train_lookup[indices, views]
        assert (pixel_indices >= 0).all()
        entry_ids = torch.tensor(pixel_indices.astype(np.int64), device=self.device)
        labels = torch.tensor(self.labels["train"][indices], dtype=torch.long, device=self.device)
        schedule_source = folder(self.run_dir / "freeze_reference", percent, scheme, seed) / "shuffle_orders.npz"
        shutil.copy2(schedule_source, target / "shuffle_orders.npz")
        with np.load(schedule_source) as archive:
            orders = [archive[f"cycle{epoch}"].copy() for epoch in range(1, self.epochs + 1)]
        history, first_epoch, best_score, best_epoch, best_state, carried_seconds = [], 1, -1., 0, None, 0.
        active_path = self.run_dir / "resume_state.pt"
        case_id = f"{percent}/{scheme}/{seed}"
        if self.resuming and active_path.exists():
            active = torch.load(active_path, map_location="cpu", weights_only=True)
            if active["case_id"] == case_id:
                model.load_state_dict(active["model"])
                optimizer.load_state_dict(active["optimizer"])
                history, first_epoch = active["history"], active["epoch"] + 1
                best_score, best_epoch, best_state = active["best_score"], active["best_epoch"], active["best_state"]
                carried_seconds = active["elapsed_seconds"]
                torch.set_rng_state(active["torch_rng"])
                torch.cuda.set_rng_state(active["cuda_rng"])
                print(f"Resuming {case_id} at epoch {first_epoch}", flush=True)
            del active
        started = self.clock()
        for epoch in range(first_epoch, self.epochs + 1):
            model.train()
            assert all(p.requires_grad for p in model.parameters())
            assert all(m.training for m in model.features.modules())
            train_started = self.clock()
            numerator = torch.zeros((), device=self.device)
            order = orders[epoch - 1]
            for offset in range(0, len(order), BATCH):
                positions = torch.tensor(order[offset:offset + BATCH].astype(np.int64), device=self.device)
                inputs = self.normalize(self.pixel_cache["train"][entry_ids[positions]])
                optimizer.zero_grad(set_to_none=True)
                loss = torch.nn.functional.cross_entropy(model(inputs), labels[positions])
                if not torch.isfinite(loss):
                    raise RuntimeError(f"Nonfinite loss: {case_id}, epoch {epoch}")
                loss.backward()
                if offset == 0:
                    assert model.features[0][0].weight.grad is not None
                    assert torch.isfinite(model.features[0][0].weight.grad).all()
                    assert model.features[0][0].weight.grad.abs().sum() > 0
                optimizer.step()
                numerator += loss.detach() * len(positions)
            train_seconds = self.clock() - train_started
            validation_started = self.clock()
            validation = self.evaluate(model, "validation")
            validation_seconds = self.clock() - validation_started
            score = validation["original"]["macro_f1"]
            if score > best_score:
                best_score, best_epoch, best_state = score, epoch, cpu_state(model)
            history.append({"epoch": epoch, "updates": epoch * int(np.ceil(len(indices) / BATCH)),
                "train_reads": epoch * len(indices), "train_loss": float(numerator.item() / len(indices)),
                "validation_macro_f1": score, "train_seconds": train_seconds, "validation_seconds": validation_seconds})
            pd.DataFrame(history).to_csv(target / "history.csv", index=False)
            self.status("training", scheme=scheme, seed=seed, epoch=epoch, validation_macro_f1=score, best_macro_f1=best_score)
            print(f"Fine-tune {percent}% {scheme} seed{seed} epoch{epoch:02d}/{self.epochs} val={score:.6f} train={train_seconds:.1f}s eval={validation_seconds:.1f}s", flush=True)
            active = {"case_id": case_id, "epoch": epoch, "model": cpu_state(model), "optimizer": optimizer.state_dict(),
                "history": history, "best_score": best_score, "best_epoch": best_epoch, "best_state": best_state,
                "elapsed_seconds": carried_seconds + self.clock() - started,
                "torch_rng": torch.get_rng_state(), "cuda_rng": torch.cuda.get_rng_state()}
            temporary = active_path.with_suffix(".tmp")
            torch.save(active, temporary)
            temporary.replace(active_path)
            del active
        elapsed = carried_seconds + self.clock() - started
        model.load_state_dict(best_state)
        validation = self.evaluate(model, "validation", target)
        assert validation["original"]["macro_f1"] == best_score
        assert parameter_hash(model.features) != initial_parameters
        assert parameter_hash(model.classifier) != initial_head
        assert buffer_hash(model.features) != initial_buffers
        saved = {"state_dict": cpu_state(model), "classes": list(CLASSES), "fraction_percent": percent,
            "scheme": scheme, "seed": seed, "best_epoch": best_epoch, "validation_macro_f1": best_score,
            "strategy": "Fine-tune", "config": self.config}
        torch.save(saved, target / "best.pt")
        record = {"fraction_percent": percent, "scheme": scheme, "seed": seed, "phase": "primary",
            "original_images": reference["original_images"], "entries_per_cycle": len(indices),
            "train_reads": len(indices) * self.epochs, "train_updates": int(np.ceil(len(indices) / BATCH)) * self.epochs,
            "best_epoch": best_epoch, "validation": validation, "training_loop_seconds": elapsed,
            "initial_model_sha256": initial_hash, "initial_backbone_parameters_sha256": initial_parameters,
            "initial_backbone_buffers_sha256": initial_buffers, "backbone_updated": True, "batchnorm_buffers_updated": True,
            "classifier_updated": True, "manifest_sha256": digest_arrays(indices, views),
            "shuffle_sha256": digest_arrays(*orders), "checkpoint_sha256": file_hash(target / "best.pt"),
            "checkpoint": str((target / "best.pt").relative_to(self.run_dir)), "completed": True}
        assert record["manifest_sha256"] == reference["manifest_sha256"]
        if not self.smoke:
            assert record["shuffle_sha256"] == reference["shuffle_sha256"]
        write_json(target / "result.json", record)
        self.records.append(record)
        del model, optimizer, best_state, saved
        torch.cuda.empty_cache()

    def paired_comparison(self, include_test=False):
        fine = pd.read_csv(self.run_dir / ("all_runs.csv" if include_test else "validation_runs.csv"))
        paired = []
        for row in fine.itertuples(index=False):
            reference_folder = folder(self.run_dir / "freeze_reference", row.fraction_percent, row.scheme, row.seed)
            scores = json.loads((reference_folder / ("result.json" if row.split == "validation" else "test_metrics.json")).read_text())
            frozen = scores["validation"] if row.split == "validation" else scores
            paired.append({"split": row.split, "fraction_percent": row.fraction_percent, "scheme": row.scheme,
                "seed": row.seed, "freeze_macro_f1": frozen["original"]["macro_f1"], "fine_tune_macro_f1": row.macro_f1,
                "delta_fine_minus_freeze": row.macro_f1 - frozen["original"]["macro_f1"]})
        table = pd.DataFrame(paired)
        stem = "paired_comparison" if include_test else "paired_validation"
        table.to_csv(self.run_dir / f"{stem}_runs.csv", index=False)
        summary = table.groupby(["split", "fraction_percent", "scheme"], as_index=False).agg(
            freeze_mean=("freeze_macro_f1", "mean"), fine_tune_mean=("fine_tune_macro_f1", "mean"),
            delta_mean=("delta_fine_minus_freeze", "mean"), delta_std=("delta_fine_minus_freeze", "std"))
        summary.to_csv(self.run_dir / f"{stem}_summary.csv", index=False)
        return summary

    def run(self):
        self.prepare()
        lock_path = self.run_dir / "evaluation_lock.json"
        if lock_path.exists():
            self.verify_lock()
        for percent, scheme, seed in self.matrix:
            self.current_fraction = percent
            target = folder(self.run_dir, percent, scheme, seed)
            if (target / "result.json").exists():
                record = json.loads((target / "result.json").read_text())
                assert record["completed"] and file_hash(target / "best.pt") == record["checkpoint_sha256"]
                self.records.append(record)
                continue
            assert not lock_path.exists(), "Cannot train after validation has been locked."
            self.train_case(percent, scheme, seed)
        if self.smoke:
            verify_case(self.run_dir, *self.matrix[0], test=False)
            self.status("smoke_passed", backbone_updated=True, batchnorm_updated=True, test_evaluations=0)
            print(f"SMOKE PASSED: {self.run_dir}", flush=True)
            return
        if not lock_path.exists():
            self.aggregate()
            self.paired_comparison()
            self.lock()
            lock = json.loads(lock_path.read_text())
            lock["files"].update({name: file_hash(self.run_dir / name) for name in ("paired_validation_runs.csv", "paired_validation_summary.csv", "manifest_hashes.json")})
            write_json(lock_path, lock)
        self.verify_lock()
        self.status("validation_locked", test_evaluations=0)
        self.cache_pixels("test")
        for count, record in enumerate(self.records, 1):
            target = folder(self.run_dir, record["fraction_percent"], record["scheme"], record["seed"])
            if not (target / "test_metrics.json").exists():
                saved = torch.load(target / "best.pt", map_location=self.device, weights_only=True)
                model = build_model(record["seed"], self.device)
                model.load_state_dict(saved["state_dict"])
                scores = self.evaluate(model, "test", target)
                write_json(target / "test_metrics.json", scores)
                del model, saved
            if count % 15 == 0:
                self.status("test_evaluation", completed_test_evaluations=count)
        summary = self.aggregate(include_test=True)
        paired = self.paired_comparison(include_test=True)
        self.report(summary, paired)
        self.status("checking")
        check_run(self.run_dir)
        self.status("complete", test_evaluations=90, elapsed_this_process_seconds=time.perf_counter() - self.started)
        write_json(self.run_dir.parents[1] / "latest_run.json", {"directory": str(self.run_dir), "phase": "complete", "training_runs": 90})
        self.write_entrypoints()
        print(f"COMPLETE: {self.run_dir}", flush=True)

    def verify_lock(self):
        lock = json.loads((self.run_dir / "evaluation_lock.json").read_text())
        for name, digest in lock["files"].items():
            assert file_hash(self.run_dir / name) == digest, f"Locked artifact changed: {name}"

    def report(self, summary, paired):
        import matplotlib.pyplot as plt
        figure, axes = plt.subplots(2, 5, figsize=(18, 7), sharex=True, sharey=True)
        freeze = pd.read_csv(self.run_dir / "freeze_reference/summary.csv")
        for column, scheme in enumerate(SCHEMES):
            for row, split in enumerate(("validation", "test")):
                axis = axes[row, column]
                for table, label in ((freeze, "Freeze"), (summary, "Fine-tune")):
                    part = table[(table.scheme == scheme) & (table.split == split)].sort_values("fraction_percent")
                    axis.errorbar(part.fraction_percent, part.macro_f1_mean, yerr=part.macro_f1_std, marker="o", capsize=2, label=label)
                axis.set_title(f"{scheme} / {split}")
                axis.set_ylim(0, 1)
                axis.set_xticks((10, 30, 50, 75, 100))
                axis.grid(alpha=.2)
                if row == 1: axis.set_xlabel("Training originals (%)")
                if column == 0: axis.set_ylabel("Macro-F1 (mean +/- sample SD)")
        axes[0, 0].legend()
        figure.tight_layout()
        figure.savefig(self.run_dir / "freeze_vs_fine_tune.png", dpi=170)
        plt.close(figure)
        sections = ["# 5.3 Fine-tuning Compared With Freeze", "",
            "Completed 90 direct full-network fine-tuning runs, paired with the 90 accepted Freeze runs from stage 5.2. Fractions, schemes, original subsets, augmented entries, batch order, initialization, validation/test identities and original-only evaluation are matched.",
            "", "## Training Protocol", "Fine-tune starts from the same ImageNet-pretrained EfficientNet-B0 and seeded four-class classifier as Freeze. All parameters learn from the first batch; there is no frozen-head warmup. Adam uses a learning rate of 0.0001, batch size 32, unweighted cross-entropy and 15 epochs. The backbone is in training mode: BatchNorm running statistics and stochastic depth are active. FP32 is used; TF32 and automatic mixed precision are disabled. Only uint8 input pixels are cached; every step executes the full model with gradients.",
            "Freeze used a learning rate of 0.001 and kept the backbone in evaluation mode. This compares two strategy recipes, not an isolated change in parameter trainability. Test scores are descriptive and do not affect checkpoint selection. All validation choices and weights were locked before new test predictions.",
            "", "## Comparison Figure", "![Freeze versus Fine-tune across fractions and schemes](freeze_vs_fine_tune.png)",
            "Error bars are sample standard deviations across three seeds, not confidence intervals."]
        for split in ("validation", "test"):
            sections += ["", f"## {split.title()} Mean Macro-F1: Freeze / Fine-tune / Difference",
                "| Original fraction | U1 | U2 | U3 | U4 | U5 |", "|---|---|---|---|---|---|"]
            indexed = paired[paired.split == split].set_index(["fraction_percent", "scheme"])
            for percent in reversed(FRACTIONS):
                values = [f"{indexed.loc[(percent,s),'freeze_mean']:.4f} / {indexed.loc[(percent,s),'fine_tune_mean']:.4f} / {indexed.loc[(percent,s),'delta_mean']:+.4f}" for s in SCHEMES]
                sections.append(f"| {percent}% | " + " | ".join(values) + " |")
        sections += ["", "## Interpretation and Artifacts", "Positive differences favor Fine-tune. Exact paired values and sample standard deviations are in `paired_comparison_runs.csv` and `paired_comparison_summary.csv`. `summary.csv` and `per_class_summary.csv` contain Fine-tune metrics. Every fraction/scheme/seed retains its checkpoint, history, shuffle order, per-view probabilities, original-image predictions and confusion matrices.",
            "Fine-tune timings include image forwards, backbone backpropagation and validation. Recorded Freeze timings cover cached-feature head training and validation, so a direct runtime ratio would mix different scopes. At low fractions, 15 epochs also yield fewer updates. Three seeds do not replace independent source-group splits; low-fraction variation combines sampling and training randomness. Foam has few independent sources, and the test set was inspected in earlier stages. No statistical significance or universal optimum is claimed.",
            "", "## Verification", "All original manifests and per-epoch shuffle orders match their Freeze counterparts. Initial weights match by seed; learned backbone parameters, classifier parameters and BatchNorm buffers change. Saved probabilities are reaggregated independently, checkpoints are reloaded, and locked artifacts are rehashed. `acceptance.json` records final verification. `resume_state.pt` supports epoch-boundary recovery."]
        text = "\n\n".join("\n".join(x) if isinstance(x, list) else x for x in self._paragraphs(sections)) + "\n"
        (self.run_dir / "REPORT.md").write_text(text, encoding="utf-8")

    def write_entrypoints(self):
        from original_only_reports import write_report
        write_report(self.run_dir, "5.3")



def verify_case(root, percent, scheme, seed, test=True):
    root = Path(root)
    target = folder(root, percent, scheme, seed)
    record = json.loads((target / "result.json").read_text())
    reference = json.loads((folder(root / "freeze_reference", percent, scheme, seed) / "result.json").read_text())
    assert record["completed"] and file_hash(target / "best.pt") == record["checkpoint_sha256"]
    assert record["initial_model_sha256"] == reference["initial_model_sha256"]
    assert record["manifest_sha256"] == reference["manifest_sha256"]
    history = pd.read_csv(target / "history.csv")
    assert int(history.iloc[history.validation_macro_f1.to_numpy().argmax()].epoch) == record["best_epoch"]
    saved = torch.load(target / "best.pt", map_location="cpu", weights_only=True)
    backbone = {k.removeprefix("features."): v for k, v in saved["state_dict"].items() if k.startswith("features.")}
    # Distinguish learned parameters from running buffers, which also change in train mode.
    params = {k: v for k, v in backbone.items() if not any(x in k for x in ("running_mean", "running_var", "num_batches_tracked"))}
    buffers = {k: v for k, v in backbone.items() if any(x in k for x in ("running_mean", "running_var", "num_batches_tracked"))}
    assert state_hash(params) != record["initial_backbone_parameters_sha256"]
    assert state_hash(buffers) != record["initial_backbone_buffers_sha256"]
    assert saved["best_epoch"] == record["best_epoch"]
    assert saved["validation_macro_f1"] == record["validation"]["original"]["macro_f1"]
    config = json.loads((root / "config.json").read_text(encoding="utf-8"))
    assert history.epoch.tolist() == list(range(1, config["epochs"] + 1))
    if not config["smoke_only"]:
        assert len(history) == 15
        assert file_hash(target / "shuffle_orders.npz") == file_hash(folder(root / "freeze_reference", percent, scheme, seed) / "shuffle_orders.npz")
        assert record["shuffle_sha256"] == reference["shuffle_sha256"]
        assert record["train_reads"] == reference["train_reads"] and record["train_updates"] == reference["train_updates"]
    frame = pd.read_csv(root / "split_manifest.csv")
    for split in (("validation", "test") if test else ("validation",)):
        originals = frame.loc[frame.split == split].reset_index(drop=True)
        versions = pd.read_csv(target / f"{split}_view_probabilities.csv", float_precision="round_trip")
        fixed = pd.read_csv(root / "manifests" / f"{split}_originals.csv")
        assert versions[["path", "class", "source_group", "split", "view_id"]].equals(fixed[["path", "class", "source_group", "split", "view_id"]])
        probabilities = versions[[f"p_{x}" for x in CLASSES]].to_numpy().reshape(-1, 1, 4)
        assert np.isfinite(probabilities).all() and (probabilities >= 0).all()
        assert np.allclose(probabilities.sum(2), 1, atol=1e-6)
        means = probabilities[:, 0]
        predictions = pd.read_csv(target / f"{split}_original_predictions.csv", float_precision="round_trip")
        assert predictions.path.tolist() == originals.path.tolist()
        assert np.array_equal(means, predictions[[f"p_{x}" for x in CLASSES]].to_numpy())
        truth = originals["class"].map(dict(zip(CLASSES, range(4)))).to_numpy()
        scores = record["validation"] if split == "validation" else json.loads((target / "test_metrics.json").read_text())
        assert metrics(truth, means) == scores["original"]
        assert metrics(truth, probabilities[:, 0]) == scores["single_view"]
    del saved
    return record


def check_run(root):
    root = Path(root)
    config = json.loads((root / "config.json").read_text())
    assert not config["smoke_only"] and len(config["matrix"]) == 90
    assert file_hash(root / "split_manifest.csv") == SPLIT_SHA256
    frame = pd.read_csv(root / "split_manifest.csv")
    assert not frame.groupby("source_group").split.nunique().gt(1).any()
    assert config["augment_train_only"] and config["evaluation_views"] == ["original"]
    for split in ("validation", "test"):
        check_original_manifest(root, frame, split)
    for name, digest in json.loads((root / "manifest_hashes.json").read_text()).items():
        assert file_hash(root / name) == digest
    lock = json.loads((root / "evaluation_lock.json").read_text())
    assert lock["training_runs"] == 90 and lock["test_evaluations_before_lock"] == 0
    for name, digest in lock["files"].items():
        assert file_hash(root / name) == digest
    records = [verify_case(root, *case) for case in config["matrix"]]
    assert len(list(root.glob("fraction_*/primary/U*/seed*/best.pt"))) == 90
    assert len(list(root.glob("fraction_*/primary/U*/seed*/test_metrics.json"))) == 90
    paired = pd.read_csv(root / "paired_comparison_runs.csv")
    assert len(paired) == 180
    assert np.allclose(paired.fine_tune_macro_f1 - paired.freeze_macro_f1, paired.delta_fine_minus_freeze, atol=1e-14, rtol=0)
    for row in pd.read_csv(root / "summary.csv").itertuples(index=False):
        values = []
        for record in records:
            if record["fraction_percent"] == row.fraction_percent and record["scheme"] == row.scheme:
                scores = record["validation"] if row.split == "validation" else json.loads((folder(root, row.fraction_percent, row.scheme, record["seed"]) / "test_metrics.json").read_text())
                values.append(scores["original"]["macro_f1"])
        assert len(values) == 3 and np.isclose(np.mean(values), row.macro_f1_mean, atol=1e-14, rtol=0)
        assert np.isclose(np.std(values, ddof=1), row.macro_f1_std, atol=1e-14, rtol=0)
    receipt = {"passed": True, "augment_train_only": True, "evaluation_views": ["original"],
        "validation_prediction_rows": 674, "test_prediction_rows": 772,
        "fine_tune_training_runs": 90, "paired_freeze_runs": 90, "test_evaluations": 90,
        "same_initial_weights": True, "identical_manifests_and_batch_order": True, "backbone_parameters_updated": True,
        "batchnorm_buffers_updated": True, "probabilities_reaggregated": True, "validation_locked_before_test": True}
    write_json(root / "acceptance.json", receipt)
    print(json.dumps(receipt), flush=True)
    return receipt


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    sys.stderr.reconfigure(encoding="utf-8")
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-root", type=Path)
    parser.add_argument("--baseline", type=Path)
    parser.add_argument("--resume", type=Path)
    parser.add_argument("--check", type=Path)
    parser.add_argument("--smoke", action="store_true")
    args = parser.parse_args()
    if args.check:
        check_run(args.check)
    else:
        experiment = FineTune(args.output_root, args.baseline, args.resume, args.smoke)
        try:
            experiment.run()
        except BaseException as error:
            experiment.status("interrupted" if isinstance(error, KeyboardInterrupt) else "failed", error=repr(error))
            raise
