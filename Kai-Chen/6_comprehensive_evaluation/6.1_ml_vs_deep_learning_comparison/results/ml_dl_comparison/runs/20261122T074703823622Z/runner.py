"""RF/SVM versus six existing transfer-learning recipes, with auditable test gating.

Run: .venv/Scripts/python scripts/ml_dl_comparison.py
Resume: ... --resume results/ml_dl_comparison/runs/RUN
Verify: ... --check results/ml_dl_comparison/runs/RUN
"""
import argparse
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
from functools import partial
import hashlib
from importlib.metadata import version
import itertools
import json
import os
from pathlib import Path
import shutil
import sys
import time

import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from PIL import Image
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import classification_report, confusion_matrix
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC
from skimage.color import rgb2gray, rgb2hsv
from skimage.feature import hog, local_binary_pattern
from skimage.util import img_as_ubyte

WORKSPACE = Path(__file__).resolve().parents[1]
CLASSES = ("hard", "line", "pellet", "foam")
SEEDS = (42, 43, 44)
VIEWS = ("original", "horizontal", "vertical", "both")
BACKBONES = ("ResNet-18", "EfficientNet-B0", "MobileViT-Small")
STRATEGIES = ("Freeze", "Fine-tune")
MANIFEST_HASH = "16f44dbebf8b2346f2065ff27af6620312d82b2308bce93c148d4f80d4f9340a"
FEATURE_SPEC = {"dimension": 6142, "hog": {"orientations": 9, "pixels_per_cell": [16, 16],
    "cells_per_block": [2, 2], "block_norm": "L2-Hys"},
    "lbp": {"P": 8, "R": 1, "method": "uniform", "bins": 10}, "hsv_bins_per_channel": 16}


def read(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def write(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False), encoding="utf-8")
    temporary.replace(path)


def sha(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(partial(stream.read, 1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def require(condition, message):
    if not condition:
        raise ValueError(message)


def labels(rows):
    values = rows["class"].map(dict(zip(CLASSES, range(4))))
    require(values.notna().all(), "Unknown class")
    return values.to_numpy(dtype=np.int64)


def apply_view(rgb, view):
    if view in ("horizontal", "both"):
        rgb = rgb[:, ::-1]
    if view in ("vertical", "both"):
        rgb = rgb[::-1]
    require(view in VIEWS, f"Unknown view: {view}")
    return np.ascontiguousarray(rgb)


def features(rgb):
    require(rgb.shape == (224, 224, 3) and rgb.dtype == np.uint8, "Expected 224x224 uint8 RGB")
    gray = rgb2gray(rgb)
    gradient = hog(gray, orientations=9, pixels_per_cell=(16, 16), cells_per_block=(2, 2),
                   block_norm="L2-Hys", transform_sqrt=False, feature_vector=True)
    texture = local_binary_pattern(img_as_ubyte(gray), 8, 1, method="uniform")
    lbp = np.histogram(texture, bins=np.arange(11))[0].astype(float)
    lbp /= lbp.sum()
    hsv = rgb2hsv(rgb)
    colors = [np.histogram(hsv[:, :, c], bins=16, range=(0, 1))[0] / (224 * 224) for c in range(3)]
    value = np.concatenate([gradient, lbp, *colors]).astype(np.float32)
    require(value.shape == (6142,) and np.isfinite(value).all(), "Invalid feature vector")
    return value


def metrics(truth, predicted):
    matrix = confusion_matrix(truth, predicted, labels=range(4))
    per_class = classification_report(truth, predicted, labels=range(4), target_names=CLASSES,
                                      zero_division=0, output_dict=True)
    return {"macro_f1": float(per_class["macro avg"]["f1-score"]),
            "accuracy": float(np.mean(np.asarray(truth) == predicted)),
            "balanced_accuracy": float(np.mean([per_class[c]["recall"] for c in CLASSES])),
            "per_class": {c: per_class[c] for c in CLASSES}, "confusion_matrix": matrix.tolist()}


def prediction_table(rows, predicted):
    table = rows.copy()
    table["view_id"] = 0
    table["prediction"] = [CLASSES[int(p)] for p in predicted]
    return table


def check_predictions(path, rows, expected=None):
    table = pd.read_csv(path, float_precision="round_trip")
    require(len(table) == len(rows) and table.path.is_unique, f"Wrong prediction count: {path}")
    for column in ("path", "class", "source_group", "split"):
        require(table[column].tolist() == rows[column].tolist(), f"Misaligned {column}: {path}")
    require(table.view_id.eq(0).all(), f"Evaluation augmentation: {path}")
    predicted = table.prediction.map(dict(zip(CLASSES, range(4))))
    require(predicted.notna().all(), f"Invalid predicted class: {path}")
    if "p_hard" in table:
        probs = table[[f"p_{c}" for c in CLASSES]].to_numpy()
        require(np.isfinite(probs).all() and (probs >= 0).all() and
                np.allclose(probs.sum(1), 1, atol=1e-6), f"Invalid probabilities: {path}")
        require(np.array_equal(probs.argmax(1), predicted), f"Probability/label mismatch: {path}")
    result = metrics(labels(rows), predicted.to_numpy())
    if expected is not None:
        for key in ("macro_f1", "accuracy", "balanced_accuracy"):
            require(np.isclose(result[key], expected[key], atol=1e-12, rtol=0), f"Metric mismatch {path}: {key}")
        require(result["confusion_matrix"] == expected["confusion_matrix"], f"Confusion matrix mismatch: {path}")
        for c in CLASSES:
            for key in ("precision", "recall", "f1-score", "support"):
                require(np.isclose(result["per_class"][c][key], expected["per_class"][c][key], atol=1e-12, rtol=0),
                        f"Per-class metric mismatch: {path}, {c}, {key}")
    return predicted.to_numpy(), result


def audit_dataset(root):
    base = root / "1_image_preprocessing/1.3_image_dataset"
    manifest = base / "deduplication/dataset_manifest.csv"
    require(sha(manifest) == MANIFEST_HASH, "Canonical manifest changed")
    frame = pd.read_csv(manifest)
    require(len(frame) == 4100 and frame.path.is_unique and frame.file_sha256.is_unique and
            frame.pixel_sha256.is_unique, "Dataset is not deduplicated")
    require(frame.split.value_counts().to_dict() == {"train": 2654, "test": 772, "validation": 674}, "Wrong split")
    require(frame.groupby("source_group").split.nunique().max() == 1, "Source group crosses splits")
    counts = np.bincount(labels(frame[frame.split == "train"]), minlength=4)
    require(counts.tolist() == [1746, 477, 317, 114], "Wrong train class counts")
    contract = read(root / "deduplication_revision/data_contract.json")
    require(contract["manifest_sha256"] == MANIFEST_HASH, "Contract manifest mismatch")
    image_root, raw_root = base / "Bilinear_deduplicated", base / "original_data/deduplicated"
    require({p.relative_to(image_root).as_posix() for p in image_root.rglob("*.png")} == set(frame.path),
            "Image directory differs from manifest")
    audit = []
    for row in frame.itertuples(index=False):
        for name in ("path", "raw_path"):
            relative = Path(getattr(row, name))
            require(not relative.is_absolute() and len(relative.parts) == 2 and relative.parts[0] == row[1]
                    and ".." not in relative.parts, "Unsafe image path")
        require(sha(raw_root / row.raw_path) == row.file_sha256, f"Changed original: {row.raw_path}")
        with Image.open(image_root / row.path) as im:
            require(im.mode == "RGB" and im.size == (224, 224), f"Wrong image format: {row.path}")
        audit.append({"path": row.path, "split": row.split, "sha256": sha(image_root / row.path)})
    identity = hashlib.sha256(json.dumps({"manifest_sha256": MANIFEST_HASH, "images": audit},
                                       sort_keys=True, separators=(",", ":")).encode()).hexdigest()
    require(identity == contract["data_identity_sha256"], "Dataset content differs from frozen audit")
    return frame, image_root, {"manifest_sha256": MANIFEST_HASH, "data_identity_sha256": identity,
                               "input_audit": audit, "train_counts": counts.tolist()}


def feature_cache(run, split, rows, image_root, identity, workers):
    directory = run / "features"
    directory.mkdir(exist_ok=True)
    path, meta = directory / f"{split}.npy", directory / f"{split}.json"
    spec = {"data_identity_sha256": identity, "features": FEATURE_SPEC,
            "views": list(VIEWS) if split == "train" else ["original"]}
    entries = rows.loc[rows.index.repeat(len(spec["views"]))].reset_index(drop=True)
    entries["view"] = spec["views"] * len(rows)
    if meta.exists():
        previous = read(meta)
        require(previous["spec"] == spec and previous["sha256"] == sha(path), f"Invalid feature cache: {path}")
    else:
        def extract(row):
            with Image.open(image_root / row.path) as im:
                rgb = np.asarray(im)
            return np.stack([features(apply_view(rgb, view)) for view in spec["views"]])
        values = np.lib.format.open_memmap(path, mode="w+", dtype=np.float32, shape=(len(entries), 6142))
        n_views = len(spec["views"])
        with ThreadPoolExecutor(max_workers=workers) as pool:
            for i, block in enumerate(pool.map(extract, rows.itertuples(index=False))):
                values[i * n_views:(i + 1) * n_views] = block
                if (i + 1) % 250 == 0:
                    print(f"Features {split}: {i + 1}/{len(rows)} originals", flush=True)
        values.flush()
        del values
        entries.to_csv(directory / f"{split}_entries.csv", index=False)
        write(meta, {"spec": spec, "sha256": sha(path), "entries_sha256": sha(directory / f"{split}_entries.csv")})
    require(sha(directory / f"{split}_entries.csv") == read(meta)["entries_sha256"], "Feature entries changed")
    saved_entries = pd.read_csv(directory / f"{split}_entries.csv")
    require(saved_entries.equals(entries), "Feature row ordering changed")
    values = np.load(path, mmap_mode="r")
    require(values.shape == (len(entries), 6142) and values.dtype == np.float32 and np.isfinite(values).all(), "Bad cached features")
    return values, entries


def reuse_deep(run, source, rows, identity):
    """Read-only upstream audit. Copy validation artifacts before opening any test predictions."""
    require(read(source / "acceptance.json")["passed"], "Upstream not accepted")
    require(sha(source / "split_manifest.csv") == MANIFEST_HASH, "Deep-learning split differs")
    legacy_lock = read(source / "evaluation_lock.json")
    require(legacy_lock["test_evaluations_before_lock"] == 0, "Upstream test gate invalid")
    for relative, digest in legacy_lock["files"].items():
        require(sha(source / relative) == digest, f"Upstream locked artifact changed: {relative}")
    import torch
    torch.set_num_threads(4)
    records, initial, provenance = [], {}, []
    for backbone, strategy, seed in itertools.product(BACKBONES, STRATEGIES, SEEDS):
        original = source / f"cases/Bilinear/{backbone}/{strategy}/size224/seed{seed}"
        result = read(original / "result.json")
        require(result["data_identity_sha256"] == identity and not result["smoke_only"], "Wrong deep dataset")
        require((result["backbone"], result["strategy"], result["seed"]) == (backbone, strategy, seed), "Wrong recipe")
        require(result["image_size"] == 224 and result["epochs"] == 15 and result["batch_size"] == 32 and
                result["optimizer"] == "Adam" and result["evaluation_views"] == ["original"] and
                result["augmentation"] == "random horizontal/vertical flips" and not result["oversampling"], "Deep protocol differs")
        require(result["schedule"] == [[15, strategy == "Freeze", .001 if strategy == "Freeze" else .0001]], "Wrong schedule")
        require(np.allclose(result["criterion_weights"], 2654 / (4 * np.array([1746, 477, 317, 114])), rtol=1e-6), "Wrong class weights")
        require(result["classifier_updated"] and result["backbone_updated"] == (strategy == "Fine-tune") and
                result["frozen_backbone_unchanged"] == (strategy == "Freeze"), "Parameter update audit failed")
        key = (backbone, seed)
        require(initial.setdefault(key, result["initial_state_sha256"]) == result["initial_state_sha256"], "Unpaired initialization")
        checkpoint = original / "best.pt"
        require(sha(checkpoint) == result["checkpoint_sha256"], f"Checkpoint changed: {checkpoint}")
        saved = torch.load(checkpoint, map_location="cpu", weights_only=True)
        require(saved["best_epoch"] == result["best_epoch"] and np.isclose(saved["validation_macro_f1"],
                result["validation"]["macro_f1"], atol=1e-12, rtol=0), "Checkpoint selection metadata differs")
        require(all(torch.isfinite(v).all() for v in saved["state_dict"].values()), "Nonfinite checkpoint")
        del saved
        history = pd.read_csv(original / "history.csv")
        require(len(history) == 15 and history.train_reads.eq(2654).all() and result["train_updates"] == 1245,
                "Training budget differs")
        require(int(history.iloc[history.validation_macro_f1.to_numpy().argmax()].epoch) == result["best_epoch"], "Wrong best epoch")
        check_predictions(original / "validation_predictions.csv", rows["validation"], result["validation"])
        target = run / "models" / f"{backbone}_{strategy}" / f"seed{seed}"
        target.mkdir(parents=True, exist_ok=True)
        for name in ("config.json", "result.json", "history.csv", "validation_predictions.csv"):
            shutil.copy2(original / name, target / name)
        write(target / "source.json", {"directory": str(original), "checkpoint": str(checkpoint),
                                      "checkpoint_sha256": result["checkpoint_sha256"]})
        provenance.append({"model": f"{backbone}_{strategy}", "seed": seed, "source": str(original),
                           "checkpoint_sha256": result["checkpoint_sha256"], "checkpoint_loaded": True,
                           "validation_predictions_sha256": sha(original / "validation_predictions.csv")})
        records.append({"model": f"{backbone}_{strategy}", "family": "DL", "seed": seed,
                        "directory": str(target.relative_to(run)), "validation": result["validation"]})
    write(run / "reuse_audit.json", {"passed": True, "training_runs": 18, "upstream": str(source),
          "upstream_lock_sha256": sha(source / "evaluation_lock.json"), "records": provenance})
    return records


def rf_rank(item):
    p = item["params"]
    return (-item["validation_mean"], -p["min_samples_leaf"], p["max_depth"] or float("inf"),
            0 if p["max_features"] == "sqrt" else 1)


def fit_candidate(run, family, index, seed, params, x_train, y_train, x_val, val_rows, weights, jobs):
    directory = run / "candidates" / family / f"config{index:02d}" / f"seed{seed}"
    directory.mkdir(parents=True, exist_ok=True)
    if (directory / "fit.json").exists():
        receipt = read(directory / "fit.json")
        require(receipt["params"] == params and receipt["model_sha256"] == sha(directory / "model.joblib") and
                receipt["validation_sha256"] == sha(directory / "validation_predictions.csv"), "Candidate resume mismatch")
        check_predictions(directory / "validation_predictions.csv", val_rows, receipt["validation"])
        return receipt
    if family == "RF":
        model = RandomForestClassifier(n_estimators=500, bootstrap=True, class_weight=weights,
                                       random_state=seed, n_jobs=jobs, **params)
    else:
        model = make_pipeline(StandardScaler(), SVC(kernel="rbf", C=params["C"], gamma=params["gamma"],
                              class_weight=weights, cache_size=1024, tol=.001))
    start = time.perf_counter()
    model.fit(x_train, y_train)
    predicted = model.predict(x_val)
    score = metrics(labels(val_rows), predicted)
    if family == "SVM":
        require(np.allclose(model[0].mean_, np.asarray(x_train).mean(0, dtype=np.float64), atol=1e-10), "Scaler used wrong rows")
    prediction_table(val_rows, predicted).to_csv(directory / "validation_predictions.csv", index=False)
    joblib.dump(model, directory / "model.joblib", compress=0)
    reloaded = joblib.load(directory / "model.joblib")
    require(np.array_equal(reloaded.predict(x_val), predicted), "Model reload prediction differs")
    receipt = {"family": family, "index": index, "seed": seed, "params": params, "validation": score,
               "model_sha256": sha(directory / "model.joblib"), "validation_sha256": sha(directory / "validation_predictions.csv"),
               "fit_and_validation_seconds": time.perf_counter() - start, "train_entries": len(y_train),
               "directory": str(directory.relative_to(run))}
    write(directory / "fit.json", receipt)
    print(f"{family} config{index:02d} seed{seed}: val={score['macro_f1']:.6f}, {receipt['fit_and_validation_seconds']:.1f}s", flush=True)
    return receipt


def train_ml(run, x_train, y_train, x_val, val_rows, jobs):
    counts = np.array([1746, 477, 317, 114])
    weights = dict(enumerate((2654 / (4 * counts)).tolist()))
    candidates, selected = [], []
    rf_configs = [dict(zip(("max_depth", "min_samples_leaf", "max_features"), p))
                  for p in itertools.product((20, None), (1, 3), ("sqrt", .2))]
    for i, params in enumerate(rf_configs):
        fits = [fit_candidate(run, "RF", i, seed, params, x_train, y_train, x_val, val_rows, weights, jobs) for seed in SEEDS]
        candidates.append({"family": "RF", "index": i, "params": params,
                           "validation_mean": float(np.mean([f["validation"]["macro_f1"] for f in fits])), "fits": fits})
    best_rf = min(candidates, key=rf_rank)
    for fit in best_rf["fits"]:
        selected.append({"model": "RF", "family": "ML", "seed": fit["seed"],
                         "directory": fit["directory"], "validation": fit["validation"]})
    # After StandardScaler, gamma='scale' is 1 / number of nonconstant columns.
    scaler = StandardScaler().fit(x_train)
    scaled = scaler.transform(x_train)
    gamma_scale = 1.0 / (scaled.shape[1] * float(scaled.var(dtype=np.float64)))
    del scaled
    svm_configs = [{"C": c, "gamma_multiplier": m, "gamma": m * gamma_scale}
                   for c, m in itertools.product((.1, 1., 10.), (.1, 1., 10.))]
    for i, params in enumerate(svm_configs):
        fits = [fit_candidate(run, "SVM", i, 0, params, x_train, y_train, x_val, val_rows, weights, jobs)]
        candidates.append({"family": "SVM", "index": i, "params": params,
                           "validation_mean": fits[0]["validation"]["macro_f1"], "fits": fits})
    best_svm = min((c for c in candidates if c["family"] == "SVM"),
                   key=lambda c: (-c["validation_mean"], c["params"]["C"], c["params"]["gamma_multiplier"]))
    selected.append({"model": "SVM", "family": "ML", "seed": 0,
                     "directory": best_svm["fits"][0]["directory"], "validation": best_svm["fits"][0]["validation"]})
    write(run / "tuning.json", {"candidates": candidates, "selected_rf": best_rf["index"], "selected_svm": best_svm["index"],
          "gamma_scale": gamma_scale, "selection_uses_test": False, "svm_seed_0_means_deterministic": True})
    pd.DataFrame([{"family": c["family"], "index": c["index"], "validation_mean": c["validation_mean"],
                   **c["params"]} for c in candidates]).to_csv(run / "tuning.csv", index=False)
    return selected


def lock_validation(run, records):
    files = {}
    for name in ("config.json", "dataset_audit.json", "split_manifest.csv", "reuse_audit.json", "tuning.json"):
        files[name] = sha(run / name)
    for record in records:
        directory = run / record["directory"]
        for name in ("validation_predictions.csv", "fit.json", "model.joblib", "result.json", "source.json", "history.csv"):
            if (directory / name).exists():
                files[str((directory / name).relative_to(run))] = sha(directory / name)
    selection = []
    for family in ("ML", "DL"):
        means = {name: float(np.mean([r["validation"]["macro_f1"] for r in records if r["model"] == name]))
                 for name in sorted({r["model"] for r in records if r["family"] == family})}
        highest = max(means.values())
        selection.append({"family": family, "means": means, "selected": [k for k, v in means.items() if v == highest]})
    content = {"files": files, "records": records, "selection": selection, "test_used_for_selection": False,
               "new_ml_test_evaluations_before_lock": 0, "historical_dl_test_access": True}
    path = run / "evaluation_lock.json"
    if path.exists():
        require(read(path) == content, "Cannot alter validation choices after test gate")
    else:
        write(path, content)
    return content


def fast_f1(confusions):
    matrix = np.asarray(confusions)
    diagonal = np.diagonal(matrix, axis1=-2, axis2=-1)
    denominator = matrix.sum(-2) + matrix.sum(-1)
    return np.divide(2 * diagonal, denominator, out=np.zeros_like(diagonal, dtype=float), where=denominator != 0).mean(-1)


def cluster_intervals(rows, predictions, comparisons, replicates=2000, max_attempts=20000, seed=20261122):
    """Same cluster draws for every comparison; uncertainty is conditional on fitted models."""
    truth = labels(rows)
    groups, group_ids = np.unique(rows.source_group.to_numpy(), return_inverse=True)
    names = sorted(predictions)
    matrices = []
    spans = {}
    offset = 0
    for name in names:
        values = np.asarray(predictions[name])
        start = offset
        for predicted in values:
            matrices.append(np.bincount(group_ids * 16 + truth * 4 + predicted,
                                       minlength=len(groups) * 16).reshape(len(groups), 4, 4))
            offset += 1
        spans[name] = slice(start, offset)
    matrices = np.asarray(matrices)
    class_counts = np.array([np.bincount(truth[group_ids == i], minlength=4) for i in range(len(groups))])
    rng = np.random.default_rng(seed)
    values, attempts = [], 0
    while len(values) < replicates and attempts < max_attempts:
        attempts += 1
        weights = np.bincount(rng.integers(len(groups), size=len(groups)), minlength=len(groups))
        if (weights @ class_counts == 0).any():
            continue
        scores = fast_f1(np.einsum("g,mgij->mij", weights, matrices))
        values.append([float(scores[spans[left]].mean() - scores[spans[right]].mean()) for left, right in comparisons])
    estimates = {name: float(np.mean([metrics(truth, p)["macro_f1"] for p in predictions[name]])) for name in names}
    output = []
    for i, (left, right) in enumerate(comparisons):
        interval = np.quantile(np.asarray(values)[:, i], [.025, .975]).tolist() if len(values) == replicates else [None, None]
        output.append({"left": left, "right": right, "delta": estimates[left] - estimates[right],
                       "ci_low": interval[0], "ci_high": interval[1], "valid_replicates": len(values), "attempts": attempts,
                       "groups": len(groups), "seed": seed})
    return output


def evaluate_test(run, records, test_rows, x_test):
    for record in records:
        directory = run / record["directory"]
        if record["family"] == "DL":
            source = read(directory / "source.json")
            require(sha(source["checkpoint"]) == source["checkpoint_sha256"], "Upstream checkpoint changed after lock")
            original = Path(source["directory"])
            check_predictions(original / "test_predictions.csv", test_rows, read(original / "test_metrics.json"))
            shutil.copy2(original / "test_predictions.csv", directory / "test_predictions.csv")
        else:
            model = joblib.load(directory / "model.joblib")
            predicted = model.predict(x_test)
            prediction_table(test_rows, predicted).to_csv(directory / "test_predictions.csv", index=False)
        _, result = check_predictions(directory / "test_predictions.csv", test_rows)
        write(directory / "test_metrics.json", result)


def analyze(run, records, rows):
    detail, per_class, predictions = [], [], {s: {} for s in rows if s != "train"}
    for record in records:
        directory = run / record["directory"]
        for split in ("validation", "test"):
            pred, score = check_predictions(directory / f"{split}_predictions.csv", rows[split])
            predictions[split].setdefault(record["model"], []).append(pred)
            detail.append({"model": record["model"], "family": record["family"], "seed": record["seed"],
                           "split": split, **{k: score[k] for k in ("macro_f1", "accuracy", "balanced_accuracy")}})
            for c in CLASSES:
                per_class.append({"model": record["model"], "seed": record["seed"], "split": split,
                                  "class": c, **score["per_class"][c]})
    detail = pd.DataFrame(detail)
    detail.to_csv(run / "metrics_by_run.csv", index=False)
    pd.DataFrame(per_class).to_csv(run / "per_class_metrics.csv", index=False)
    summary = detail.groupby(["model", "family", "split"], sort=True).agg(
        runs=("macro_f1", "size"), macro_f1_mean=("macro_f1", "mean"), macro_f1_std=("macro_f1", "std"),
        accuracy_mean=("accuracy", "mean"), balanced_accuracy_mean=("balanced_accuracy", "mean")).reset_index()
    summary.to_csv(run / "summary.csv", index=False)
    lock = read(run / "evaluation_lock.json")
    winners = {s["family"]: s["selected"] for s in lock["selection"]}
    comparisons = list(itertools.product(winners["ML"], winners["DL"]))
    comparisons += [(f"{b}_Fine-tune", f"{b}_Freeze") for b in BACKBONES]
    intervals, paired = [], []
    for split in ("validation", "test"):
        intervals.extend([{**item, "split": split} for item in cluster_intervals(rows[split], predictions[split], comparisons)])
        for b in BACKBONES:
            subset = detail[(detail.split == split) & detail.model.str.startswith(b + "_")]
            a = subset[subset.model == f"{b}_Fine-tune"].set_index("seed")
            z = subset[subset.model == f"{b}_Freeze"].set_index("seed")
            for seed in SEEDS:
                paired.append({"backbone": b, "split": split, "seed": seed,
                               "fine_tune": float(a.loc[seed, "macro_f1"]), "freeze": float(z.loc[seed, "macro_f1"]),
                               "delta": float(a.loc[seed, "macro_f1"] - z.loc[seed, "macro_f1"])})
    pd.DataFrame(intervals).to_csv(run / "difference_intervals.csv", index=False)
    pd.DataFrame(paired).to_csv(run / "paired_strategy_differences.csv", index=False)
    group_support = rows["test"].groupby("class").agg(images=("path", "size"), source_groups=("source_group", "nunique"))
    group_support.to_csv(run / "test_group_support.csv")
    plot_confusions(run, predictions["test"], labels(rows["test"]))
    report(run, summary, paired, intervals, winners, group_support)


def plot_confusions(run, predictions, truth):
    fig, axes = plt.subplots(2, 4, figsize=(17, 8), constrained_layout=True)
    for axis, (name, values) in zip(axes.flat, sorted(predictions.items())):
        matrix = np.mean([confusion_matrix(truth, v, labels=range(4)) for v in values], axis=0)
        axis.imshow(matrix / np.maximum(matrix.sum(1, keepdims=True), 1), vmin=0, vmax=1, cmap="Blues")
        for i, j in itertools.product(range(4), repeat=2):
            axis.text(j, i, f"{matrix[i, j]:.1f}", ha="center", va="center", fontsize=8)
        axis.set(xticks=range(4), yticks=range(4), xticklabels=CLASSES, yticklabels=CLASSES,
                 title=name, xlabel="Predicted", ylabel="True")
    fig.suptitle("Test confusion matrices: mean counts across seeds (SVM: one fit)")
    fig.savefig(run / "confusion_matrices.png", dpi=150)
    plt.close(fig)


def report(run, summary, paired, intervals, winners, group_support):
    lines = ["# 微塑料分类：传统机器学习与冻结／微调比较", "",
             "本报告使用固定来源分组划分：训练2,654、验证674、测试772张去重原图。"
             "所有模型使用同一RGB、正方形填充、224×224 Bilinear输入。验证与测试每张原图仅评估一次，无TTA。", "",
             "## 八个条件的结果", "",
             "模型选择依据验证Macro-F1；下表测试均值与标准差描述三个训练种子，SVM为一次确定性拟合。", "",
             "| 模型 | 验证 Macro-F1 | 测试 Macro-F1 | 测试 Accuracy | 测试 Balanced Accuracy |", "|---|---:|---:|---:|---:|"]
    for name in sorted(summary.model.unique()):
        subset = summary[summary.model == name].set_index("split")
        def score(split):
            row = subset.loc[split]
            return f"{row.macro_f1_mean:.4f}" + (f" ± {row.macro_f1_std:.4f}" if row.runs > 1 else "（单次）")
        lines.append(f"| {name} | {score('validation')} | {score('test')} | {subset.loc['test','accuracy_mean']:.4f} | {subset.loc['test','balanced_accuracy_mean']:.4f} |")
    lines += ["", "## RQ1：传统方法与深度学习", "",
              f"按验证均值选择的传统方案：**{'、'.join(winners['ML'])}**；深度学习方案：**{'、'.join(winners['DL'])}**。", ""]
    for item in intervals:
        if item["split"] == "test" and item["left"] in winners["ML"]:
            ci = f"[{item['ci_low']:.4f}, {item['ci_high']:.4f}]" if item["ci_low"] is not None else "无法获得足够有效重采样"
            lines.append(f"- {item['left']} − {item['right']}：测试Macro-F1差值 **{item['delta']:+.4f}**，探索性95%分组bootstrap区间 {ci}。")
    lines += ["", "差值方向描述本次观察结果；本实验不实施等效检验，不将区间包含零解释为等效。"
              "RF/SVM使用固定人工特征；深度学习使用外部ImageNet预训练数据。结论限于本次候选和训练方案。", "",
              "## RQ2：完整冻结与微调方案", "",
              "Δ = Fine-tune − Freeze；同一骨干与种子配对。", "",
              "| 骨干 | 验证 Δ均值 ± SD | 测试 Δ均值 ± SD | 测试各种子 Δ（42/43/44） |", "|---|---:|---:|---|"]
    for b in BACKBONES:
        values = {s: np.array([p["delta"] for p in paired if p["backbone"] == b and p["split"] == s]) for s in ("validation", "test")}
        lines.append(f"| {b} | {values['validation'].mean():+.4f} ± {values['validation'].std(ddof=1):.4f} | {values['test'].mean():+.4f} ± {values['test'].std(ddof=1):.4f} | " + ", ".join(f"{v:+.4f}" for v in values['test']) + " |")
    lines += ["", "冻结方案学习率0.001、骨干eval；直接微调学习率0.0001、骨干train。两者均为Adam、15 epochs、batch32。"
              "因此差异属于完整训练方案，不能单独归因于解冻。各骨干单独解释，不把共享数据的条件当作独立试验。", "",
              "## 特征、调参与审计", "",
              "- RF/SVM共享6,142维人工特征：HOG 6,084维＋LBP 10维＋HSV直方图48维。没有CNN特征、PCA或特征筛选。",
              "- RF：500棵树，8组参数×3种子，共24次拟合；SVM：StandardScaler＋RBF核，9组参数，共9次拟合。StandardScaler只拟合训练条目。",
              "- RF/SVM每张训练原图使用原始、水平、垂直、双向翻转四个视图（10,616条目）；深度学习每轮随机翻转（2,654条目）。增强范围相同，呈现次数及优化预算不同。",
              "- 全部方案使用原图计数权重N/(4n_c)。既有深度学习固定学习率、传统方法有限网格搜索；不声称调参预算相同。",
              "- 复用18次深度学习训练，核对数据内容、原始锁、配对初始化、训练预算，加载权重并核对最佳epoch，重新计算逐图预测指标。",
              "- 新增ML测试特征与预测在evaluation_lock.json写入后生成。深度学习测试预测是历史结果，复制并重新计算指标，未伪称新测试。",
              "", "## 限制与不确定性", "",
              "现有测试集历史上已经使用；本轮不是未接触的独立最终评估。三个训练种子仅反映一次固定划分上的训练波动。"
              "置信区间以source_group为单位配对重采样2,000次，四类缺失则重抽，上限20,000次；"
              "区间条件于现有拟合与验证选择，不包含重新训练、模型选择或未知来源关联的不确定性，不用于正式显著性／等效声明。", "",
              "测试集中各类别的来源组支持：", "", "| 类别 | 图像数 | 来源组数 |", "|---|---:|---:|"]
    for c, row in group_support.iterrows():
        lines.append(f"| {c} | {row.images} | {row.source_groups} |")
    lines += ["", "少数类别由少量来源组支持时，区间可能不稳定。既有计时口径不同，本报告不作速度排名。", "",
              "![测试混淆矩阵](confusion_matrices.png)", "",
              "文件：[汇总](summary.csv) · [逐运行指标](metrics_by_run.csv) · [各类别指标](per_class_metrics.csv) · "
              "[配对差值](paired_strategy_differences.csv) · [差值区间](difference_intervals.csv) · "
              "[调参](tuning.json) · [复用审计](reuse_audit.json) · [测试前锁](evaluation_lock.json)"]
    (run / "REPORT_ZH.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


def verify(run, model_reload=True):
    config = read(run / "config.json")
    frame, image_root, audit = audit_dataset(Path(config["dataset_root"]))
    require(audit == read(run / "dataset_audit.json"), "Dataset audit changed")
    require(sha(run / "split_manifest.csv") == MANIFEST_HASH, "Local split changed")
    lock = read(run / "evaluation_lock.json")
    for relative, digest in lock["files"].items():
        require(sha(run / relative) == digest, f"Locked artifact changed: {relative}")
    require(len(lock["records"]) == 22 and len({r["model"] for r in lock["records"]}) == 8, "Incomplete conditions")
    rows = {s: frame[frame.split == s].reset_index(drop=True) for s in ("train", "validation", "test")}
    cache = {}
    for split in rows:
        require(all((run / "features" / f"{split}{suffix}").is_file()
                    for suffix in (".npy", ".json", "_entries.csv")), f"Missing {split} feature artifacts")
        cache[split], entries = feature_cache(run, split, rows[split], image_root, audit["data_identity_sha256"], config["jobs"])
        if split != "train":
            require(entries.view.eq("original").all(), "Augmented evaluation entries")
    require(len(cache["train"]) == 10616, "Wrong augmented count")
    loaded = 0
    for record in lock["records"]:
        directory = run / record["directory"]
        for split in ("validation", "test"):
            expected = record["validation"] if split == "validation" else read(directory / "test_metrics.json")
            predicted, _ = check_predictions(directory / f"{split}_predictions.csv", rows[split], expected)
            if record["family"] == "ML" and model_reload:
                model = joblib.load(directory / "model.joblib")
                require(np.array_equal(model.predict(cache[split]), predicted), "Reloaded ML prediction differs")
        if record["family"] == "ML":
            loaded += 1
            if record["model"] == "SVM":
                require(np.allclose(model[0].mean_, np.asarray(cache["train"]).mean(0, dtype=np.float64), atol=1e-10), "SVM scaler leakage")
        else:
            origin = read(directory / "source.json")
            require(sha(origin["checkpoint"]) == origin["checkpoint_sha256"], "Upstream weight changed")
    detail = pd.read_csv(run / "metrics_by_run.csv")
    require(len(detail) == 44, "Incomplete per-run metrics")
    for record in lock["records"]:
        for split in ("validation", "test"):
            _, score = check_predictions(run / record["directory"] / f"{split}_predictions.csv", rows[split])
            row = detail[(detail.model == record["model"]) & (detail.seed == record["seed"]) & (detail.split == split)].iloc[0]
            require(np.isclose(row.macro_f1, score["macro_f1"], atol=1e-12, rtol=0), "Summary source metric differs")
    receipt = {"passed": True, "conditions": 8, "reused_dl_runs": 18, "selected_ml_fits": 4,
               "ml_models_reloaded": loaded, "validation_rows_per_fit": 674, "test_rows_per_fit": 772,
               "independent_prediction_metric_checks": 44, "train_only_scaler_verified": True,
               "historical_test_access": True, "new_ml_test_after_lock": True}
    return receipt


def self_test():
    rng = np.random.default_rng(42)
    image = rng.integers(0, 256, (224, 224, 3), dtype=np.uint8)
    require(features(image).shape == (6142,), "Feature dimensions")
    require(np.array_equal(apply_view(apply_view(image, "horizontal"), "horizontal"), image), "Flip involution")
    require(np.array_equal(apply_view(image, "both"), apply_view(apply_view(image, "horizontal"), "vertical")), "Double flip")
    sample = pd.DataFrame({"class": CLASSES * 3, "source_group": np.repeat(["a", "b", "c"], 4)})
    truth = labels(sample)
    pred = {"perfect": [truth], "bad": [(truth + 1) % 4]}
    intervals = cluster_intervals(sample, pred, [("perfect", "bad")], replicates=50, max_attempts=100)
    require(intervals[0]["delta"] == 1 and intervals[0]["ci_low"] == 1 and intervals[0]["ci_high"] == 1, "Bootstrap delta")
    impossible = cluster_intervals(sample, pred, [("perfect", "bad")], replicates=50, max_attempts=1)
    require(impossible[0]["ci_low"] is None, "Incomplete bootstrap must withhold CI")
    missing = pd.DataFrame({"class": CLASSES, "source_group": list("abcd")})
    result = cluster_intervals(missing, {"same": [np.arange(4)]}, [("same", "same")], replicates=50)
    require(result[0]["attempts"] > 50 and result[0]["delta"] == 0, "Missing-class redraw")
    tie = [{"validation_mean": .9, "params": {"min_samples_leaf": leaf, "max_depth": depth, "max_features": feat}}
           for leaf, depth, feat in itertools.product((1, 3), (None, 20), (.2, "sqrt"))]
    require(min(tie, key=rf_rank)["params"] == {"min_samples_leaf": 3, "max_depth": 20, "max_features": "sqrt"}, "RF tiebreak")
    mixed = rng.integers(0, 4, len(truth))
    matrix = confusion_matrix(truth, mixed, labels=range(4))
    require(np.isclose(fast_f1(matrix), metrics(truth, mixed)["macro_f1"], atol=1e-12), "Fast F1")
    print("Self-check passed: features, flips, ties, clustered resampling, missing classes, F1.")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset-root", type=Path, default=Path(r"E:\Microplastics-capstone"))
    parser.add_argument("--deep-run", type=Path)
    parser.add_argument("--output-root", type=Path, default=WORKSPACE / "results/ml_dl_comparison")
    parser.add_argument("--jobs", type=int, default=min(8, os.cpu_count() or 1))
    parser.add_argument("--resume", type=Path)
    parser.add_argument("--check", type=Path)
    parser.add_argument("--self-test", action="store_true")
    args = parser.parse_args()
    if args.self_test:
        self_test()
        return
    if args.check:
        print(json.dumps(verify(args.check.resolve()), indent=2))
        return
    require(args.jobs >= 1, "jobs must be positive")
    run = args.resume.resolve() if args.resume else args.output_root.resolve() / "runs" / datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ")
    run.mkdir(parents=True, exist_ok=bool(args.resume))
    script_hash = sha(__file__)
    if args.resume:
        config = read(run / "config.json")
        require(config["runner_sha256"] == script_hash, "Resume must use recorded runner code")
        args.dataset_root = Path(config["dataset_root"])
        args.deep_run = Path(config["deep_run"])
        args.jobs = config["jobs"]
    else:
        args.dataset_root = args.dataset_root.resolve()
        args.deep_run = (args.deep_run or args.dataset_root / "2_method_exploration/runs/dedup_20261121_v1").resolve()
        config = {"dataset_root": str(args.dataset_root), "deep_run": str(args.deep_run), "jobs": args.jobs,
                  "runner_sha256": script_hash, "feature_spec": FEATURE_SPEC, "historical_test_access": True,
                  "seeds": list(SEEDS), "bootstrap_replicates": 2000, "bootstrap_max_attempts": 20000,
                  "versions": {p: version(p) for p in ("numpy", "pandas", "scikit-learn", "scikit-image", "Pillow", "joblib")}}
        write(run / "config.json", config)
        shutil.copy2(__file__, run / "runner.py")
    print(f"Run: {run}", flush=True)
    def status(phase):
        write(run / "status.json", {"phase": phase, "utc": datetime.now(timezone.utc).isoformat()})
    try:
        status("auditing_inputs_and_reusing_deep_learning")
        frame, image_root, audit = audit_dataset(args.dataset_root)
        write(run / "dataset_audit.json", audit)
        shutil.copy2(args.dataset_root / "1_image_preprocessing/1.3_image_dataset/deduplication/dataset_manifest.csv", run / "split_manifest.csv")
        rows = {s: frame[frame.split == s].reset_index(drop=True) for s in ("train", "validation", "test")}
        records = reuse_deep(run, args.deep_run, rows, audit["data_identity_sha256"])
        status("extracting_train_and_validation_features")
        x_train, train_entries = feature_cache(run, "train", rows["train"], image_root, audit["data_identity_sha256"], args.jobs)
        x_val, _ = feature_cache(run, "validation", rows["validation"], image_root, audit["data_identity_sha256"], args.jobs)
        status("tuning_ml_validation_only")
        records += train_ml(run, x_train, labels(train_entries), x_val, rows["validation"], args.jobs)
        lock_validation(run, records)
        status("locked_test_evaluation")
        x_test, _ = feature_cache(run, "test", rows["test"], image_root, audit["data_identity_sha256"], args.jobs)
        evaluate_test(run, records, rows["test"], x_test)
        status("analysis_and_bootstrap")
        analyze(run, records, rows)
        status("verifying")
        receipt = verify(run)
        write(run / "acceptance.json", receipt)
        write(run.parent.parent / "latest_run.json", {"directory": str(run), "passed": True})
        status("complete")
        print(json.dumps(receipt, ensure_ascii=False), flush=True)
    except Exception as error:
        write(run / "status.json", {"phase": "failed", "error": str(error), "utc": datetime.now(timezone.utc).isoformat()})
        raise


if __name__ == "__main__":
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
    main()
