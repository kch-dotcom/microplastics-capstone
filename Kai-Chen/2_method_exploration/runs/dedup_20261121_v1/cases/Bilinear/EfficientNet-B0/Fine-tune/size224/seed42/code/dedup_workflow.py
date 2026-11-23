"""Run and independently verify the existing phase 2-5 matrix on deduplicated inputs."""
import argparse
import ast
from datetime import datetime, timezone
import gc
import hashlib
import json
import math
import os
from pathlib import Path
import platform
import random
import shutil
import subprocess
import sys
import time

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from PIL import Image
import torch
from torch import nn
from sklearn.metrics import classification_report, confusion_matrix, f1_score

from dataset_protocol import (CLASSES, SEEDS, audit_inputs, dataset_provenance, file_hash,
                              load_dataset, preprocess, project_root, require_upstream, write_json)

ROOT = project_root()
REVISION = ROOT / "deduplication_revision"
STAGES = {"2": "2_method_exploration", "3": "3_class_imbalance_handling",
          "4": "4_input_resolution_comparison", "5.1": "5_augmentation_strategy_and_data_efficiency/5.1_augmentation_strategy_comparison",
          "5.2": "5_augmentation_strategy_and_data_efficiency/5.2_data_efficiency_experiment",
          "5.3": "5_augmentation_strategy_and_data_efficiency/5.3_fine_tuning_comparison"}
EXPECTED_RUNS = {"2": 27, "3": 108, "4": 6, "5.1": 24, "5.2": 90, "5.3": 90}
IMAGES = {}
FEATURES = {}


def read_json(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def state_hash(state):
    digest = hashlib.sha256()
    for key, value in state.items():
        a = value.detach().cpu().contiguous().numpy()
        digest.update(key.encode())
        digest.update(str((a.shape, a.dtype.str)).encode())
        digest.update(a.tobytes())
    return digest.hexdigest()


def configure():
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA required; no silent CPU fallback")
    torch.set_num_threads(2)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.set_float32_matmul_precision("highest")
    os.environ.setdefault("HF_HUB_OFFLINE", "1")


def snapshot(destination):
    folder = Path(destination) / "code"
    folder.mkdir(parents=True, exist_ok=True)
    for name in ("dataset_protocol.py", "dedup_workflow.py"):
        shutil.copy2(ROOT / name, folder / name)
    return {p.name: file_hash(p) for p in folder.iterdir() if p.is_file()}


def recipes(stage):
    mapping = read_json(REVISION / "legacy_notebooks.json")
    if stage == "4":
        control = next(k for k in mapping if k.startswith(STAGES["3"]) and
                       "/EfficientNet-B0/Freeze/1_class_weighting/No_weighting_alpha_0/" in k)
        return [(control, size) for size in (224, 320)]
    return [(key, 224) for key in sorted(mapping) if key.startswith(STAGES[stage] + "/")]


def input_directory(size):
    frame, images, originals, _, _ = load_dataset(ROOT)
    if size == 224:
        return images
    target = REVISION / "derived_inputs" / f"Bilinear_{size}"
    receipt = target / "provenance.json"
    if receipt.exists():
        info = read_json(receipt)
        assert info["data_identity_sha256"] == dataset_provenance()["data_identity_sha256"]
        for row in info["files"]:
            assert file_hash(target / row["path"]) == row["sha256"]
        return target
    files = []
    for row in frame.itertuples(index=False):
        path = target / row.path
        path.parent.mkdir(parents=True, exist_ok=True)
        with Image.open(originals / row.raw_path) as source:
            output = preprocess(source, size)
        output.save(path)
        with Image.open(path) as saved:
            assert saved.mode == "RGB" and saved.size == (size, size)
            assert np.array_equal(np.asarray(saved), np.asarray(output))
        files.append({"path": row.path, "raw_path": row.raw_path, "raw_sha256": row.file_sha256,
                      "sha256": file_hash(path)})
    write_json(receipt, {**dataset_provenance(), "size": size, "generated_from_originals": True, "files": files})
    return target


def load_recipe(relative, directory, size=224):
    """Reuse the original model, normalization, augmentation and exact-balanced sampler definitions."""
    original = ROOT / read_json(REVISION / "legacy_notebooks.json")[relative]
    book = read_json(original)
    ns = {"__name__": "experiment_recipe", "__file__": str(original)}
    setup = "".join(book["cells"][1]["source"])
    exec(compile(setup[:setup.index("def find_project_root")], str(original), "exec"), ns)
    frame, _, _, manifest, counts = load_dataset(ROOT)
    ns.update(PROJECT_ROOT=ROOT, DATA_DIR=input_directory(size), DEVICE=torch.device("cuda"),
              frame=frame, IMAGE_SIZE=size, OUTPUT_DIR=directory, OUTPUTS_DIR=directory,
              CHECKPOINT_DIR=directory, SPLIT_REFERENCE=manifest,
              MAJORITY_COUNT=max(counts), MINORITY_CLASSES=tuple(c for c, n in zip(CLASSES, counts) if n < max(counts)))
    for index in (5, 7):
        source = "".join(book["cells"][index]["source"]).replace("(224, 224)", "(IMAGE_SIZE, IMAGE_SIZE)")
        exec(compile(source, str(original), "exec"), ns)
    data = ns["DATA_DIR"]
    if str(data) not in IMAGES:
        cached = {}
        for path in frame.path:
            with Image.open(data / path) as source:
                cached[path] = source.copy()
        IMAGES[str(data)] = cached
    cached = IMAGES[str(data)]
    is_phase2 = relative.startswith(STAGES["2"])

    def getitem(dataset, index):
        row = dataset.rows.iloc[index]
        image = cached[row["path"]]
        if is_phase2:
            tensor = dataset.transform(image.copy())
        else:
            tensor = ns["BASE_TRANSFORM"](ns["apply_view"](image, row["view"]))
        return tensor, ns["CLASS_INDEX"][row["class"]]

    ns["ParticleDataset"].__getitem__ = getitem
    return ns, original


def head_for(model, backbone):
    return model.fc if backbone == "ResNet-18" else model.get_classifier() if backbone == "MobileViT-Small" else model.classifier


def frozen_loaders(ns, model, head, loaders, backbone_hash, directory):
    """Cache deterministic frozen forwards; keep the original sampler, RNG, dropout and Adam updates."""
    from torch.utils.data import DataLoader, Dataset
    from dataset_protocol import require_feature
    specification = {"data_identity_sha256":dataset_provenance()["data_identity_sha256"],
                     "backbone_sha256":backbone_hash,"backbone":ns["BACKBONE"],"size":ns["IMAGE_SIZE"],
                     "normalization":"identity [0,1]" if ns["BACKBONE"]=="MobileViT-Small" else "ImageNet", "dtype":"float32"}
    key = hashlib.sha256(json.dumps(specification,sort_keys=True).encode()).hexdigest()
    cache_dir = REVISION / "frozen_features" / key
    cache_dir.mkdir(parents=True,exist_ok=True)
    array_path, metadata_path = cache_dir/"features.npy", cache_dir/"metadata.json"
    if key not in FEATURES:
        frame = ns["frame"]
        pairs = [(r.path,"original") for r in frame.loc[frame.split.isin(["train","validation"])].itertuples()]
        for r in frame.loc[(frame.split=="train") & (frame["class"]!="hard")].itertuples():
            pairs += [(r.path,v) for v in ("Rotation_90","Rotation_180","Rotation_270","Horizontal_flip","Vertical_flip")]
        if array_path.exists() and metadata_path.exists():
            metadata = read_json(metadata_path)
            require_feature(array_path,metadata)
            assert metadata["specification"] == specification
            assert metadata["pairs"] == [list(p) for p in pairs]
            values = np.load(array_path)
        else:
            cpu_rng, cuda_rng = torch.random.get_rng_state(), torch.cuda.get_rng_state()
            model.eval()
            blocks = []
            original_images = IMAGES[str(ns["DATA_DIR"])]
            extractor = nn.Sequential(*list(model.children())[:-1]) if ns["BACKBONE"]=="ResNet-18" else None
            with torch.inference_mode():
                for offset in range(0,len(pairs),32):
                    inputs = torch.stack([ns["BASE_TRANSFORM"](ns["apply_view"](original_images[path],view))
                                          for path,view in pairs[offset:offset+32]]).cuda()
                    if extractor is not None:
                        features=extractor(inputs).flatten(1)
                    elif ns["BACKBONE"]=="MobileViT-Small":
                        features=model.forward_head(model.forward_features(inputs),pre_logits=True)
                    else:
                        features=model.avgpool(model.features(inputs)).flatten(1)
                    if offset==0:
                        assert torch.allclose(model(inputs),head(features),atol=1e-6,rtol=1e-5)
                    blocks.append(features.cpu().numpy())
            values = np.concatenate(blocks)
            np.save(array_path,values)
            metadata = {**specification,"specification":specification,"pairs":pairs,"array_sha256":file_hash(array_path),
                        "test_features_computed":False,"direct_logits_match":True}
            write_json(metadata_path,metadata)
            torch.random.set_rng_state(cpu_rng)
            torch.cuda.set_rng_state(cuda_rng)
        assert values.dtype==np.float32 and np.isfinite(values).all() and len(values)==len(pairs)
        FEATURES[key] = (torch.as_tensor(values,device="cuda"),dict(zip(pairs,range(len(pairs)))))
    cache,index = FEATURES[key]

    class FeatureRows(Dataset):
        def __init__(self,rows):
            self.rows=rows
            self.indices=[index[(r.path,getattr(r,"view","original"))] for r in rows.itertuples()]
            self.labels=rows["class"].map(dict(zip(CLASSES,range(4)))).tolist()
        def __len__(self):
            return len(self.indices)
        def __getitem__(self,i):
            return cache[self.indices[i]],self.labels[i]

    direct_validation = loaders["validation"]
    for split in ("train","validation"):
        old = loaders[split]
        loaders[split] = DataLoader(FeatureRows(old.dataset.rows),batch_size=old.batch_size,sampler=old.sampler,
                                    generator=old.generator,num_workers=0,drop_last=False)
    write_json(directory/"feature_provenance.json",{**specification,"cache":str(array_path),
              "array_sha256":file_hash(array_path),"test_features_computed":False})
    return loaders,direct_validation


def scores(truth, probabilities):
    truth = np.asarray(truth)
    probabilities = np.asarray(probabilities)
    predicted = probabilities.argmax(1)
    report = classification_report(truth, predicted, labels=range(4), target_names=CLASSES,
                                   output_dict=True, zero_division=0)
    return {"macro_f1": float(f1_score(truth, predicted, labels=range(4), average="macro", zero_division=0)),
            "accuracy": float(np.mean(truth == predicted)),
            "balanced_accuracy": float(np.mean([report[c]["recall"] for c in CLASSES])),
            "per_class": {c: report[c] for c in CLASSES},
            "confusion_matrix": confusion_matrix(truth, predicted, labels=range(4)).tolist()}


@torch.inference_mode()
def evaluate(model, loader, criterion, rows, destination=None):
    model.eval()
    probabilities, truth = [], []
    numerator = denominator = 0.
    for inputs, labels in loader:
        inputs, labels = inputs.cuda(), labels.cuda()
        logits = model(inputs)
        weight = float(criterion.weight[labels].sum()) if criterion.weight is not None else len(labels)
        numerator += float(criterion(logits, labels)) * weight
        denominator += weight
        probabilities.append(logits.softmax(1).cpu().numpy())
        truth.extend(labels.cpu().tolist())
    probabilities = np.concatenate(probabilities).astype(np.float64)
    expected = rows["class"].map(dict(zip(CLASSES, range(4)))).tolist()
    assert truth == expected and rows.path.is_unique and len(probabilities) == len(rows)
    result = scores(truth, probabilities)
    result["loss"] = numerator / denominator
    if destination:
        table = rows.copy().reset_index(drop=True)
        table["view_id"] = 0
        table[[f"p_{c}" for c in CLASSES]] = probabilities
        table["prediction"] = [CLASSES[i] for i in probabilities.argmax(1)]
        table.to_csv(destination, index=False)
    return result


def train_recipe(relative, size, directory, seed, smoke=False):
    directory.mkdir(parents=True, exist_ok=True)
    if (directory / "result.json").exists():
        saved = read_json(directory / "result.json")
        assert saved["data_identity_sha256"] == dataset_provenance()["data_identity_sha256"]
        assert saved["smoke_only"] == smoke
        assert saved["code_sha256"] == file_hash(__file__)
        assert saved["checkpoint_sha256"] == file_hash(directory / "best.pt")
        return saved
    ns, original = load_recipe(relative, directory, size)
    ns["seed_everything"](seed)
    model = ns["build_model"]()
    head = head_for(model, ns["BACKBONE"])
    head_ids = {id(p) for p in head.parameters()}
    head_keys = {k for k, p in model.named_parameters() if id(p) in head_ids}
    backbone_keys = [k for k in model.state_dict() if not any(k == h or k.startswith(h.rsplit(".", 1)[0] + ".") for h in head_keys)]
    initial = state_hash(model.state_dict())
    backbone_before = state_hash({k: model.state_dict()[k] for k in backbone_keys})
    classifier_before = state_hash(head.state_dict())
    criterion = ns["make_criterion"]()
    loaders = ns["make_loaders"](seed)
    direct_loaders = dict(loaders)
    direct_validation = None
    use_features = ns["STRATEGY"] in ("Freeze","Freeze_then_Fine-tune") and not relative.startswith(STAGES["2"])
    if use_features:
        loaders,direct_validation = frozen_loaders(ns,model,head,loaders,backbone_before,directory)
    forward = head if use_features else model
    frame = ns["frame"]
    validation_rows = frame.loc[frame.split == "validation"].reset_index(drop=True)
    train_rows = getattr(loaders["train"].dataset, "rows")
    train_rows.to_csv(directory / "training_manifest.csv", index=False)
    strategy = ns["STRATEGY"]
    schedule = [(15, strategy == "Freeze", 1e-3 if strategy == "Freeze" else 1e-4)]
    if strategy == "Freeze_then_Fine-tune":
        schedule = [(5, True, 1e-3), (10, False, 1e-4)]
    if smoke:
        schedule = [(1, frozen, rate) for _, frozen, rate in schedule]
    config = {**dataset_provenance(), "recipe": relative, "recipe_sha256": file_hash(original),
              "backbone": ns["BACKBONE"], "strategy": strategy, "seed": seed, "image_size": size,
              "epochs": sum(s[0] for s in schedule), "schedule": schedule, "batch_size": 32,
              "optimizer": "Adam", "pretrained_weights": ns.get("MODEL_NAME", "ImageNet1K_V1"),
              "criterion_weights": criterion.weight.tolist() if criterion.weight is not None else None,
              "normalization": "identity [0,1]" if ns["BACKBONE"] == "MobileViT-Small" else "ImageNet",
              "smoke_only": smoke, "evaluation_views": ["original"], "augment_train_only": True,
              "train_entries": len(loaders["train"].sampler), "initial_state_sha256": initial,
              "code_sha256": file_hash(__file__), "source_hashes": snapshot(directory),
              "python": platform.python_version(), "torch": str(torch.__version__), "gpu": torch.cuda.get_device_name(),
              "tf32": False, "amp": False}
    config["execution"] = "float32 feature cache during frozen epochs; full image forward during fine-tuning" if use_features else "full image forward"
    config["weight_alpha"] = ns.get("WEIGHT_ALPHA",1.)
    config["augmentation"] = ns.get("AUGMENTATION","random horizontal/vertical flips")
    config["oversampling"] = ns.get("OVERSAMPLING",False)
    write_json(directory / "config.json", config)
    shutil.copy2(original, directory / "recipe.ipynb")
    history, epoch, updates = [], 0, 0
    best_score, best_epoch, best_state = -1., 0, None
    started = time.perf_counter()
    for epochs, frozen, rate in schedule:
        if not frozen and use_features:
            loaders, forward = direct_loaders, model
        model.requires_grad_(not frozen)
        head.requires_grad_(True)
        optimizer = torch.optim.Adam((p for p in model.parameters() if p.requires_grad), lr=rate)
        for _ in range(epochs):
            epoch += 1
            if frozen:
                model.eval()
                head.train()
            else:
                model.train()
            train_seen, train_batches, train_loss, weight_sum = 0, 0, 0., 0.
            tick = time.perf_counter()
            for inputs, labels in loaders["train"]:
                inputs, labels = inputs.cuda(), labels.cuda()
                optimizer.zero_grad(set_to_none=True)
                loss = criterion(forward(inputs), labels)
                if not torch.isfinite(loss):
                    raise RuntimeError(f"Nonfinite loss: {relative} seed{seed}")
                loss.backward()
                optimizer.step()
                weight = float(criterion.weight[labels].sum()) if criterion.weight is not None else len(labels)
                train_loss += float(loss.detach()) * weight
                weight_sum += weight
                updates += 1
                train_batches += 1
                train_seen += len(labels)
                if smoke and train_batches == 2:
                    break
            torch.cuda.synchronize()
            train_seconds = time.perf_counter() - tick
            validation = evaluate(forward, loaders["validation"], criterion, validation_rows)
            if frozen:
                assert state_hash({k: model.state_dict()[k] for k in backbone_keys}) == backbone_before
            if validation["macro_f1"] > best_score:
                best_score, best_epoch = validation["macro_f1"], epoch
                best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
            history.append({"epoch": epoch, "frozen": frozen, "learning_rate": rate, "train_reads": train_seen,
                            "train_batches": train_batches, "updates": updates, "train_loss": train_loss / weight_sum,
                            "validation_macro_f1": validation["macro_f1"], "train_seconds": train_seconds,
                            "elapsed_seconds": time.perf_counter() - started})
            pd.DataFrame(history).to_csv(directory / "history.csv", index=False)
            write_json(directory / "status.json", {"phase": "training", "epoch": epoch, "seed": seed,
                                                   "validation_macro_f1": validation["macro_f1"]})
            print(f"{ns['BACKBONE']} {strategy} {ns.get('METHOD_VARIANT', '')} size{size} seed{seed} epoch{epoch:02d} val={validation['macro_f1']:.6f} train={train_seconds:.1f}s", flush=True)
    assert state_hash(head.state_dict()) != classifier_before
    if strategy == "Fine-tune" or strategy == "Freeze_then_Fine-tune":
        assert state_hash({k: model.state_dict()[k] for k in backbone_keys}) != backbone_before
    model.load_state_dict(best_state)
    torch.save({"state_dict": best_state, "config": config, "best_epoch": best_epoch,
                "validation_macro_f1": best_score}, directory / "best.pt")
    del best_state
    # Reload the artifact, then reproduce every validation prediction before declaring training complete.
    artifact = torch.load(directory / "best.pt", map_location="cuda", weights_only=True)
    model.load_state_dict(artifact["state_dict"])
    validation = evaluate(model, direct_validation or loaders["validation"], criterion, validation_rows, directory / "validation_predictions.csv")
    assert validation["macro_f1"] == best_score
    result = {**config, "best_epoch": best_epoch, "validation": validation, "train_updates": updates,
              "total_train_reads": sum(h["train_reads"] for h in history), "training_seconds": time.perf_counter() - started,
              "checkpoint_sha256": file_hash(directory / "best.pt"), "frozen_backbone_unchanged": strategy == "Freeze",
              "classifier_updated": True, "backbone_updated": strategy != "Freeze"}
    write_json(directory / "result.json", result)
    del artifact, model, optimizer, loaders
    gc.collect()
    torch.cuda.empty_cache()
    return result


def case_path(run, relative, size, seed):
    parts = Path(relative).parts[1:-1]
    return run / "cases" / Path(*parts) / f"size{size}" / f"seed{seed}"


def test_recipe(relative, size, directory):
    result = read_json(directory / "result.json")
    assert file_hash(directory / "best.pt") == result["checkpoint_sha256"]
    ns, _ = load_recipe(relative, directory, size)
    ns["seed_everything"](result["seed"])
    model = ns["build_model"]()
    saved = torch.load(directory / "best.pt", map_location="cuda", weights_only=True)
    model.load_state_dict(saved["state_dict"])
    loaders = ns["make_loaders"](result["seed"])
    rows = ns["frame"].loc[ns["frame"].split == "test"].reset_index(drop=True)
    metric = evaluate(model, loaders["test"], ns["make_criterion"](), rows, directory / "test_predictions.csv")
    write_json(directory / "test_metrics.json", metric)
    del model, loaders, saved
    return metric


def check_prediction(path, expected_rows, metric):
    table = pd.read_csv(path, float_precision="round_trip")
    assert len(table) == len(expected_rows) and table.path.is_unique and table.view_id.eq(0).all()
    assert table.path.tolist() == expected_rows.path.tolist()
    assert table["class"].tolist() == expected_rows["class"].tolist()
    assert table.source_group.tolist() == expected_rows.source_group.tolist()
    probs = table[[f"p_{c}" for c in CLASSES]].to_numpy()
    assert np.isfinite(probs).all() and (probs >= 0).all() and np.allclose(probs.sum(1), 1., atol=1e-6)
    truth = expected_rows["class"].map(dict(zip(CLASSES, range(4)))).to_numpy()
    recomputed = scores(truth, probs)
    for key, value in recomputed.items():
        assert metric[key] == value, (path, key)
    assert table.prediction.tolist() == [CLASSES[i] for i in probs.argmax(1)]


def check_stage(run):
    run = Path(run)
    config = read_json(run / "config.json")
    assert not config["smoke_only"] and config["data_identity_sha256"] == dataset_provenance()["data_identity_sha256"]
    frame, _, _, manifest, _ = load_dataset(ROOT)
    assert file_hash(run / "split_manifest.csv") == file_hash(manifest)
    lock = read_json(run / "evaluation_lock.json")
    assert lock["test_evaluations_before_lock"] == 0
    for relative, digest in lock["files"].items():
        assert file_hash(run / relative) == digest, relative
    records = list(run.glob("cases/**/result.json"))
    assert len(records) == EXPECTED_RUNS[config["stage"]]
    identities = set()
    initial_hashes={}
    for path in records:
        result = read_json(path)
        directory = path.parent
        assert result["data_identity_sha256"] == config["data_identity_sha256"] and not result["smoke_only"]
        assert file_hash(directory / "best.pt") == result["checkpoint_sha256"]
        key=(result["backbone"],result["seed"])
        assert initial_hashes.setdefault(key,result["initial_state_sha256"])==result["initial_state_sha256"]
        counts=np.asarray([1746,477,317,114])
        if result["weight_alpha"]==0:
            assert result["criterion_weights"] is None
        else:
            assert np.allclose(result["criterion_weights"],(2654/(4*counts))**result["weight_alpha"],rtol=1e-6)
        saved = torch.load(directory / "best.pt", map_location="cpu", weights_only=True)
        assert saved["best_epoch"] == result["best_epoch"]
        history = pd.read_csv(directory / "history.csv")
        assert len(history) == 15 and int(history.epoch.iloc[history.validation_macro_f1.to_numpy().argmax()]) == result["best_epoch"]
        assert history.train_reads.eq(result["train_entries"]).all()
        assert history.train_batches.eq(math.ceil(result["train_entries"] / 32)).all()
        assert int(history.updates.iloc[-1]) == result["train_updates"] == 15 * math.ceil(result["train_entries"] / 32)
        identities.add((result["recipe"], result["image_size"], result["seed"]))
        for split in ("validation", "test"):
            metric = result["validation"] if split == "validation" else read_json(directory / "test_metrics.json")
            check_prediction(directory / f"{split}_predictions.csv", frame.loc[frame.split == split].reset_index(drop=True), metric)
        del saved
    expected = {(relative, size, seed) for relative, size in recipes(config["stage"]) for seed in SEEDS}
    assert identities == expected
    receipt = {"passed": True, "training_runs": len(records), "checkpoints_loaded": len(records),
               "data_identity_sha256": config["data_identity_sha256"], "validation_rows": 674, "test_rows": 772,
               "metrics_independently_recomputed": True, "test_after_lock": True}
    write_json(run / "acceptance.json", receipt)
    return receipt


def report_stage(run):
    config = read_json(run / "config.json")
    table = []
    for path in run.glob("cases/**/result.json"):
        result = read_json(path)
        test = read_json(path.parent / "test_metrics.json")
        table.append({"recipe": result["recipe"], "backbone": result["backbone"], "strategy": result["strategy"],
                      "size": result["image_size"], "seed": result["seed"], "train_originals": 2654,
                      "train_entries": result["train_entries"], "updates": result["train_updates"],
                      "validation_macro_f1": result["validation"]["macro_f1"], "test_macro_f1": test["macro_f1"],
                      "seconds": result["training_seconds"], "best_epoch": result["best_epoch"],
                      "result": str(path.relative_to(run))})
    table = pd.DataFrame(table)
    table.to_csv(run / "results.csv", index=False)
    previous, per_class = [], []
    for row in table.itertuples():
        if config["stage"] == "4":
            candidates = [p for p in (ROOT / STAGES["4"] / "runs").glob("*/results.csv") if not p.parent.name.startswith("dedup_")]
            old = pd.read_csv(sorted(candidates)[-1])
            old = old[(old.image_size == row.size) & (old.seed == row.seed)].iloc[0]
            old_entries = 3349
        else:
            old = pd.read_csv(ROOT / Path(row.recipe).parent / "outputs/results.csv")
            old = old[old.seed == row.seed].iloc[0]
            old_entries = int(old.get("train_reads_per_epoch",3349))
        previous.append({"recipe":row.recipe,"size":row.size,"seed":row.seed,
                         "old_train_originals":3349,"new_train_originals":2654,
                         "old_hard":2441,"new_hard":1746,"line":477,"pellet":317,"foam":114,
                         "old_entries_per_epoch":old_entries,"new_entries_per_epoch":row.train_entries,
                         "old_updates":15*math.ceil(old_entries/32),"new_updates":row.updates,
                         "old_validation_macro_f1":old.validation_macro_f1,"new_validation_macro_f1":row.validation_macro_f1,
                         "validation_delta":row.validation_macro_f1-old.validation_macro_f1,
                         "old_test_macro_f1":old.test_macro_f1,"new_test_macro_f1":row.test_macro_f1,
                         "test_delta":row.test_macro_f1-old.test_macro_f1})
        result_file = run / row.result
        for split in ("validation","test"):
            metric = read_json(result_file)["validation"] if split=="validation" else read_json(result_file.parent/"test_metrics.json")
            pd.DataFrame(metric["confusion_matrix"],index=CLASSES,columns=CLASSES).to_csv(result_file.parent/f"{split}_confusion_matrix.csv")
            for label in CLASSES:
                per_class.append({"recipe":row.recipe,"size":row.size,"seed":row.seed,"split":split,"class":label,
                                  **metric["per_class"][label]})
    pd.DataFrame(previous).to_csv(run/"old_vs_new.csv",index=False)
    pd.DataFrame(per_class).to_csv(run/"per_class_metrics.csv",index=False)
    summary = table.groupby(["recipe", "backbone", "strategy", "size"], as_index=False).agg(
        validation_mean=("validation_macro_f1", "mean"), validation_std=("validation_macro_f1", "std"),
        test_mean=("test_macro_f1", "mean"), test_std=("test_macro_f1", "std"),
        train_entries=("train_entries", "first"), updates=("updates", "first"), seconds=("seconds", "sum"))
    summary = summary.sort_values(["validation_mean", "recipe"], ascending=[False, True])
    summary.to_csv(run / "summary.csv", index=False)
    labels = [f"{x.backbone}/{x.strategy}/{Path(x.recipe).parent.name}/{x.size}" for x in summary.itertuples()]
    fig, ax = plt.subplots(figsize=(12, max(4, .32 * len(summary))))
    ax.barh(labels, summary.validation_mean, xerr=summary.validation_std, capsize=2)
    ax.invert_yaxis()
    ax.set_xlim(0, 1)
    ax.set_xlabel("Validation macro-F1 (mean +/- sample SD; 3 seeds)")
    fig.tight_layout()
    fig.savefig(run / "comparison.png", dpi=150)
    plt.close(fig)
    lines = [f"# Phase {config['stage']}: deduplicated experiment results", "",
             "Training: 2,654 unique originals (Hard 1,746; Line 477; Pellet 317; Foam 114). Validation: 674. Test: 772.",
             "The original source-group split is retained. All checkpoints and validation ranking were locked before test evaluation.",
             "Seeds 42/43/44; Adam; batch 32; 15 epochs. Only training images are augmented. No evaluation TTA.",
             "", "| Configuration | Validation macro-F1 | Test macro-F1 | Entries/epoch | Updates |", "|---|---:|---:|---:|---:|"]
    for row, label in zip(summary.itertuples(), labels):
        lines.append(f"| {label} | {row.validation_mean:.4f} ± {row.validation_std:.4f} | {row.test_mean:.4f} ± {row.test_std:.4f} | {row.train_entries} | {row.updates} |")
    lines += ["", "![Validation comparison](comparison.png)", "",
              "The highest validation mean is a ranking within this retained matrix. Phases 3-5 preserve the original selected configurations; they do not establish a newly selected global optimum.",
              "Removing duplicate Hard images changes both the class distribution and updates per epoch. Historical test scores are descriptive; this is an existing test set, not a new untouched holdout.",
              "Frozen phase-3/4 runs use verified float32 feature caching, with the original sampler, classifier dropout and Adam updates retained. Cache construction is shared; cached-head timings cannot be interpreted as end-to-end speedups against the historical image-forward runs.",
              "Three seeds quantify training variability on one split. Augmented views are not independent originals.",
              "", "[Per-seed results](results.csv) · [Summary](summary.csv) · [Old versus new](old_vs_new.csv) · [Per-class metrics](per_class_metrics.csv) · [Acceptance](acceptance.json) · [Validation selection lock](evaluation_lock.json)"]
    (run / "REPORT.md").write_text("\n\n".join(lines) + "\n", encoding="utf-8")
    if config["stage"] in ("2","3"):
        for relative, group in table.groupby("recipe"):
            entry=ROOT/Path(relative).parent
            title=f"{group.iloc[0].backbone} / {group.iloc[0].strategy} / {entry.name}"
            content=[f"# {title}: deduplicated results", "Training 2,654; validation 674; test 772. Seeds 42/43/44; original-only evaluation.",
                     f"Validation macro-F1: {group.validation_macro_f1.mean():.4f} ± {group.validation_macro_f1.std():.4f}. Test macro-F1: {group.test_macro_f1.mean():.4f} ± {group.test_macro_f1.std():.4f}.",
                     "| Seed | Best epoch | Validation macro-F1 | Test macro-F1 | Updates | Evidence |", "|---|---:|---:|---:|---:|---|"]
            for item in group.sort_values("seed").itertuples():
                link=Path(os.path.relpath(run/item.result,entry)).as_posix()
                content.append(f"| {item.seed} | {item.best_epoch} | {item.validation_macro_f1:.6f} | {item.test_macro_f1:.6f} | {item.updates} | [Result]({link}) |")
            whole=Path(os.path.relpath(run/"REPORT.md",entry)).as_posix()
            content += [f"[Complete phase report, figures, class metrics and acceptance]({whole}).",
                        "Historical pre-deduplication reports are preserved in the migration archive. This is an existing test split, not a new untouched holdout."]
            (entry/"REPORT.md").write_text("\n\n".join(content)+"\n",encoding="utf-8")
            write_json(entry/"latest_run.json",{"directory":str(run),"configuration":relative,
                       "dataset_version":"deduplicated_v1","data_identity_sha256":config["data_identity_sha256"]})


def run_stage(stage, run_id, smoke=False, only_recipe=None):
    configure()
    run = ROOT / STAGES[stage] / ("smoke_runs" if smoke else "runs") / run_id
    run.mkdir(parents=True, exist_ok=True)
    matrix = recipes(stage)
    if only_recipe:
        matrix = [(r, s) for r, s in matrix if r == only_recipe]
        assert matrix
    config = {**dataset_provenance(), "stage": stage, "smoke_only": smoke,
              "seeds": [42] if smoke else list(SEEDS), "matrix": matrix,
              "expected_training_runs": len(matrix) * (1 if smoke else 3), "code_hashes": snapshot(run)}
    if (run / "config.json").exists():
        assert read_json(run / "config.json") == config, "Cannot resume a run with changed configuration/code"
    write_json(run / "config.json", config)
    shutil.copy2(load_dataset(ROOT)[3], run / "split_manifest.csv")
    matrix = sorted(matrix, key=lambda rs: (rs[0], rs[1]))
    for relative, size in matrix:
        for seed in ([42] if smoke else SEEDS):
            directory = case_path(run, relative, size, seed)
            train_recipe(relative, size, directory, seed, smoke)
            update_progress()
    if smoke:
        write_json(run / "smoke_acceptance.json", {"passed": True, "smoke_only": True, "test_evaluations": 0})
        return run
    # Lock the complete validation ranking and every checkpoint before any test prediction.
    validation = []
    locked = []
    for relative, size in matrix:
        values = []
        for seed in SEEDS:
            directory = case_path(run, relative, size, seed)
            result = read_json(directory / "result.json")
            values.append(result["validation"]["macro_f1"])
            locked += [directory / name for name in ("best.pt", "result.json", "validation_predictions.csv")]
        validation.append({"recipe": relative, "size": size, "validation_mean": float(np.mean(values)),
                           "validation_std": float(np.std(values, ddof=1))})
    ranking = sorted(validation, key=lambda x: (-x["validation_mean"], x["recipe"], x["size"]))
    write_json(run / "selection.json", {"validation_ranking": ranking, "uses_test": False,
                                        "retained_matrix": True})
    locked += [run / "selection.json", run / "config.json"]
    if not (run / "evaluation_lock.json").exists():
        write_json(run / "evaluation_lock.json", {"test_evaluations_before_lock": 0,
                   "utc": datetime.now(timezone.utc).isoformat(),
                   "files": {str(p.relative_to(run)): file_hash(p) for p in locked}})
    for relative, size in matrix:
        for seed in SEEDS:
            directory = case_path(run, relative, size, seed)
            if not (directory / "test_metrics.json").exists():
                test_recipe(relative, size, directory)
    check_stage(run)
    report_stage(run)
    write_json(run / "status.json", {"phase": "complete", "training_runs": len(matrix) * 3})
    if not only_recipe:
        publish_current(stage, run)
    return run


def publish_current(stage, run):
    receipt = read_json(run / "acceptance.json")
    assert receipt["passed"] and not read_json(run / "config.json").get("smoke_only", False)
    root = ROOT / STAGES[stage]
    write_json(root / "latest_run.json", {"directory": str(run), "dataset_version": "deduplicated_v1",
                                          "data_identity_sha256": dataset_provenance()["data_identity_sha256"]})
    relative = run.relative_to(root).as_posix()
    (root / "README.md").write_text(f"# Phase {stage}: deduplicated data\n\nCurrent accepted run: `{relative}`.\n\n[Report]({relative}/REPORT.md) · [Acceptance]({relative}/acceptance.json)\n\nTraining 2,654; validation 674; test 772. Historical outputs remain available as pre-deduplication records.\n", encoding="utf-8")
    report_name = {"2": "COMPARATIVE_EXPERIMENTAL_REPORT_EN.md", "3": "FINAL_REPORT_EN.md"}.get(stage, "REPORT.md")
    # Keep all report links valid when publishing a root-level entry point.
    (root / report_name).write_text(f"# Phase {stage}: current deduplicated results\n\n[Open the complete report, figures, data tables and acceptance receipt]({relative}/REPORT.md).\n\nHistorical reports are retained in the migration archive.\n", encoding="utf-8")


def update_progress():
    rows = []
    for stage, name in STAGES.items():
        root = ROOT / name
        for p in root.glob("runs/dedup_*/**/result.json"):
            if "freeze_reference" in p.parts:
                continue
            result = read_json(p)
            if result.get("smoke_only"):
                continue
            rows.append({"stage": stage, "result": str(p.relative_to(ROOT)), "status": "trained",
                         "accepted": (next((q for q in p.parents if (q / "acceptance.json").exists()), root) / "acceptance.json").exists()})
    pd.DataFrame(rows, columns=["stage", "result", "status", "accepted"]).to_csv(REVISION / "completion.csv", index=False)
    write_json(REVISION / "progress.json", {"planned_training_runs": 345, "trained": len(rows),
               "per_stage": {stage: sum(r["stage"] == stage for r in rows) for stage in STAGES},
               "updated_utc": datetime.now(timezone.utc).isoformat()})


def run_notebook(relative):
    stage = "2" if relative.startswith(STAGES["2"]) else "3" if relative.startswith(STAGES["3"]) else "4"
    stamp = datetime.now(timezone.utc).strftime("dedup_%Y%m%dT%H%M%SZ")
    if stage == "4":
        return run_stage(stage, stamp)
    # Run the complete stage so model/policy selection is locked before test evaluation.
    return run_stage(stage, stamp)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--stage", choices=[*STAGES, "all"], default="all")
    parser.add_argument("--smoke", action="store_true")
    parser.add_argument("--run-id", default=None)
    parser.add_argument("--check", type=Path)
    args = parser.parse_args()
    if args.check:
        print(json.dumps(check_stage(args.check)), flush=True)
        return
    configure()
    if not args.smoke:
        assert read_json(REVISION/"stage1_full_check.json")["passed"]
        assert read_json(REVISION/"protocol_test_acceptance.json")["passed"]
        smoke_receipt=read_json(REVISION/"smoke_acceptance.json")
        assert smoke_receipt["passed"] and smoke_receipt["code_sha256"]==file_hash(__file__), "Run the smoke matrix for this code version first"
    run_id = args.run_id or datetime.now(timezone.utc).strftime("dedup_%Y%m%dT%H%M%SZ")
    stages = list(STAGES) if args.stage == "all" else [args.stage]
    state_path = REVISION / f"{run_id}.json"
    state = read_json(state_path) if state_path.exists() else {"run_id": run_id, "smoke_only": args.smoke, "stages": {}}
    for stage in stages:
        write_json(REVISION / "status.json", {"phase": "running", "stage": stage, "run_id": run_id, "pid": os.getpid()})
        if stage in state["stages"]:
            if not args.smoke:
                assert read_json(Path(state["stages"][stage])/"acceptance.json")["passed"]
            continue
        if stage in ("2", "3", "4"):
            run = run_stage(stage, run_id, args.smoke)
        else:
            run = run_phase5(stage, run_id, args.smoke)
        state["stages"][stage] = str(run)
        write_json(state_path, state)
        update_progress()
    if args.stage == "all":
        if args.smoke:
            write_json(REVISION/"smoke_acceptance.json",{"passed":True,"smoke_only":True,
                       "code_sha256":file_hash(__file__),"stages":state["stages"],"test_evaluations":0})
        else:
            finalize_revision(state)
    write_json(REVISION / "status.json", {"phase": "complete", "stages": state["stages"], "smoke_only": args.smoke})


def run_phase5(stage, run_id, smoke=False):
    # Existing phase-5 runners keep their original feature, training, pairing and acceptance logic.
    folder = {"5.1": "dataset_handling", "5.2": "all_schemes", "5.3": "runner"}[stage]
    code = ROOT / STAGES[stage] / folder
    sys.path.insert(0, str(code))
    for name in ("augmentation_comparison", "dataset_handling_comparison", "data_efficiency_experiment",
                 "data_efficiency_all_schemes", "fine_tune_comparison", "original_only_reports"):
        sys.modules.pop(name, None)
    if smoke:
        return smoke_phase5(stage, code, run_id)
    elif stage == "5.1":
        from dataset_handling_comparison import Comparison
        experiment = Comparison(output_root=ROOT / STAGES[stage])
    elif stage == "5.2":
        from data_efficiency_all_schemes import AllSchemes
        baseline = Path(read_json(ROOT / STAGES["5.1"] / "latest_run.json")["directory"])
        require_upstream(baseline)
        experiment = AllSchemes(output_root=ROOT / STAGES[stage], feature_source=baseline)
    else:
        from fine_tune_comparison import FineTune
        baseline = Path(read_json(ROOT / STAGES["5.2"] / "latest_run.json")["directory"])
        require_upstream(baseline)
        experiment = FineTune(output_root=ROOT / STAGES[stage], baseline=baseline)
    run = experiment.run_dir if hasattr(experiment, "run_dir") else experiment.directory
    # Prefix the fresh run before any preparation/training so completion inventory never includes legacy runs.
    renamed = run.with_name(f"{run_id}_{run.name}")
    run.rename(renamed)
    experiment.directory = renamed
    if hasattr(experiment, "run_dir"):
        experiment.run_dir = renamed
    try:
        experiment.run()
    except BaseException as error:
        experiment.status("failed", error=repr(error))
        raise
    if not smoke:
        publish_current(stage, renamed)
    del experiment
    gc.collect()
    torch.cuda.empty_cache()
    sys.path.remove(str(code))
    return renamed


def smoke_phase5(stage, code, run_id):
    helpers = str(ROOT / STAGES["5.3"] / "runner")
    sys.path.append(helpers)
    from dataset_handling_comparison import training_entries, TOTALS, MATCHED_UPDATES, INTERVAL
    from data_efficiency_experiment import nested_subsets, FRACTIONS
    frame, _, _, _, counts = load_dataset(ROOT)
    labels = frame.loc[frame.split == "train", "class"].map(dict(zip(CLASSES, range(4)))).to_numpy()
    assert list(TOTALS.values()) == [2654, 3562, 4470, 5378, 6286, 6984]
    assert (MATCHED_UPDATES, INTERVAL) == (3285, 219)
    for seed in SEEDS:
        ladder = nested_subsets(labels, seed)
        previous = set()
        for percent in FRACTIONS:
            subset = ladder[percent]
            assert previous <= set(subset)
            previous = set(subset)
            assert np.bincount(labels[subset], minlength=4).tolist() == [(percent * n + 50) // 100 for n in counts]
        for scheme, total in TOTALS.items():
            indices, views = training_entries(labels, seed, scheme)
            assert len(indices) == total and len(set(indices)) == 2654 and not views[labels[indices] == 0].any()
    if stage == "5.3":
        from augmentation_comparison import build_model
        model = build_model(42, torch.device("cuda"))
        model.requires_grad_(True)
        model.train()
        before = state_hash(model.features.state_dict())
        optimizer = torch.optim.Adam(model.parameters(), lr=.0001)
        _, images, _, _, _ = load_dataset(ROOT)
        from torchvision.transforms.functional import pil_to_tensor
        pictures = []
        for path in frame.loc[frame.split == "train", "path"].head(4):
            with Image.open(images / path) as image:
                pictures.append(pil_to_tensor(image))
        x = torch.stack(pictures).cuda().float().div_(255)
        x = (x - torch.tensor([.485,.456,.406],device="cuda").view(1,3,1,1)) / torch.tensor([.229,.224,.225],device="cuda").view(1,3,1,1)
        loss = nn.functional.cross_entropy(model(x), torch.tensor([3]*4,device="cuda"))
        loss.backward()
        optimizer.step()
        assert state_hash(model.features.state_dict()) != before
        del model, optimizer, x
    target = ROOT / STAGES[stage] / "smoke_runs" / run_id
    write_json(target / "smoke_acceptance.json", {"passed": True, "smoke_only": True, "nested_subsets": True,
                                                 "entry_totals": TOTALS, "matched_updates": MATCHED_UPDATES})
    sys.path.remove(str(code))
    sys.path.remove(helpers)
    return target


def finalize_revision(state):
    rows, comparisons = [], []
    archive = Path(read_json(REVISION/"migration_plan.json")["archive"])
    for stage, expected in EXPECTED_RUNS.items():
        run = Path(state["stages"][stage])
        receipt = read_json(run/"acceptance.json")
        assert receipt["passed"]
        actual = len([p for p in run.glob("**/result.json") if "freeze_reference" not in p.relative_to(run).parts])
        assert actual == expected
        rows.append({"stage":stage,"training_runs":actual,"accepted_run":str(run),"passed":True})
        if stage.startswith("5"):
            old = Path(read_json(archive / STAGES[stage] / "latest_run.json")["directory"])
            if stage=="5.1":
                before,after=[pd.read_csv(r/"primary_runs.csv") for r in (old,run)]
                keys=["scheme","seed"]
            else:
                before,after=[pd.read_csv(r/"all_runs.csv") for r in (old,run)]
                keys=["split","fraction_percent","scheme","seed"]
            paired=before.merge(after,on=keys,suffixes=("_old","_new"),validate="one_to_one")
            paired["full_training_originals_old"],paired["full_training_originals_new"]=3349,2654
            paired["full_hard_old"],paired["full_hard_new"],paired["full_line"],paired["full_pellet"],paired["full_foam"]=2441,1746,477,317,114
            metric="validation_macro_f1" if stage=="5.1" else "macro_f1"
            paired["macro_f1_delta"]=paired[f"{metric}_new"]-paired[f"{metric}_old"]
            paired.to_csv(run/"old_vs_new.csv",index=False)
        comparisons.append(f"- 第 {stage} 阶段：[新报告]({Path(os.path.relpath(run/'REPORT.md',REVISION)).as_posix()})；[新旧对照]({Path(os.path.relpath(run/'old_vs_new.csv',REVISION)).as_posix()})。")
    pd.DataFrame(rows).to_csv(REVISION/"accepted_stages.csv",index=False)
    assert sum(r["training_runs"] for r in rows)==345
    write_json(REVISION/"acceptance.json",{"passed":True,"accepted_training_runs":345,"stage1_reused_runs":21,
               "data_identity_sha256":dataset_provenance()["data_identity_sha256"],"stages":rows})
    text='''# 去重实验迁移完成说明

第一阶段完整核验通过，复用了 21 次已去重的插值实验；第二至第五阶段的 345 次正式训练全部完成并通过验收。历史数据、模型和运行目录保留在原位置；被替换的入口代码、notebook 和报告在迁移归档中保存了逐字节备份。

原始 4,795 个文件去除 695 份完全重复的 Hard 训练图片，得到 4,100 张不同内容图像。训练 2,654 张（Hard 1,746、Line 477、Pellet 317、Foam 114），验证 674 张，测试 772 张。沿用原来源分组划分。本次没有发现这些完全重复图片跨集合泄漏，也未据此证明所有颗粒或采集来源相互独立。

所有阶段读取同一去重清单和内容指纹；224 输入使用 Bilinear_deduplicated，320 输入从同一去重原图直接生成。类别权重、采样目标、增强数量和更新预算均已重算。5.1 的等步数对照为 3,285 次更新、每 219 次更新验证。5.2/5.3 的六个比例为 266、530、796、1,328、1,992、2,654 张训练原图；先取嵌套子集，再应用训练增强。

验证集选择模型和方案，锁定权重哈希及验证选择后才生成测试预测。每次完整验证为 674 条、测试为 772 条，每图一次，不使用 TTA。逐图概率、类别指标、混淆矩阵、训练历史、输入清单和代码快照均保存在各运行目录。冒烟、失败及未完成任务不计入正式验收。

第三阶段仍使用原四种模型/训练组合，第四和第五阶段保留 EfficientNet-B0 专项设计；这些专项结果不能直接声称是重选后的全局最优。去重同时改变类别比例、每轮条目和更新次数，新旧分数变化不能仅解释为消除了信息泄漏。冻结特征缓存的分类层计时不能直接与历史完整前向计时求速度比。

三个种子反映一次固定划分上的训练波动。现有测试集此前已被使用，仍为既有测试集，不是新的未接触独立测试集。

'''+"\n".join(comparisons)+'''

逐实验状态见 [completion.csv](completion.csv)，逐阶段验收见 [accepted_stages.csv](accepted_stages.csv)，总体验收见 [acceptance.json](acceptance.json)。

复核命令：`python test_dedup_protocol.py`；第二至第四阶段可用 `python dedup_workflow.py --check FULL_RUN_DIRECTORY`；第五阶段保留各 runner 的 `--check` 接口。原 notebook 入口改为调用完整阶段矩阵，以保证锁定阶段选择后再测试；原始 notebook 及输出见迁移归档。
'''
    (REVISION/"MIGRATION_ZH.md").write_text(text,encoding="utf-8")
    selection_path=ROOT/"1_image_preprocessing/selection.json"
    for filename in ("selection.json","README.md","REPORT_ZH.md"):
        original=selection_path.parent/filename
        backup=REVISION/"stage1_entry_backup"/filename
        if not backup.exists():
            backup.parent.mkdir(parents=True,exist_ok=True)
            shutil.copy2(original,backup)
    selection=read_json(selection_path)
    selection["later_stages_migrated"]=True
    write_json(selection_path,selection)
    for filename in ("README.md","REPORT_ZH.md"):
        path=selection_path.parent/filename
        current=path.read_text(encoding="utf-8")
        current=current.replace('后续阶段尚未迁移至去重数据。','第二至第五阶段已迁移至去重数据，详见 ../deduplication_revision/MIGRATION_ZH.md。')
        current=current.replace('本次只修改第一阶段；第二至第五阶段既有实验仍使用历史数据口径，后续需要分别迁移或重跑，不能直接改名为去重实验。','第二至第五阶段已完成独立的去重重跑；旧实验继续保留为历史数据口径。迁移说明见 ../deduplication_revision/MIGRATION_ZH.md。')
        path.write_text(current,encoding="utf-8")


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    main()
