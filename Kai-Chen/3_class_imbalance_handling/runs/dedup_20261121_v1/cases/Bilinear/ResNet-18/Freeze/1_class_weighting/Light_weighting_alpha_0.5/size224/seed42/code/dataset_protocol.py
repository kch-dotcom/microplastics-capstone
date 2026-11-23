"""One canonical, immutable dataset contract for the deduplicated experiments."""
from functools import lru_cache
from pathlib import Path
import hashlib
import json

import numpy as np
import pandas as pd
from PIL import Image, ImageOps

CLASSES = ("hard", "line", "pellet", "foam")
SEEDS = (42, 43, 44)
EXPECTED_MANIFEST_SHA256 = "16f44dbebf8b2346f2065ff27af6620312d82b2308bce93c148d4f80d4f9340a"


def project_root(start=None):
    start = Path(start or __file__).resolve()
    for candidate in (start, *start.parents):
        if (candidate / "1_image_preprocessing/selection.json").is_file():
            return candidate
    raise FileNotFoundError(f"Cannot locate the experiment root from {start}")


def file_hash(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def write_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(value, indent=2, ensure_ascii=False), encoding="utf-8")
    temporary.replace(path)


def safe_file(root, relative):
    root = Path(root).resolve()
    path = (root / relative).resolve()
    if not path.is_relative_to(root) or path == root:
        raise ValueError(f"Unsafe dataset path: {relative}")
    return path


def load_dataset(root=None):
    root = project_root(root)
    base = root / "1_image_preprocessing/1.3_image_dataset"
    manifest = base / "deduplication/dataset_manifest.csv"
    if file_hash(manifest) != EXPECTED_MANIFEST_SHA256:
        raise ValueError("Canonical deduplicated manifest changed; stop before training")
    frame = pd.read_csv(manifest)
    assert len(frame) == 4100 and frame.path.is_unique
    assert frame.split.value_counts().to_dict() == {"train": 2654, "validation": 674, "test": 772}
    assert not frame.groupby("source_group").split.nunique().gt(1).any()
    assert frame.file_sha256.is_unique and frame.pixel_sha256.is_unique
    counts = tuple(int(n) for n in frame.loc[frame.split == "train", "class"].value_counts().reindex(CLASSES))
    assert counts == (1746, 477, 317, 114)
    for column in ("path", "raw_path"):
        for relative, label in zip(frame[column], frame["class"]):
            parts = Path(relative).parts
            assert len(parts) == 2 and parts[0] == label and ".." not in parts
    return frame, base / "Bilinear_deduplicated", base / "original_data/deduplicated", manifest, counts


def preprocess(image, size=224):
    rgb = image.convert("RGB")
    pixels = np.asarray(rgb)
    border = np.concatenate((pixels[0], pixels[-1], pixels[:, 0], pixels[:, -1]), axis=0)
    fill = tuple(np.median(border, axis=0).astype(np.uint8).tolist())
    side = max(rgb.size)
    left, top = (side - rgb.width) // 2, (side - rgb.height) // 2
    square = ImageOps.expand(rgb, (left, top, side - rgb.width - left, side - rgb.height - top), fill=fill)
    return square.resize((size, size), Image.Resampling.BILINEAR, reducing_gap=None)


def audit_inputs(root=None, *, verify_pixels=False):
    frame, images, raw, manifest, counts = load_dataset(root)
    assert {p.relative_to(images).as_posix() for p in images.rglob("*.png")} == set(frame.path)
    inventory = []
    for row in frame.itertuples(index=False):
        path, original = safe_file(images, row.path), safe_file(raw, row.raw_path)
        assert file_hash(original) == row.file_sha256, f"Original changed: {row.raw_path}"
        with Image.open(path) as saved:
            assert saved.mode == "RGB" and saved.size == (224, 224), row.path
            if verify_pixels:
                with Image.open(original) as source:
                    assert np.array_equal(np.asarray(saved), np.asarray(preprocess(source))), row.path
        inventory.append({"path": row.path, "split": row.split, "sha256": file_hash(path)})
    identity = hashlib.sha256(json.dumps({"manifest_sha256": file_hash(manifest), "images": inventory},
                                        sort_keys=True, separators=(",", ":")).encode()).hexdigest()
    return {"dataset_version": "deduplicated_v1", "data_identity_sha256": identity,
            "manifest_sha256": file_hash(manifest), "classes": list(CLASSES),
            "train_counts": dict(zip(CLASSES, counts)), "split_counts": frame.split.value_counts().to_dict(),
            "input_audit": inventory, "preprocessing": "RGB; median-border square padding; Pillow Bilinear",
            "historical_test_access": True}


@lru_cache(maxsize=1)
def dataset_provenance():
    """Verify inputs once per process; compare against the published audit on every new process."""
    root = project_root()
    current = audit_inputs(root)
    expected = json.loads((root / "deduplication_revision/data_contract.json").read_text(encoding="utf-8"))
    if current["data_identity_sha256"] != expected["data_identity_sha256"]:
        raise ValueError("Dataset content differs from the frozen audit")
    return {k: v for k, v in current.items() if k != "input_audit"}


def require_upstream(directory):
    directory = Path(directory)
    receipt = json.loads((directory / "acceptance.json").read_text(encoding="utf-8"))
    config = json.loads((directory / "config.json").read_text(encoding="utf-8"))
    assert receipt["passed"] and not config.get("smoke_only", False)
    if config.get("data_identity_sha256") != dataset_provenance()["data_identity_sha256"]:
        raise ValueError(f"Wrong dataset version in upstream run: {directory}")
    assert file_hash(directory / "split_manifest.csv") == EXPECTED_MANIFEST_SHA256
    lock = json.loads((directory / "evaluation_lock.json").read_text(encoding="utf-8"))
    for relative, digest in lock["files"].items():
        assert file_hash(safe_file(directory, relative)) == digest, relative
    return config


def require_feature(path, metadata):
    if metadata.get("data_identity_sha256") != dataset_provenance()["data_identity_sha256"]:
        raise ValueError(f"Wrong dataset identity in feature cache: {path}")
    if metadata.get("array_sha256") != file_hash(path):
        raise ValueError(f"Feature cache changed: {path}")
