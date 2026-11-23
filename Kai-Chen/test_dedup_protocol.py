"""Small runnable checks for actual leakage/version/cache failure modes."""
import json
from pathlib import Path
import tempfile

import numpy as np

from dataset_protocol import (audit_inputs, dataset_provenance, file_hash, load_dataset,
                              preprocess, project_root, require_feature, require_upstream, safe_file, write_json)


def rejects(function, *args):
    try:
        function(*args)
    except (ValueError, AssertionError):
        return
    raise AssertionError(f"Expected rejection: {function.__name__}")


def main():
    root = project_root()
    frame, images, originals, manifest, counts = load_dataset(root)
    assert counts == (1746,477,317,114)
    assert frame.split.value_counts().to_dict() == {"train":2654,"validation":674,"test":772}
    identity = dataset_provenance()["data_identity_sha256"]
    with tempfile.TemporaryDirectory(prefix="microplastics_dedup_check_") as folder:
        folder = Path(folder)
        rejects(safe_file, folder, "../escape.png")
        write_json(folder / "acceptance.json", {"passed": True})
        write_json(folder / "config.json", {"data_identity_sha256": "pre-deduplication", "smoke_only":False})
        rejects(require_upstream, folder)
        np.save(folder / "features.npy", np.ones((4,3), dtype=np.float32))
        metadata = {"data_identity_sha256":identity, "array_sha256":file_hash(folder/"features.npy")}
        require_feature(folder/"features.npy", metadata)
        rejects(require_feature, folder/"features.npy", {**metadata,"data_identity_sha256":"old"})
        np.save(folder / "features.npy", np.zeros((4,3), dtype=np.float32))
        rejects(require_feature, folder/"features.npy", metadata)
        (folder / "1_image_preprocessing/1.3_image_dataset/deduplication").mkdir(parents=True)
        write_json(folder / "1_image_preprocessing/selection.json", {})
        (folder / "1_image_preprocessing/1.3_image_dataset/deduplication/dataset_manifest.csv").write_text("old manifest", encoding="utf-8")
        rejects(load_dataset, folder)
    for percent, total in ((10,266),(20,530),(30,796),(50,1328),(75,1992),(100,2654)):
        assert sum((percent*n+50)//100 for n in counts) == total
    print(json.dumps({"passed":True,"data_identity_sha256":identity,
          "negative_checks":["path traversal","wrong upstream dataset","old cache identity","changed cache bytes","changed manifest"],
          "subset_counts":True}), flush=True)


if __name__ == "__main__":
    main()
