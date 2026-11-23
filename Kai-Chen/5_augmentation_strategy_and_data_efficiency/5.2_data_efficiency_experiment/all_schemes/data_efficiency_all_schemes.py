"""Six nested fractions x U1-U5 x three fresh seeds; frozen features and original-only evaluation."""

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
import hashlib
import json
from pathlib import Path
import shutil
import sys
import time

import numpy as np
import pandas as pd
import torch
from PIL import Image

from data_efficiency_experiment import FRACTIONS, nested_subsets
from dataset_handling_comparison import (
    ROOT, DATA, SPLIT_SHA256, Comparison, training_entries, metrics, select_scheme, check_original_manifest,
    CLASSES, COUNTS, SEEDS, VIEWS, BATCH, EPOCHS, build_model, state_hash, digest_arrays, write_json,
)

SCHEMES = ("U1", "U2", "U3", "U4", "U5")
STAGE_ROOT = Path(r"E:\Microplastics-capstone\5_augmentation_strategy_and_data_efficiency")


def latest_original_run(stage):
    root = STAGE_ROOT / stage
    run = Path(json.loads((root / "latest_run.json").read_text(encoding="utf-8"))["directory"])
    config = require_upstream(run)
    assert config["augment_train_only"] and config["evaluation_views"] == ["original"]
    return run


def file_hash(path):
    value = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            value.update(block)
    return value.hexdigest()


def folder(root, percent, scheme, seed):
    return Path(root) / f"fraction_{percent}/primary" / scheme / f"seed{seed}"


class AllSchemes(Comparison):
    def __init__(self, output_root=None, feature_source=None):
        super().__init__(output_root or ROOT / "results/data_efficiency_all_schemes")
        self.run_dir = self.directory
        self.feature_source = Path(feature_source).resolve() if feature_source else latest_original_run("5.1_augmentation_strategy_comparison")
        self.current_fraction = None

    def status(self, phase, **extra):
        write_json(getattr(self, "run_dir", self.directory) / "status.json", {
            "phase": phase, "utc": datetime.now(timezone.utc).isoformat(),
            "completed_training_runs": len(self.records),
            "fraction_percent": getattr(self, "current_fraction", None), **extra})

    def prepare(self):
        source = self.feature_source
        require_upstream(source)
        assert file_hash(source / "split_manifest.csv") == SPLIT_SHA256
        self.frame = pd.read_csv(source / "split_manifest.csv")
        assert not self.frame.groupby("source_group").split.nunique().gt(1).any()
        self.rows = {split: self.frame.loc[self.frame.split == split].reset_index(drop=True)
                     for split in ("train", "validation", "test")}
        self.labels = {split: rows["class"].map(dict(zip(CLASSES, range(4)))).to_numpy()
                       for split, rows in self.rows.items()}
        assert np.bincount(self.labels["train"], minlength=4).tolist() == list(COUNTS)
        for row in pd.read_csv(source / "input_audit.csv").itertuples(index=False):
            assert file_hash(DATA / row.path) == row.sha256, f"Input image changed: {row.path}"
        self.images = {"validation": []}
        with Image.open(DATA / self.rows["validation"].iloc[0].path) as image:
            self.images["validation"].append(image.convert("RGB"))
        for name in ("split_manifest.csv", "input_audit.csv", "original_counts.csv", "augmentation_preview.png"):
            shutil.copy2(source / name, self.run_dir / name)
        manifests = self.run_dir / "manifests"
        manifests.mkdir()
        for split in ("validation", "test"):
            shutil.copy2(source / "manifests" / f"{split}_originals.csv", manifests / f"{split}_originals.csv")
        self.config = json.loads((source / "config.json").read_text(encoding="utf-8"))
        assert self.config["augment_train_only"] and self.config["evaluation_views"] == ["original"]
        self.config.update({
            "experiment": "data_efficiency_all_schemes", "schemes": list(SCHEMES),
            "fractions_percent": list(FRACTIONS), "fresh_training_runs": 90,
            "subset_rounding": "(percent * original_class_count + 50) // 100",
            "subset_rng": "PCG64 SeedSequence([seed,1000,class_index]); class-wise nested prefixes",
            "training_augmentation": "filter full-training seeded U1-U5 manifests by nested original subset; hard original only",
            "feature_source": str(source), "fixed_budget": "15 cycles per condition; updates and reads differ",
            "test_policy": "all 90 checkpoint hashes and validation analyses locked before 90 test evaluations; no test reselection",
            "script_sha256": file_hash(Path(__file__)), "full_fraction_retrained": True,
        })
        self.analysis_rules = {
            "primary_metric": "original-only per-original macro-F1", "sample_standard_deviation_ddof": 1,
            "fraction_selection": "describe all six measured fractions; no unplanned saturation or minimum acceptable threshold",
            "scheme_selection_per_fraction": "within .005 of maximum mean validation macro-F1, prefer fewer entries then lower SD",
            "relative_delta": "same seed and same scheme, metric(percent)-metric(100)",
            "adjacent_gain": "same seed and scheme, higher fraction minus adjacent lower fraction",
            "test_gate": "locked checkpoints and validation CSVs; test scores do not affect model or scheme choices",
        }
        write_json(self.run_dir / "analysis_rules.json", self.analysis_rules)
        self.config.update(dataset_provenance())
        write_json(self.run_dir / "config.json", self.config)
        code = self.run_dir / "code"
        code.mkdir()
        shutil.copy2(_DATASET_ROOT / "dataset_protocol.py", code / "dataset_protocol.py")
        for name in ("data_efficiency_all_schemes.py", "dataset_handling_comparison.py",
                     "augmentation_comparison.py", "data_efficiency_experiment.py", "original_only_reports.py"):
            shutil.copy2(Path(__file__).with_name(name), code / name)
        requirements = Path(__file__).with_name("requirements.txt")
        if not requirements.exists():
            requirements = ROOT / "requirements.txt"
        shutil.copy2(requirements, code / "requirements.txt")
        self.subsets, self.all_entries = {}, {}
        audits, counts = [], []
        labels = self.labels["train"]
        for seed in SEEDS:
            ladder = nested_subsets(labels, seed)
            previous_subset = set()
            masters = {scheme: training_entries(labels, seed, scheme) for scheme in SCHEMES}
            for percent in FRACTIONS:
                subset = ladder[percent]
                assert previous_subset <= set(subset)
                previous_subset = set(subset)
                self.subsets[percent, seed] = subset
                raw_counts = np.bincount(labels[subset], minlength=4)
                assert raw_counts.tolist() == [(percent * n + 50) // 100 for n in COUNTS]
                subset_rows = self.rows["train"].iloc[subset].reset_index(drop=True).copy()
                subset_rows.insert(0, "original_index", subset)
                subset_rows.to_csv(manifests / f"subset_{percent}_seed{seed}.csv", index=False)
                counts.append({"fraction_percent": percent, "seed": seed, "original_images": len(subset),
                               **dict(zip(CLASSES, raw_counts.tolist())), "subset_sha256": digest_arrays(subset)})
                preceding = set()
                for scheme in SCHEMES:
                    indices, views = masters[scheme]
                    keep = np.isin(indices, subset)
                    indices, views = indices[keep], views[keep]
                    assert np.array_equal(np.unique(indices), subset)
                    assert not views[labels[indices] == 0].any()
                    expected = raw_counts * np.array((1, int(scheme[1]), int(scheme[1]), int(scheme[1])))
                    assert np.array_equal(np.bincount(labels[indices], minlength=4), expected)
                    pairs = set(zip(indices.tolist(), views.tolist()))
                    assert len(pairs) == len(indices) and preceding <= pairs
                    preceding = pairs
                    self.all_entries[percent, seed, scheme] = indices, views
                    rows = self.rows["train"].iloc[indices].reset_index(drop=True).copy()
                    rows.insert(0, "original_index", indices)
                    rows["view_id"], rows["view"] = views, [VIEWS[v] for v in views]
                    rows.to_csv(manifests / f"entries_{percent}_{scheme}_seed{seed}.csv", index=False)
                    audits.append({"fraction_percent": percent, "scheme": scheme, "seed": seed,
                                   "original_images": len(subset), "entries_per_cycle": len(indices),
                                   "updates_per_cycle": int(np.ceil(len(indices) / BATCH)),
                                   **dict(zip(CLASSES, expected.tolist())), "manifest_sha256": digest_arrays(indices, views)})
        pd.DataFrame(counts).to_csv(self.run_dir / "subset_audit.csv", index=False)
        pd.DataFrame(audits).to_csv(self.run_dir / "training_manifest_summary.csv", index=False)
        self.feature_provenance = {}
        self.load_features("train")
        self.load_features("validation")
        write_json(self.run_dir / "preflight.json", {"passed": True, "input_images_hashed": len(self.frame),
                   "nested_subsets": 18, "training_manifests": 90, "same_original_views_across_fractions": True,
                   "validation_originals": 674, "test_originals": 772, "schemes": list(SCHEMES)})
        self.status("ready", planned_training_runs=90)
        print(f"Preflight passed: 90 runs. Output: {self.run_dir}", flush=True)

    def load_features(self, split):
        cache_dir = self.run_dir / "features"
        cache_dir.mkdir(exist_ok=True)
        source = self.feature_source / "features" / f"{split}.npy"
        destination = cache_dir / source.name
        shutil.copy2(source, destination)
        assert file_hash(destination) == file_hash(source)
        metadata = json.loads(source.with_suffix(".json").read_text())
        require_feature(source, metadata)
        data = np.load(destination)
        assert data.shape == (len(self.rows[split]), 6 if split == "train" else 1, 1280) and data.dtype == np.float32
        self.cache[split] = torch.as_tensor(data, device=self.device)
        self.feature_provenance[split] = {"source": str(source), "sha256": file_hash(source),
            "metadata": json.loads(source.with_suffix(".json").read_text())}
        write_json(self.run_dir / "feature_provenance.json", self.feature_provenance)

    def aggregate(self, include_test=False):
        runs, classes = [], []
        for record in self.records:
            percent, scheme, seed = record["fraction_percent"], record["scheme"], record["seed"]
            for split in (("validation", "test") if include_test else ("validation",)):
                scores = record["validation"] if split == "validation" else json.loads((folder(self.run_dir, percent, scheme, seed) / "test_metrics.json").read_text())
                runs.append({"split": split, "fraction_percent": percent, "scheme": scheme, "seed": seed,
                             "macro_f1": scores["original"]["macro_f1"], "single_view_macro_f1": scores["single_view"]["macro_f1"],
                             "original_images": record["original_images"], "entries_per_cycle": record["entries_per_cycle"],
                             "updates": record["train_updates"], "seconds": record["training_loop_seconds"]})
                for kind in ("original", "single_view"):
                    classes.extend({"split": split, "fraction_percent": percent, "scheme": scheme,
                                    "seed": seed, "evaluation": kind, "class": name,
                                    **scores[kind]["per_class"][name]} for name in CLASSES)
        table = pd.DataFrame(runs)
        summary = table.groupby(["split", "fraction_percent", "scheme"], as_index=False).agg(
            macro_f1_mean=("macro_f1", "mean"), macro_f1_std=("macro_f1", "std"),
            single_view_macro_f1_mean=("single_view_macro_f1", "mean"), entries_per_cycle=("entries_per_cycle", "first"),
            updates_mean=("updates", "mean"), seconds_mean=("seconds", "mean"))
        if not include_test:
            table.to_csv(self.run_dir / "validation_runs.csv", index=False)
            summary.to_csv(self.run_dir / "validation_summary.csv", index=False)
            selections = []
            for percent in FRACTIONS:
                selected = summary.loc[summary.fraction_percent == percent].rename(columns={
                    "macro_f1_mean": "validation_macro_f1_mean", "macro_f1_std": "validation_macro_f1_std"})
                selections.append({"fraction_percent": percent, "selected_scheme": select_scheme(selected),
                                   "based_on": "validation only"})
            pd.DataFrame(selections).to_csv(self.run_dir / "validation_selection.csv", index=False)
        else:
            table.to_csv(self.run_dir / "all_runs.csv", index=False)
            summary.to_csv(self.run_dir / "summary.csv", index=False)
            class_table = pd.DataFrame(classes)
            class_table.to_csv(self.run_dir / "per_class_runs.csv", index=False)
            class_table.groupby(["split", "fraction_percent", "scheme", "evaluation", "class"]).agg(
                precision_mean=("precision", "mean"), recall_mean=("recall", "mean"),
                f1_mean=("f1-score", "mean"), f1_std=("f1-score", "std"), original_support=("support", "first")
            ).reset_index().to_csv(self.run_dir / "per_class_summary.csv", index=False)
            relative, adjacent = [], []
            for (split, scheme, seed), group in table.groupby(["split", "scheme", "seed"]):
                values = group.set_index("fraction_percent")
                for percent in FRACTIONS:
                    relative.append({"split": split, "scheme": scheme, "seed": seed, "fraction_percent": percent,
                                     "delta_vs_100": values.loc[percent, "macro_f1"] - values.loc[100, "macro_f1"]})
                for lower, upper in zip(FRACTIONS[:-1], FRACTIONS[1:]):
                    delta = values.loc[upper, "macro_f1"] - values.loc[lower, "macro_f1"]
                    adjacent.append({"split": split, "scheme": scheme, "seed": seed, "lower_percent": lower,
                                     "upper_percent": upper, "gain": delta,
                                     "gain_per_100_originals": 100 * delta / (values.loc[upper, "original_images"] - values.loc[lower, "original_images"])})
            pd.DataFrame(relative).to_csv(self.run_dir / "relative_to_100.csv", index=False)
            pd.DataFrame(adjacent).to_csv(self.run_dir / "adjacent_gains.csv", index=False)
        return summary

    def lock(self):
        assert len(self.records) == 90
        paths = ["analysis_rules.json", "validation_runs.csv", "validation_summary.csv", "validation_selection.csv"]
        paths += [str((folder(self.run_dir, r["fraction_percent"], r["scheme"], r["seed"]) / name).relative_to(self.run_dir))
                  for r in self.records for name in ("best.pt", "result.json", "validation_original_predictions.csv")]
        lock = {"utc": datetime.now(timezone.utc).isoformat(), "files": {p: file_hash(self.run_dir / p) for p in paths},
                "training_runs": 90, "test_evaluations_before_lock": 0}
        write_json(self.run_dir / "evaluation_lock.json", lock)
        self.lock_hash = file_hash(self.run_dir / "evaluation_lock.json")

    def run(self):
        self.prepare()
        for percent in reversed(FRACTIONS):
            self.current_fraction = percent
            self.directory = self.run_dir / f"fraction_{percent}"
            self.entries = {(seed, scheme): self.all_entries[percent, seed, scheme]
                            for seed in SEEDS for scheme in SCHEMES}
            self.config["current_fraction_percent"] = percent
            for seed in SEEDS:
                for scheme in SCHEMES:
                    record = self.train(scheme, seed, "primary")
                    record.update({"fraction_percent": percent,
                                   "original_images": len(self.subsets[percent, seed]),
                                   "subset_sha256": digest_arrays(self.subsets[percent, seed]),
                                   "checkpoint": str((folder(self.run_dir, percent, scheme, seed) / "best.pt").relative_to(self.run_dir))})
                    write_json(folder(self.run_dir, percent, scheme, seed) / "result.json", record)
            print(f"Fraction {percent}% complete: {len(self.records)}/90 runs", flush=True)
        self.directory = self.run_dir
        self.aggregate()
        self.lock()
        self.status("validation_locked", test_evaluations=0)
        self.load_features("test")
        for count, record in enumerate(self.records, 1):
            target = folder(self.run_dir, record["fraction_percent"], record["scheme"], record["seed"])
            model = build_model(record["seed"], self.device)
            saved = torch.load(target / "best.pt", map_location=self.device, weights_only=True)
            lock = json.loads((self.run_dir / "evaluation_lock.json").read_text())
            relative = str((target / "best.pt").relative_to(self.run_dir))
            assert file_hash(target / "best.pt") == lock["files"][relative]
            model.load_state_dict(saved["state_dict"])
            scores = self.evaluate(model, "test", target)
            write_json(target / "test_metrics.json", scores)
            del model, saved
            if count % 15 == 0:
                self.status("test_evaluation", completed_test_evaluations=count)
                print(f"Locked test evaluation {count}/90", flush=True)
        summary = self.aggregate(include_test=True)
        self.report(summary)
        self.status("checking")
        acceptance = check_run(self.run_dir)
        from original_only_reports import write_report
        write_report(self.run_dir, "5.2")
        self.status("complete", test_evaluations=90, total_elapsed_seconds=time.perf_counter() - self.started)
        write_json(self.run_dir.parents[1] / "latest_run.json", {"directory": str(self.run_dir), **acceptance})
        print(f"COMPLETE: {self.run_dir}", flush=True)

    def report(self, summary):
        import matplotlib.pyplot as plt
        figure, axes = plt.subplots(1, 2, figsize=(13, 4.5), sharey=True)
        for axis, split in zip(axes, ("validation", "test")):
            for scheme in SCHEMES:
                points = summary.loc[(summary.split == split) & (summary.scheme == scheme)].sort_values("fraction_percent")
                axis.errorbar(points.fraction_percent, points.macro_f1_mean, yerr=points.macro_f1_std,
                              marker="o", capsize=3, label=scheme)
            axis.set_xlabel("Original training fraction (%)")
            axis.set_xticks(FRACTIONS)
            axis.set_title(split.title() + ": original-only per-original macro-F1")
            axis.set_ylim(.82, .96)
            axis.set_yticks(np.arange(.82, .961, .02))
            axis.tick_params(axis="y", labelleft=True)
            axis.grid(alpha=.2)
            axis.legend(loc="lower right", ncol=5, fontsize=9)
        axes[0].set_ylabel("Macro-F1 (mean +/- sample SD)")
        figure.tight_layout()
        figure.savefig(self.run_dir / "data_efficiency_curves.png", dpi=170)
        plt.close(figure)
        sections = ["# U1—U5按比例减少训练数据实验", "",
            "完成六个比例（100%、75%、50%、30%、20%、10%）×五种方案×三个种子的90次独立初始化训练；没有完全平衡B方案。",
            "## 抽样与增强规则", "先在原始训练集中按类别分层、按比例四舍五入抽样，三个种子分别使用嵌套子集。相同种子下，各方案使用相同原图；同一原图的增强变换在不同比例中保持一致。",
            "U1保留子集原图；U2—U5分别使Line、Pellet、Foam达到子集原图数量的2—5倍，Hard保持子集原图数量且不增强。每个新增条目使用一种固定旋转或翻折，每轮仅打乱顺序。没有补齐平衡或类别加权。",
            "| 原图比例 | Hard | Line | Pellet | Foam | 原图总数 |", "|---|---:|---:|---:|---:|---:|"]
        subset_counts = pd.read_csv(self.run_dir / "subset_audit.csv")
        for percent in reversed(FRACTIONS):
            row = subset_counts.loc[(subset_counts.fraction_percent == percent) & (subset_counts.seed == 42)].iloc[0]
            sections.append(f"| {percent}% | {row.hard} | {row.line} | {row.pellet} | {row.foam} | {row.original_images} |")
        sections += ["", "## 固定训练和评估条件", "EfficientNet-B0 / Freeze，ImageNet预训练；骨干及BatchNorm状态固定，仅训练Dropout(0.2)+Linear分类层。Bilinear 224×224 RGB，ImageNet归一化，Adam学习率0.001、batch size 32、未加权交叉熵、每组15轮，种子42、43、44。所有90组重新初始化，100%也重新训练；冻结特征沿用已验收缓存，不继承任何训练后分类层权重。",
            "只增强训练集。验证674张、测试772张原图固定不减少、不增强，每张原图仅预测一次。按原图验证Macro-F1重新选择权重和方案。全部90份验证权重与分析结果锁定后，才进行本轮90次原图测试评估；测试结果不用于重选权重或方案。"]
        for split, title in (("validation", "验证"), ("test", "测试")):
            sections += ["", f"## {title}Macro-F1（均值±样本标准差）", "| 原图比例 | U1 | U2 | U3 | U4 | U5 |", "|---|---:|---:|---:|---:|---:|"]
            indexed = summary.loc[summary.split == split].set_index(["fraction_percent", "scheme"])
            for percent in reversed(FRACTIONS):
                values = [f"{indexed.loc[(percent, s), 'macro_f1_mean']:.4f} ± {indexed.loc[(percent, s), 'macro_f1_std']:.4f}" for s in SCHEMES]
                sections.append(f"| {percent}% | " + " | ".join(values) + " |")
        selections = pd.read_csv(self.run_dir / "validation_selection.csv")
        sections += ["", "## 验证集选择记录", "每个比例沿用0.005验证均分容差，优先较少训练条目，再比较标准差。该规则是实用取舍，不是统计等效检验。未指定可接受性能损失，因此不自动宣布某个最低数据比例已足够。",
                     "；".join(f"{row.fraction_percent}%：{row.selected_scheme}" for row in selections.itertuples(index=False)) + "。",
                     "", "## 成本与解释边界", "所有组固定15轮，低比例和不同倍数的更新次数、读取量与耗时不同。本实验比较该训练规则下的数据效率，不能把差异全部归因于独立样本数量。特征缓存只缓存冻结骨干输出，分类层Dropout和Adam仍逐batch训练；计时为分类层训练及验证时间，不与历史完整图像前向耗时直接比较。",
                     "10%仅11张Foam训练原图；增强不会增加独立原图。验证Foam为38张、来自1个记录中的来源组；测试Foam为28张、来自2组。三个训练种子不替代独立数据划分；来源组部分由文件名推导；历史测试集已经被查看，不能作为新的完全未接触测试集。所有曲线显示实测均值和标准差，不作单调拟合或事后饱和阈值判定。",
                     "", "## 文件与验收", "`manifests/`含18份原图子集及90份训练条目清单；每个fraction目录的primary/U*/seed*含完整最佳权重、15轮历史、打乱顺序、逐版本概率、原图预测和混淆矩阵。`summary.csv`、`per_class_summary.csv`、`relative_to_100.csv`、`adjacent_gains.csv`分别汇总整体、类别、相对100%变化及相邻比例收益。`evaluation_lock.json`记录测试前锁定的文件哈希，`acceptance.json`记录独立验收。"]
        (self.run_dir / "REPORT_ZH.md").write_text("\n\n".join("\n".join(block) if isinstance(block, list) else block for block in self._paragraphs(sections)) + "\n", encoding="utf-8")

    @staticmethod
    def _paragraphs(lines):
        """Keep adjacent Markdown table rows in one block."""
        blocks = []
        for line in lines:
            if line.startswith("|"):
                if blocks and isinstance(blocks[-1], list):
                    blocks[-1].append(line)
                else:
                    blocks.append([line])
            elif line:
                blocks.append(line)
        return blocks


def check_run(root):
    root = Path(root)
    assert file_hash(root / "split_manifest.csv") == SPLIT_SHA256
    frame = pd.read_csv(root / "split_manifest.csv")
    assert not frame.groupby("source_group").split.nunique().gt(1).any()
    config = json.loads((root / "config.json").read_text(encoding="utf-8"))
    assert config["augment_train_only"] and config["evaluation_views"] == ["original"]
    for split in ("validation", "test"):
        check_original_manifest(root, frame, split)
    train = frame.loc[frame.split == "train"].reset_index(drop=True)
    labels = train["class"].map(dict(zip(CLASSES, range(4)))).to_numpy()
    lock = json.loads((root / "evaluation_lock.json").read_text())
    assert lock["training_runs"] == 90 and lock["test_evaluations_before_lock"] == 0
    for relative, digest in lock["files"].items():
        assert file_hash(root / relative) == digest, f"Locked file changed: {relative}"
    hashes, records = {}, []
    provenance = json.loads((root / "feature_provenance.json").read_text())
    expected_backbone = provenance["train"]["metadata"]["frozen_backbone_sha256"]
    for split, details in provenance.items():
        assert file_hash(root / "features" / f"{split}.npy") == details["sha256"]
        assert details["metadata"]["frozen_backbone_sha256"] == expected_backbone
    for seed in SEEDS:
        ladder = nested_subsets(labels, seed)
        for percent in FRACTIONS:
            subset = pd.read_csv(root / "manifests" / f"subset_{percent}_seed{seed}.csv")
            assert np.array_equal(subset.original_index, ladder[percent])
            assert subset.path.tolist() == train.iloc[ladder[percent]].path.tolist()
            for scheme in SCHEMES:
                target = folder(root, percent, scheme, seed)
                record = json.loads((target / "result.json").read_text())
                records.append(record)
                assert (record["fraction_percent"], record["scheme"], record["seed"]) == (percent, scheme, seed)
                assert hashes.setdefault(seed, record["initial_model_sha256"]) == record["initial_model_sha256"]
                assert record["frozen_backbone_sha256"] == expected_backbone
                assert record["frozen_backbone_unchanged"] and record["classifier_updated"]
                indices, views = training_entries(labels, seed, scheme)
                keep = np.isin(indices, ladder[percent])
                indices, views = indices[keep], views[keep]
                manifest = pd.read_csv(root / "manifests" / f"entries_{percent}_{scheme}_seed{seed}.csv")
                assert np.array_equal(manifest.original_index, indices) and np.array_equal(manifest.view_id, views)
                assert manifest.path.tolist() == train.iloc[indices].path.tolist() and manifest.split.eq("train").all()
                assert record["manifest_sha256"] == digest_arrays(indices, views)
                assert record["subset_sha256"] == digest_arrays(ladder[percent])
                history = pd.read_csv(target / "history.csv")
                updates_per_epoch = int(np.ceil(len(indices) / BATCH))
                assert history.updates.tolist() == [updates_per_epoch * n for n in range(1, 16)]
                assert history.train_reads.tolist() == [len(indices) * n for n in range(1, 16)]
                assert record["train_reads"] == len(indices) * EPOCHS
                assert record["train_updates"] == updates_per_epoch * EPOCHS
                best = history.iloc[history.validation_macro_f1.to_numpy().argmax()]
                assert int(best.updates) == record["best_updates"]
                with np.load(target / "shuffle_orders.npz") as schedules:
                    orders = [schedules[f"cycle{n}"] for n in range(1, 16)]
                    for n, order in enumerate(orders, 1):
                        assert np.array_equal(order, np.random.default_rng(np.random.SeedSequence([seed, n, 202])).permutation(len(indices)).astype(np.int32))
                    assert digest_arrays(*orders) == record["shuffle_sha256"]
                saved = torch.load(target / "best.pt", map_location="cpu", weights_only=True)
                backbone = {k.removeprefix("features."): v for k, v in saved["state_dict"].items() if k.startswith("features.")}
                assert state_hash(backbone) == expected_backbone
                assert saved["config"]["current_fraction_percent"] == percent
                assert saved["best_updates"] == record["best_updates"]
                assert saved["validation_macro_f1"] == record["validation"]["original"]["macro_f1"]
                del saved
                for split in ("validation", "test"):
                    reference = frame.loc[frame.split == split].reset_index(drop=True)
                    versions = pd.read_csv(target / f"{split}_view_probabilities.csv", float_precision="round_trip")
                    fixed = pd.read_csv(root / "manifests" / f"{split}_originals.csv")
                    assert versions[["path", "class", "source_group", "split", "view_id"]].equals(fixed[["path", "class", "source_group", "split", "view_id"]])
                    probabilities = versions[[f"p_{name}" for name in CLASSES]].to_numpy().reshape(-1, 1, 4)
                    assert np.isfinite(probabilities).all() and (probabilities >= 0).all()
                    assert np.allclose(probabilities.sum(2), 1, atol=1e-6)
                    means = probabilities[:, 0]
                    originals = pd.read_csv(target / f"{split}_original_predictions.csv", float_precision="round_trip")
                    assert originals.path.tolist() == reference.path.tolist()
                    assert np.array_equal(means, originals[[f"p_{name}" for name in CLASSES]].to_numpy())
                    truth = reference["class"].map(dict(zip(CLASSES, range(4)))).to_numpy()
                    scores = record["validation"] if split == "validation" else json.loads((target / "test_metrics.json").read_text())
                    assert metrics(truth, means) == scores["original"]
                    assert metrics(truth, probabilities[:, 0]) == scores["single_view"]
                    assert originals.prediction.tolist() == [CLASSES[x] for x in means.argmax(1)]
    assert len(list(root.glob("fraction_*/primary/U*/seed*/best.pt"))) == 90
    assert len(list(root.glob("fraction_*/primary/U*/seed*/test_metrics.json"))) == 90
    summary = pd.read_csv(root / "summary.csv")
    for row in summary.itertuples(index=False):
        values = []
        for record in records:
            if record["fraction_percent"] == row.fraction_percent and record["scheme"] == row.scheme:
                score = record["validation"] if row.split == "validation" else json.loads((folder(root, row.fraction_percent, row.scheme, record["seed"]) / "test_metrics.json").read_text())
                values.append(score["original"]["macro_f1"])
        assert len(values) == 3 and np.isclose(np.mean(values), row.macro_f1_mean, atol=1e-14, rtol=0)
        assert np.isclose(np.std(values, ddof=1), row.macro_f1_std, atol=1e-14, rtol=0)
    selections = pd.read_csv(root / "validation_selection.csv")
    for row in selections.itertuples(index=False):
        candidates = summary.loc[(summary.split == "validation") & (summary.fraction_percent == row.fraction_percent)].rename(columns={"macro_f1_mean": "validation_macro_f1_mean", "macro_f1_std": "validation_macro_f1_std"})
        assert select_scheme(candidates) == row.selected_scheme
    acceptance = {"passed": True, "augment_train_only": True, "evaluation_views": ["original"],
                  "validation_prediction_rows": 674, "test_prediction_rows": 772,
                  "fresh_training_runs": 90, "checkpoints_loaded": 90, "test_evaluations": 90,
                  "schemes": list(SCHEMES), "fractions_percent": list(FRACTIONS), "nested_subsets": 18,
                  "locked_before_test": True, "probabilities_reaggregated": True, "split_sha256": SPLIT_SHA256}
    write_json(root / "acceptance.json", acceptance)
    print(json.dumps(acceptance), flush=True)
    return acceptance


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    sys.stderr.reconfigure(encoding="utf-8")
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", type=Path)
    parser.add_argument("--output-root", type=Path)
    parser.add_argument("--feature-source", type=Path)
    args = parser.parse_args()
    if args.check:
        check_run(args.check)
    else:
        experiment = AllSchemes(args.output_root, args.feature_source)
        try:
            experiment.run()
        except BaseException as error:
            experiment.status("failed", error=repr(error))
            raise
