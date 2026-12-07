"""Finish the Chinese conclusions and provenance only after all 345 runs pass acceptance."""
from datetime import datetime, timezone
import hashlib
from importlib.metadata import version
import json
import os
from pathlib import Path
import platform
import re
import sys

import numpy as np
import pandas as pd
from PIL import Image

ROOT=Path(r"E:\Microplastics-capstone")
REVISION=ROOT/"deduplication_revision"
sys.path.insert(0,str(ROOT))
from dataset_protocol import CLASSES, audit_inputs, file_hash, preprocess, write_json


def read(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def relative(path):
    return Path(os.path.relpath(path,REVISION)).as_posix()


def main():
    sys.stdout.reconfigure(encoding="utf-8")
    status=read(REVISION/"status.json")
    assert status["phase"]=="complete" and not status.get("smoke_only",False)
    acceptance=read(REVISION/"acceptance.json")
    assert acceptance["passed"] and acceptance["accepted_training_runs"]==345
    from annotate_input_versions import annotate
    annotate()
    stages={s["stage"]:Path(s["accepted_run"]) for s in acceptance["stages"]}
    contract=audit_inputs(ROOT,verify_pixels=True)
    assert contract["data_identity_sha256"]==acceptance["data_identity_sha256"]
    write_json(REVISION/"final_input_audit.json",contract)
    conclusions=["\n## 新一轮实验结论\n", "以下排名和策略选择均依据验证集；测试指标只作锁定选择后的描述。均值±样本标准差来自三个训练种子，不代表独立数据划分的不确定性。"]
    report_files=[]
    for stage in ("2","3","4"):
        run=stages[stage]
        summary=pd.read_csv(run/"summary.csv")
        winner=read(run/"selection.json")["validation_ranking"][0]
        row=summary[(summary.recipe==winner["recipe"]) & (summary["size"]==winner["size"])].iloc[0]
        label=f"{row.backbone} / {row.strategy}"
        if stage=="3":label+=f" / {Path(row.recipe).parent.name}"
        if stage=="4":label+=f" / {int(row['size'])}×{int(row['size'])}"
        tied=int(np.isclose(summary.validation_mean,row.validation_mean,atol=1e-12,rtol=0).sum())
        prefix=f"有 {tied} 个配置并列达到最高验证均值；其中" if tied>1 else "验证均值最高的是"
        conclusions.append(f"- 第 {stage} 阶段，本阶段保留矩阵中{prefix} **{label}**：验证 Macro-F1 **{row.validation_mean:.4f} ± {row.validation_std:.4f}**；测试 **{row.test_mean:.4f} ± {row.test_std:.4f}**。")
        report_files += [run/"REPORT.md"]
        if stage in ("2","3"):
            report_files += [ROOT/Path(recipe).parent/"REPORT.md" for recipe in summary.recipe.unique()]
    selected=read(stages["5.1"]/"selection.json")
    tests=pd.read_csv(stages["5.1"]/"selected_test_results.csv")
    conclusions.append(f"- 第 5.1 阶段按既定 0.005 验证均值容差规则选择 **{selected['selected_scheme']}**；增强候选中验证均值最高的是 **{selected['best_augmented_unbalanced']}**。选定策略的测试 Macro-F1 为 **{tests.macro_f1.mean():.4f} ± {tests.macro_f1.std():.4f}**。")
    policies=pd.read_csv(stages["5.2"]/"validation_selection.csv").sort_values("fraction_percent")
    conclusions.append("- 第 5.2 阶段，各训练比例选定的 Freeze 策略为："+"；".join(f"{int(r.fraction_percent)}%：{r.selected_scheme}" for r in policies.itertuples())+"。")
    paired=pd.read_csv(stages["5.3"]/"paired_comparison_summary.csv")
    delta=paired.loc[paired.split=="validation","delta_mean"]
    positive,negative=int((delta>1e-12).sum()),int((delta < -1e-12).sum())
    assert len(delta)==30
    conclusions.append(f"- 第 5.3 阶段的 30 个同数据比例、同策略配对条件中，Fine-tune 的验证均值较高有 **{positive}** 个，Freeze 较高有 **{negative}** 个，数值相同有 **{30-positive-negative}** 个。共享数据的这些条件并非独立试验；该比较同时包含学习率和骨干训练模式的差异。")
    conclusions.append("第三阶段继续使用原来的四个候选组合；第四、第五阶段仍为固定 EfficientNet-B0 设计。以上阶段排名不能拼接成未经验证的全局最优方案。")
    input_audit=read(REVISION/"legacy_input_pixel_audit.json")
    assert input_audit["passed"] and input_audit["legacy_pixel_differences"]==4100
    assert input_audit["historical_resolution224_equal"]==4100 and input_audit["historical_resolution320_equal"]==4100
    conclusions += ["\n## 新旧预处理版本的额外发现\n",
                    "保留下来的 4,100 张图片在旧 Bilinear 导出与当前去重 Bilinear 输入之间全部存在 RGB 像素差异。历史分辨率实验在 2026-11-03 的 source_manifest.csv 和报告中已经记录过这些差异；当前输入与该历史实验直接从原图重建的 224、320 输入逐图一致。这不是本次迁移新引入的图片损坏。",
                    "因此第二、第三、第五阶段的新旧对照同时包含去重及预处理输入版本的变化，不能把分数差异单独归因于删除重复副本。第四阶段的新旧分辨率实验使用相同的原图重建预处理。旧导出目录的具体生成实现尚未完全追溯；名义上都称 Bilinear 不足以证明像素一致。当前批次继续使用第一阶段已经核验通过的统一输入。",
                    "[逐图像素审计](legacy_input_pixel_audit.csv) · [审计结论](legacy_input_pixel_audit.json)"]
    counts=pd.read_csv(stages["5.1"]/"training_manifest_summary.csv")
    counts=counts[counts.seed==42].set_index("scheme").loc[["U1","U2","U3","U4","U5","B"]]
    conclusions += ["\n## 去重后的增强条目分布\n", "| 策略 | Hard | Line | Pellet | Foam | 总条目/轮 |", "|---|---:|---:|---:|---:|---:|"]
    for scheme,row in counts.iterrows():
        conclusions.append(f"| {scheme} | {int(row.hard)} | {int(row.line)} | {int(row.pellet)} | {int(row.foam)} | {int(row.entries_per_cycle)} |")
    assert counts.index[counts.line>counts.hard].tolist()==["U4","U5"]
    conclusions.append("Hard 原图去重后为 1,746 张；沿用原增强比例时，U4、U5 的 Line 条目分别达到 1,908、2,385，超过 Hard。因此它们不再保持 Hard 条目最多的分布。这是保留原实验矩阵后的实际变化，需与训练原图数、更新次数一起解释。增强视图不是新增的独立原图。")
    derived=REVISION/"derived_inputs/Bilinear_320/provenance.json"
    info=read(derived)
    assert info["data_identity_sha256"]==contract["data_identity_sha256"] and info["generated_from_originals"]
    dataset=ROOT/"1_image_preprocessing/1.3_image_dataset"
    for row in info["files"]:
        image_path=derived.parent/row["path"]
        assert file_hash(image_path)==row["sha256"]
        with Image.open(dataset/"original_data/deduplicated"/row["raw_path"]) as raw, Image.open(image_path) as saved:
            assert np.array_equal(np.asarray(saved),np.asarray(preprocess(raw,320)))
    input320=hashlib.sha256(json.dumps(info["files"],sort_keys=True,separators=(",", ":")).encode()).hexdigest()
    manifest=dataset/"deduplication/dataset_manifest.csv"
    source_rows=[]
    design_upstream={"2":None,"3":"2","4":"3","5.1":"3","5.2":"5.1","5.3":"5.2"}
    for stage,run in stages.items():
        assert read(run/"acceptance.json")["passed"]
        source=design_upstream[stage]
        if stage=="5.2":assert Path(read(run/"config.json")["feature_source"])==stages["5.1"]
        if stage=="5.3":assert Path(read(run/"config.json")["baseline"])==stages["5.2"]
        for p in run.glob("**/result.json"):
            if "freeze_reference" in p.relative_to(run).parts:continue
            config=read(p.parent/"config.json") if (p.parent/"config.json").exists() else read(run/"config.json")
            trace={"recorded_after_acceptance":True,"data_identity_sha256":contract["data_identity_sha256"],
                   "canonical_manifest":str(manifest),"canonical_manifest_sha256":file_hash(manifest),
                   "phase1_selection":str(ROOT/"1_image_preprocessing/selection.json"),
                   "phase1_audit":str(REVISION/"stage1_full_check.json"),
                   "upstream_run":str(stages[source]) if source else None,
                   "inherits_trained_weights":False,"design":"retained predeclared experiment matrix"}
            if stage=="5.2":trace["feature_source"]=str(stages["5.1"])
            if stage=="5.3":trace["paired_freeze_baseline"]=str(stages["5.2"])
            if config.get("image_size")==320:
                trace.update(derived_input_receipt=str(derived),derived_input_receipt_sha256=file_hash(derived),
                             actual_input_inventory_sha256=input320)
            write_json(p.parent/"upstream_provenance.json",trace)
            source_rows.append({"stage":stage,"result":str(p.relative_to(ROOT)),
                                "upstream_run":trace["upstream_run"],"provenance":str((p.parent/"upstream_provenance.json").relative_to(ROOT))})
        report_files += [run/"REPORT.md"]
    assert len(source_rows)==345
    pd.DataFrame(source_rows).to_csv(REVISION/"upstream_provenance.csv",index=False)
    links=0
    for path in set(report_files):
        for target in re.findall(r'\]\(([^)]+)\)',path.read_text(encoding="utf-8")):
            if target.startswith(("http:","https:","#")):continue
            assert (path.parent/target).exists(),(path,target)
            links+=1
    environment={"captured_at_utc":datetime.now(timezone.utc).isoformat(),"python":sys.version,"platform":platform.platform(),
                 "packages":{name:version(name) for name in ("torch","torchvision","timm","numpy","pandas","Pillow","scikit-learn","matplotlib","ipython")},
                 "note":"Per-run precision settings, initialization fingerprints and code snapshots are stored in each run."}
    write_json(REVISION/"environment.json",environment)
    target=REVISION/"MIGRATION_ZH.md"
    assert "## 新一轮实验结论" not in target.read_text(encoding="utf-8"),"Final conclusions already appended"
    with target.open("a",encoding="utf-8") as handle:
        handle.write("\n\n"+"\n\n".join(conclusions)+"\n\n[逐实验上游来源](upstream_provenance.csv) · [软件环境](environment.json) · [最终输入核验](final_input_audit.json)\n")
    write_json(REVISION/"final_audit_acceptance.json",{"passed":True,"accepted_training_runs":345,
               "upstream_records":345,"report_links_checked":links,"input224_images_reverified":4100,
               "input320_images_reverified":4100,"chinese_conclusions_updated":True,
               "executed_audit_sha256":file_hash(__file__)})
    print(json.dumps(read(REVISION/"final_audit_acceptance.json")),flush=True)


if __name__=="__main__":
    main()
