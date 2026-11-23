"""Add the observed input-version limitation to accepted reports, never to locked metrics."""
import json
import os
from pathlib import Path
import re
import sys

import pandas as pd

ROOT=Path(r"E:\Microplastics-capstone")
REVISION=ROOT/"deduplication_revision"
sys.path.insert(0,str(ROOT))
from dataset_protocol import write_json


def annotate():
    receipt=json.loads((REVISION/"legacy_input_pixel_audit.json").read_text(encoding="utf-8"))
    assert receipt["passed"] and receipt["surviving_images_checked"]==4100
    state_path=REVISION/"dedup_20261121_v1.json"
    state=json.loads(state_path.read_text(encoding="utf-8")) if state_path.exists() else {"stages":{}}
    changed=[]
    for stage,directory in state["stages"].items():
        run=Path(directory)
        assert json.loads((run/"acceptance.json").read_text(encoding="utf-8"))["passed"]
        report=run/"REPORT.md"
        content=report.read_text(encoding="utf-8")
        marker="## Input-version audit"
        if marker not in content:
            audit=Path(os.path.relpath(REVISION/"legacy_input_pixel_audit.csv",run)).as_posix()
            if stage=="4":
                detail="All 4,100 surviving images at both 224 and 320 are pixel-identical to the freshly reconstructed inputs retained from the historical resolution comparison."
            else:
                detail="All 4,100 surviving images differ in decoded RGB pixels between the historical Bilinear export and the canonical raw-reconstructed Bilinear input. The historical resolution experiment already recorded these differences on 2026-11-03. Old/new comparisons in this phase therefore combine deduplication with an input-preprocessing revision; they do not isolate a causal effect of deleting duplicates."
            report.write_text(content+f"\n\n{marker}\n\n{detail}\n\n[Per-image input audit]({audit}). The current batch uses the independently verified canonical input selected in phase 1.\n",encoding="utf-8")
            changed.append(stage)
        comparison=run/"old_vs_new.csv"
        if comparison.exists():
            table=pd.read_csv(comparison)
            table["input_preprocessing_changed"]=stage!="4"
            table["new_input_version"]="canonical_raw_reconstructed_bilinear"
            table["old_input_version"]="fresh_raw_reconstructed_bilinear" if stage=="4" else "historical_bilinear_export"
            table.to_csv(comparison,index=False)
    write_json(REVISION/"input_version_report_notes.json",{"passed":True,"accepted_stages_annotated":list(state["stages"]),
               "locked_metrics_modified":False,"source_audit":"legacy_input_pixel_audit.csv"})
    return changed


if __name__=="__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    print(json.dumps({"reports_annotated":annotate()}),flush=True)
