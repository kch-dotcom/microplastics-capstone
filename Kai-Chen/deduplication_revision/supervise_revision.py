"""Record process failures so an interrupted batch cannot appear complete."""
from pathlib import Path
import runpy
import sys
import traceback

root=Path(r"E:\Microplastics-capstone")
sys.path.insert(0,str(root))
from dataset_protocol import write_json

try:
    runpy.run_path(str(root/"dedup_workflow.py"),run_name="__main__")
except BaseException as error:
    write_json(root/"deduplication_revision/status.json",{"phase":"failed","error":repr(error),"traceback":traceback.format_exc()})
    raise
print("BATCH_COMPLETE",flush=True)
