"""Combine the CSVs teammates download from SparseSight_Human_Audit.html.

Put every returned sparsesight_audit_*.csv in human_audit/returned/ and run:

    python human_audit/merge_audit_csvs.py

Writes human_audit/audit_merged.csv (one row per auditor per item) and prints
coverage per task plus any item that two people labelled differently.
"""
from pathlib import Path

import pandas as pd

HERE = Path(__file__).resolve().parent
files = sorted((HERE / "returned").glob("*.csv"))
if not files:
    raise SystemExit(f"No CSVs found in {HERE / 'returned'}")

df = pd.concat(
    [pd.read_csv(f, dtype=str, keep_default_na=False).assign(source_file=f.name) for f in files],
    ignore_index=True,
)
df["label"] = df["is_answer_text_human"].where(df["task"] == "task1_ocr_match", df["semantic_correct_human"])
# a person who sent two files keeps only their latest label per item
df = df.sort_values("labelled_at").drop_duplicates(["auditor", "task", "video_id", "question_id"], keep="last")
df.to_csv(HERE / "audit_merged.csv", index=False)

totals = {"task1_ocr_match": 40, "task2_answer_meaning": 200}
print(f"{len(files)} files, {df.auditor.nunique()} auditors: {', '.join(sorted(df.auditor.unique()))}")
for task, total in totals.items():
    t = df[(df.task == task) & (df.label != "")]
    items = t.groupby(["video_id", "question_id"])
    print(f"\n{task}: {items.ngroups} of {total} items labelled")
    print(t.label.value_counts().to_string())
    clash = items.label.nunique()
    clash = clash[clash > 1]
    if len(clash):
        print(f"  {len(clash)} item(s) labelled differently by different people:")
        for key in clash.index:
            rows = t.set_index(["video_id", "question_id"]).loc[[key]]
            print("   ", "/".join(key), "->", "; ".join(f"{a}: {l}" for a, l in zip(rows.auditor, rows.label)))
print(f"\nWrote {HERE / 'audit_merged.csv'}")
