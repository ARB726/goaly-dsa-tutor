import argparse
import json
from pathlib import Path
from src.prepare_dataset import SYSTEM, clean_rows, split_rows, write_jsonl, audit_splits

DATASET = "NextGenInstitute/socraticDataset1680"
REVISION = "f5a0f024d3edc586b214914f2404c0bfe8ed9a70"

def prepare(dataset):
    rows = []
    for row in dataset:
        if row["topic"] != "Classical Search & Planning":
            continue
        rows.append({
            "group": row["concept"].casefold().strip(),
            "messages": [
                {"role": "system", "content": SYSTEM},
                {"role": "user", "content": "Student code:\n" + row["student_code"]
                 + "\n\nStudent question:\n" + row["student_query"]},
                {"role": "assistant", "content": row["chosen"]},
            ],
        })
    splits = split_rows(clean_rows(rows), seed=42)
    audit_splits(splits)
    return splits

def main():
    from datasets import load_dataset
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", type=Path, default=Path("data/prepared_hf"))
    args = parser.parse_args()
    splits = prepare(load_dataset(DATASET, revision=REVISION, split="train"))
    for name, examples in splits.items():
        write_jsonl(args.out / f"{name}.jsonl", examples)
    manifest = {"dataset": DATASET, "revision": REVISION, "seed": 42,
                "counts": {name: len(rows) for name, rows in splits.items()}}
    (args.out / "manifest.json").write_text(json.dumps(manifest, indent=2))
    print(manifest)

if __name__ == "__main__":
    main()
