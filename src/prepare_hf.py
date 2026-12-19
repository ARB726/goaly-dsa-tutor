from datasets import load_dataset
from pathlib import Path
from src.prepare_dataset import (
    SYSTEM, clean_rows, split_rows, write_jsonl
)

DATASET = "NextGenInstitute/socraticDataset1680"

ds = load_dataset(DATASET, split="train")

rows = []

for r in ds:
    if r["topic"] != "Classical Search & Planning":
        continue

    rows.append({
        "group": r["concept"].casefold().strip(),
        "messages": [
            {"role": "system", "content": SYSTEM},
            {
                "role": "user",
                "content": (
                    "Student code:\n"
                    + r["student_code"]
                    + "\n\nStudent question:\n"
                    + r["student_query"]
                )
            },
            {
                "role": "assistant",
                "content": r["chosen"]
            }
        ]
    })

splits = split_rows(clean_rows(rows), seed=42)

for name, examples in splits.items():
    write_jsonl(
        Path("data/prepared_hf") / f"{name}.jsonl",
        examples
    )
    print(name, len(examples), "examples")

print("Source:", DATASET)
