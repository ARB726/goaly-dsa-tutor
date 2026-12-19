"""Calibrate human scoring against dataset preference labels, offline."""
import argparse
import csv
import hashlib
import json
import random
from pathlib import Path
from statistics import mean
from src.evaluate import CRITERIA
from src.prepare_dataset import clean_rows, read_jsonl, write_jsonl
from src.prepare_hf import DATASET, REVISION, prepare, source_conversation

COUNT = 15
SEED = 42


def select_pairs(source, validation, count=COUNT, seed=SEED):
    source = list(source)
    if prepare(source)["validation"] != validation:
        raise ValueError("Prepared validation does not match the pinned source")
    eligible = {row["id"]: row for row in validation}
    matches = {}
    for raw in source:
        if raw["topic"] != "Classical Search & Planning":
            continue
        row = clean_rows([source_conversation(raw)])[0]
        if row["id"] not in eligible:
            continue
        rejected = raw["rejected"].strip()
        chosen = row["messages"][-1]["content"]
        if not rejected or rejected == chosen:
            raise ValueError("Missing or identical preference response")
        match = (row, rejected)
        if row["id"] in matches and matches[row["id"]] != match:
            raise ValueError("Ambiguous source preference pair")
        matches[row["id"]] = match
    if set(matches) != set(eligible):
        raise ValueError("Missing validation preference pairs")
    rng = random.Random(seed)
    selected = rng.sample(sorted(matches), count)
    pairs, key = [], {}
    for identifier in selected:
        row, rejected = matches[identifier]
        responses = {"chosen": row["messages"][-1]["content"], "rejected": rejected}
        order = ["chosen", "rejected"]
        rng.shuffle(order)
        # A separate opaque ID keeps the chosen-text-derived prepared ID private.
        blind_id = f"P{len(pairs)+1:02d}"
        pairs.append({"id": blind_id, "prompt": row["messages"][:-1],
                      "A": responses[order[0]], "B": responses[order[1]]})
        key[blind_id] = {"A": order[0], "B": order[1], "validation_id": identifier}
    return pairs, key


def summarize(scores, key):
    if not key or any({entry["A"], entry["B"]} != {"chosen", "rejected"} for entry in key.values()):
        raise ValueError("Invalid preference key")
    values = {}
    for row in scores:
        identifier, side = row["id"], row["side"]
        if identifier not in key or side not in ("A", "B"):
            raise ValueError("Unknown grading row")
        label = key[identifier][side]
        if (identifier, label) in values:
            raise ValueError("Duplicate grading row")
        if any(str(row[k]) not in ("0", "1", "2") for k in CRITERIA):
            raise ValueError("Grade each criterion 0, 1 or 2")
        values[identifier, label] = {k: int(row[k]) * 50 for k in CRITERIA}
    if set(values) != {(identifier, label) for identifier in key for label in ("chosen", "rejected")}:
        raise ValueError("Complete all grades before scoring")
    totals = {pair: sum(v[k] * round(w * 100) for k, w in CRITERIA.items()) / 100
              for pair, v in values.items()}
    deltas = [totals[i, "chosen"] - totals[i, "rejected"] for i in key]
    wins, ties, losses = (sum(d > 0 for d in deltas), sum(d == 0 for d in deltas),
                          sum(d < 0 for d in deltas))
    means = {label: {k: mean(values[i, label][k] for i in key) for k in CRITERIA}
             for label in ("chosen", "rejected")}
    return {"experiment": "dataset_preference_calibration", "n": len(key),
            "agreement_rate": wins / len(key), "chosen_wins": wins,
            "ties": ties, "rejected_wins": losses,
            "decisive_agreement_rate": wins / (wins + losses) if wins + losses else None,
            "per_criterion": means,
            "per_criterion_delta_points": {k: means["chosen"][k] - means["rejected"][k] for k in CRITERIA},
            "weighted_scores": {label: mean(totals[i, label] for i in key) for label in means},
            "weighted_delta_points": mean(deltas)}


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def generate(source, validation, out):
    pairs, key = select_pairs(source, validation)
    out.mkdir(parents=True, exist_ok=True)
    if any(out.iterdir()):
        raise ValueError("Use an empty grading directory to preserve prior work")
    write_jsonl(out / "blind_pairs.jsonl", pairs)
    (out / "answer_key.json").write_text(json.dumps(key, indent=2), encoding="utf-8")
    with (out / "grades.csv").open("w", encoding="utf-8", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=["id", "side", *CRITERIA])
        writer.writeheader()
        writer.writerows({"id": pair["id"], "side": side} for pair in pairs for side in ("A", "B"))
    manifest = {"dataset": DATASET, "revision": REVISION, "split": "validation",
                "seed": SEED, "count": COUNT,
                "files": {name: digest(out / name) for name in ("blind_pairs.jsonl", "answer_key.json")}}
    (out / "manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")


def score(out):
    manifest = json.loads((out / "manifest.json").read_text(encoding="utf-8"))
    if (manifest["dataset"], manifest["revision"], manifest["split"], manifest["count"]) != (DATASET, REVISION, "validation", COUNT):
        raise ValueError("Unexpected calibration provenance")
    if any(digest(out / name) != manifest["files"][name] for name in ("blind_pairs.jsonl", "answer_key.json")):
        raise ValueError("Blind pairs or key changed since generation")
    key = json.loads((out / "answer_key.json").read_text(encoding="utf-8"))
    if len(key) != COUNT:
        raise ValueError("Incorrect pair count")
    with (out / "grades.csv").open(encoding="utf-8-sig", newline="") as file:
        result = summarize(list(csv.DictReader(file)), key)
    (out / "calibration.json").write_text(json.dumps(result, indent=2), encoding="utf-8")
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=["generate", "score"])
    parser.add_argument("--data-dir", type=Path, default=Path("data/prepared_hf"))
    parser.add_argument("--out", type=Path, default=Path("results/preference-calibration"))
    args = parser.parse_args()
    if args.mode == "generate":
        from huggingface_hub import hf_hub_download
        source = hf_hub_download(repo_id=DATASET, repo_type="dataset", revision=REVISION,
                                 filename="socratic_ai_pedagogy_1680.jsonl", local_files_only=True)
        generate(read_jsonl(source), read_jsonl(args.data_dir / "validation.jsonl"), args.out)
        print(f"Prepared {COUNT} validation pairs for blind grading in {args.out}")
    else:
        print(json.dumps(score(args.out), indent=2))


if __name__ == "__main__":
    main()
