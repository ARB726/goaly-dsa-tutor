"""Blind side-by-side human evaluation, then aggregate a weighted score."""
import argparse, csv, json, random
from pathlib import Path
from statistics import mean
from src.prepare_dataset import read_jsonl, write_jsonl
from src.reliability import validate_outputs
CRITERIA={"correctness":.3,"misconception":.3,"hint":.2,"no_leakage":.2}
def blind_pairs(base, tuned, seed=42):
    a,b=({r["id"]:r for r in rows} for rows in (base,tuned))
    if len(a)!=len(base) or len(b)!=len(tuned) or set(a)!=set(b) or not a:
        raise ValueError("Expected same nonempty set of unique test IDs")
    rng=random.Random(seed)
    pairs, key=[],{}
    for id_ in sorted(a):
        if any(a[id_][field] != b[id_][field] for field in ("prompt", "reference")):
            raise ValueError("Prompt mismatch")
        order=["baseline","finetuned"]
        rng.shuffle(order)
        responses={"baseline":a[id_]["response"],"finetuned":b[id_]["response"]}
        key[id_]=dict(zip(["A","B"],order))
        pairs.append({"id":id_,"prompt":a[id_]["prompt"],"reference":a[id_]["reference"],"A":responses[order[0]],"B":responses[order[1]]})
    return pairs,key

def aggregate(scores, key):
    if not key or any(set(mapping) != {"A", "B"} or set(mapping.values()) != {"baseline", "finetuned"} for mapping in key.values()):
        raise ValueError("Invalid blind key")
    totals = {"baseline": {}, "finetuned": {}}
    criteria = {model: {criterion: [] for criterion in CRITERIA} for model in totals}
    seen = set()
    for row in scores:
        id_, side = row["id"], row["side"]
        if (id_, side) in seen or id_ not in key or side not in ("A", "B"):
            raise ValueError("Duplicate or invalid evaluation row")
        seen.add((id_, side))
        if any(str(row[k]) not in ("0", "1", "2") for k in CRITERIA):
            raise ValueError("Score each dimension 0, 1 or 2")
        values = {k: int(row[k]) for k in CRITERIA}
        model = key[id_][side]
        totals[model][id_] = sum(values[k] * round(weight * 100) for k, weight in CRITERIA.items()) / 2
        for criterion, value in values.items():
            criteria[model][criterion].append(value * 50)
    if seen != {(id_, side) for id_ in key for side in ("A", "B")}:
        raise ValueError("Score all pairs before unblinding")
    deltas = {id_: totals["finetuned"][id_] - totals["baseline"][id_] for id_ in sorted(key)}
    return {
        "n": len(key),
        "baseline_score": mean(totals["baseline"].values()),
        "finetuned_score": mean(totals["finetuned"].values()),
        "delta_points": mean(deltas.values()),
        "per_criterion": {model: {k: mean(values) for k, values in data.items()} for model, data in criteria.items()},
        "paired": [{"id": id_, "baseline": totals["baseline"][id_],
                    "finetuned": totals["finetuned"][id_], "delta": delta} for id_, delta in deltas.items()],
        "finetuned_wins": sum(delta > 0 for delta in deltas.values()),
        "ties": sum(delta == 0 for delta in deltas.values()),
        "finetuned_losses": sum(delta < 0 for delta in deltas.values()),
    }


def response_metrics(rows):
    if not rows:
        raise ValueError("No responses")
    counts = [row["generated_tokens"] for row in rows]
    reasons = [row["finish_reason"] for row in rows]
    if any(type(n) is not int or n <= 0 for n in counts) or any(reason not in ("stop", "length") for reason in reasons):
        raise ValueError("Invalid generation metadata")
    if any(not isinstance(row["response"], str) or not row["response"].strip() for row in rows):
        raise ValueError("Empty response")
    return {"total_tokens": sum(counts), "mean_tokens": mean(counts),
            "min_tokens": min(counts), "max_tokens": max(counts),
            "truncated_count": reasons.count("length"),
            "truncation_rate": reasons.count("length") / len(rows)}


def main():
    p=argparse.ArgumentParser()
    p.add_argument("mode",choices=["blind","score"])
    p.add_argument("--results",type=Path,default=Path("results"))
    p.add_argument("--data-dir", type=Path, default=Path("data/prepared"))
    p.add_argument("--split", choices=["validation", "test"], default="test")
    args=p.parse_args()
    d=args.results
    expected = read_jsonl(args.data_dir / f"{args.split}.jsonl")
    base, tuned = read_jsonl(d/"baseline.jsonl"), read_jsonl(d/"finetuned.jsonl")
    for rows in (base, tuned):
        if len(rows) != len(expected) or not expected:
            raise ValueError("Incomplete evaluation split")
        response_metrics(rows)
        validate_outputs(rows, expected, max_tokens=max(r["generated_tokens"] for r in rows))
    if args.mode=="blind":
        if any((d / name).exists() for name in ("blind_pairs.jsonl", "blind_key.json", "scores.csv")):
            raise ValueError("Existing blind evaluation; preserve it or use a fresh results directory")
        pairs,key=blind_pairs(base,tuned)
        write_jsonl(d/"blind_pairs.jsonl",pairs)
        (d/"blind_key.json").write_text(json.dumps(key,indent=2))
        with (d/"scores.csv").open("w",newline="") as f:
            w=csv.DictWriter(f,fieldnames=["id","side",*CRITERIA])
            w.writeheader()
            w.writerows({"id":r["id"],"side":side} for r in pairs for side in ("A","B"))
        print("Review blind_pairs.jsonl and score both responses in scores.csv. Do not open blind_key.json until finished.")
    else:
        with (d/"scores.csv").open(newline="") as f:
            result=aggregate(list(csv.DictReader(f)),json.loads((d/"blind_key.json").read_text()))
        pairs, key = blind_pairs(base, tuned)
        if pairs != read_jsonl(d/"blind_pairs.jsonl") or key != json.loads((d/"blind_key.json").read_text()):
            raise ValueError("Responses or blind key changed after grading")
        result["generation"] = {"baseline": response_metrics(base), "finetuned": response_metrics(tuned)}
        (d/"comparison.json").write_text(json.dumps(result,indent=2))
        print(result)

if __name__=="__main__":
    main()
