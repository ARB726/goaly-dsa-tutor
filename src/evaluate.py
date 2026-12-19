"""Blind side-by-side human evaluation, then aggregate a weighted score."""
import argparse, csv, json, random
from pathlib import Path
from statistics import mean
from src.prepare_dataset import read_jsonl, write_jsonl
CRITERIA={"correctness":.3,"misconception":.3,"hint":.2,"no_leakage":.2}
def blind_pairs(base, tuned, seed=42):
    a,b=({r["id"]:r for r in rows} for rows in (base,tuned))
    if len(a)!=len(base) or len(b)!=len(tuned) or set(a)!=set(b) or not a:
        raise ValueError("Expected same nonempty set of unique test IDs")
    rng=random.Random(seed)
    pairs, key=[],{}
    for id_ in sorted(a):
        if a[id_]["prompt"]!=b[id_]["prompt"]:
            raise ValueError("Prompt mismatch")
        order=["baseline","finetuned"]
        rng.shuffle(order)
        responses={"baseline":a[id_]["response"],"finetuned":b[id_]["response"]}
        key[id_]=dict(zip(["A","B"],order))
        pairs.append({"id":id_,"prompt":a[id_]["prompt"],"reference":a[id_]["reference"],"A":responses[order[0]],"B":responses[order[1]]})
    return pairs,key

def aggregate(scores,key):
    totals={"baseline":[],"finetuned":[]}
    seen=set()
    for row in scores:
        id_, side=row["id"],row["side"]
        if (id_,side) in seen or id_ not in key or side not in ("A","B"):
            raise ValueError("Duplicate or invalid evaluation row")
        seen.add((id_,side))
        values={k:int(row[k]) for k in CRITERIA}
        if any(not 0<=v<=2 for v in values.values()):
            raise ValueError("Score each dimension 0, 1 or 2")
        totals[key[id_][side]].append(sum(values[k]*w*50 for k,w in CRITERIA.items()))
    if seen!={(id_,s) for id_ in key for s in ("A","B")}:
        raise ValueError("Score all pairs before unblinding")
    return {"n":len(key),"baseline_score":mean(totals["baseline"]),"finetuned_score":mean(totals["finetuned"]),"delta_points":mean(totals["finetuned"])-mean(totals["baseline"])}

def main():
    p=argparse.ArgumentParser()
    p.add_argument("mode",choices=["blind","score"])
    p.add_argument("--results",type=Path,default=Path("results"))
    args=p.parse_args()
    d=args.results
    if args.mode=="blind":
        pairs,key=blind_pairs(read_jsonl(d/"baseline.jsonl"),read_jsonl(d/"finetuned.jsonl"))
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
        (d/"comparison.json").write_text(json.dumps(result,indent=2))
        print(result)

if __name__=="__main__":
    main()
