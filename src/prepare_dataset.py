"""Build reproducible splits by problem, keeping similar attempts together."""
import argparse, hashlib, json, random, re
from pathlib import Path

SYSTEM = "You are a Socratic Python coding tutor. Identify misconceptions and offer a concise guiding question or hint. Do not provide complete solutions."

def normalize(text):
    return " ".join(text.casefold().split())

def problem_group(user):
    match = re.search(r"(?im)^\s*Problem:\s*(.+)$", user)
    if not match:
        raise ValueError("Missing problem title; refusing a potentially unsafe random row split")
    return normalize(match.group(1))

def clean_rows(rows):
    output, seen = [], set()
    for row in rows:
        messages = row.get("messages")
        if not isinstance(messages, list) or [m.get("role") for m in messages] != ["system", "user", "assistant"]:
            raise ValueError("Expected system/user/assistant conversation")
        user, answer = (messages[i]["content"].strip() for i in (1, 2))
        if not user or not answer:
            raise ValueError("Empty prompt or target")
        group = normalize(row.get("group") or problem_group(user))
        id_ = hashlib.sha256((normalize(user)+"\n"+normalize(answer)).encode()).hexdigest()[:16]
        if id_ not in seen:
            seen.add(id_)
            output.append({"id":id_, "group":group, "messages":[{"role":"system","content":SYSTEM},{"role":"user","content":user},{"role":"assistant","content":answer}]})
    return output

def split_rows(rows, seed=42):
    groups = sorted({r["group"] for r in rows})
    if len(groups) < 3:
        raise ValueError("At least three problem groups are required")
    random.Random(seed).shuffle(groups)
    n_eval = max(1, round(len(groups)*.1))
    assignments = {g: ("test" if i<n_eval else "validation" if i<2*n_eval else "train") for i,g in enumerate(groups)}
    return {s:[r for r in rows if assignments[r["group"]]==s] for s in ("train","validation","test")}

def audit_splits(splits):
    owners = {}
    for split, rows in splits.items():
        if not rows:
            raise ValueError(f"Empty split: {split}")
        identifiers = set()
        for row in rows:
            if row["id"] in identifiers:
                raise ValueError("Duplicate ID within split")
            identifiers.add(row["id"])
            for kind, value in (("id", row["id"]), ("group", normalize(row["group"])),
                                ("prompt", normalize(row["messages"][1]["content"]))):
                previous = owners.setdefault((kind, value), split)
                if previous != split:
                    raise ValueError(f"Cross-split {kind} leakage: {previous}/{split}")


def write_jsonl(path, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text("".join(json.dumps(r, ensure_ascii=False)+"\n" for r in rows), encoding="utf-8")
    temporary.replace(path)

def read_jsonl(path):
    return [json.loads(line) for line in Path(path).read_text(encoding="utf-8").splitlines() if line.strip()]

def main():
    parser=argparse.ArgumentParser()
    parser.add_argument("--source", choices=["smoke","pact"], default="smoke")
    parser.add_argument("--rights-reviewed", action="store_true", help="Confirm upstream data permissions have been reviewed")
    parser.add_argument("--out", type=Path, default=Path("data/prepared"))
    args=parser.parse_args()
    if args.source=="pact":
        if not args.rights_reviewed:
            parser.error("Review the underlying problem data rights before enabling PACT")
        from datasets import load_dataset
        rows=load_dataset("AndreiSobo/PACT-Socratic-Coding-Tutor",split="train")
    else:
        rows=read_jsonl("data/smoke.jsonl")
    splits=split_rows(clean_rows(rows))
    audit_splits(splits)
    for name, data in splits.items():
        write_jsonl(args.out/f"{name}.jsonl", data)
        print(name, len(data), "examples;", len({r['group'] for r in data}), "groups")

if __name__=="__main__":
    main()
