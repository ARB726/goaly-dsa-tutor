import unittest
from types import SimpleNamespace
from pathlib import Path
from src.prepare_dataset import clean_rows,split_rows,read_jsonl
from src.experiment import encode_chat,chunks
from src.evaluate import blind_pairs,aggregate

class PipelineTests(unittest.TestCase):
    def test_split_disjoint(self):
        rows=clean_rows(read_jsonl(Path("data/smoke.jsonl")))
        parts=split_rows(rows)
        self.assertEqual(sum(map(len,parts.values())),len(rows))
        groups=[{r["group"] for r in v} for v in parts.values()]
        self.assertFalse(groups[0]&groups[1] or groups[0]&groups[2] or groups[1]&groups[2])
        self.assertEqual(parts,split_rows(rows))
    def test_mask(self):
        class Fake:
            def apply_chat_template(self,messages,**kwargs):
                return [1,2] if kwargs["add_generation_prompt"] else [1,2,3,4]
        self.assertEqual(encode_chat(Fake(),[{},{}]),([1,2,3,4],[0,0,1,1]))
    def test_batches(self):
        rows=[SimpleNamespace(tokens=[1]*n) for n in [2,3,4]]
        self.assertEqual([len(x) for x in chunks(rows,4,5)],[2,1])
    def test_score(self):
        row={"id":"1","prompt":[],"reference":"r","response":"out"}
        pairs,key=blind_pairs([row],[row])
        scores=[dict(id="1",side=s,correctness=2,misconception=2,hint=2,no_leakage=2) for s in ("A","B")]
        self.assertEqual(aggregate(scores,key)["baseline_score"],100)
        self.assertEqual(aggregate(scores,key)["delta_points"],0)
    def test_incomplete_scores(self):
        with self.assertRaises(ValueError):
            aggregate([],{"1":{"A":"baseline","B":"finetuned"}})
if __name__=="__main__":
    unittest.main()
