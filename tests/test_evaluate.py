import unittest
from src.evaluate import aggregate, response_metrics, blind_pairs

class EvaluationTests(unittest.TestCase):
    def test_paired_metrics(self):
        key = {str(i): {"A":"baseline", "B":"finetuned"} for i in range(3)}
        scores = []
        for i, (a,b) in enumerate([(0,2),(1,1),(2,0)]):
            for side, value in (("A",a),("B",b)):
                scores.append(dict(id=str(i),side=side,correctness=value,misconception=value,hint=value,no_leakage=value))
        result = aggregate(scores,key)
        self.assertEqual(result["baseline_score"],50)
        self.assertEqual(result["finetuned_score"],50)
        self.assertEqual(result["per_criterion"]["baseline"]["hint"],50)
        self.assertEqual((result["finetuned_wins"],result["ties"],result["finetuned_losses"]),(1,1,1))
        self.assertEqual([r["delta"] for r in result["paired"]],[100,0,-100])

    def test_generation_metrics(self):
        rows = [{"response":"hint","generated_tokens":2,"finish_reason":"stop"},
                {"response":"hint","generated_tokens":4,"finish_reason":"length"}]
        metrics = response_metrics(rows)
        self.assertEqual(metrics["mean_tokens"],3)
        self.assertEqual(metrics["total_tokens"],6)
        self.assertEqual(metrics["truncation_rate"],.5)

    def test_invalid_generation(self):
        with self.assertRaises(ValueError):
            response_metrics([{"response":"hint","generated_tokens":0,"finish_reason":"stop"}])

    def test_reference_mismatch(self):
        row = {"id":"1","prompt":[],"response":"hint","reference":"a"}
        with self.assertRaises(ValueError):
            blind_pairs([row],[dict(row,reference="b")])
    def test_cli_rejects_matching_partial_results(self):
        import tempfile
        from pathlib import Path
        from unittest.mock import patch
        from src.evaluate import main
        from src.prepare_dataset import write_jsonl
        with tempfile.TemporaryDirectory() as d:
            path = Path(d)
            rows = [{"id":str(i),"group":str(i),"messages":[{"content":"q"},{"content":"r"}]} for i in range(2)]
            write_jsonl(path/"validation.jsonl",rows)
            result = {"id":"0","group":"0","prompt":rows[0]["messages"][:-1],"reference":"r",
                      "response":"hint","generated_tokens":2,"finish_reason":"stop"}
            for name in ("baseline","finetuned"):
                write_jsonl(path/f"{name}.jsonl",[result])
            with patch("sys.argv",["evaluate","blind","--results",d,"--data-dir",d,"--split","validation"]):
                with self.assertRaisesRegex(ValueError,"Incomplete evaluation split"):
                    main()
            self.assertFalse((path/"blind_pairs.jsonl").exists())
