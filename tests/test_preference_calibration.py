import tempfile
import unittest
from pathlib import Path
from src.evaluate import CRITERIA
from src.prepare_hf import prepare
from src.preference_calibration import generate, score, select_pairs, summarize


def fixture():
    return [{"topic": "Classical Search & Planning", "concept": f"concept {i}",
             "student_code": f"code {i}", "student_query": "why?",
             "chosen": f"preferred {i}", "rejected": f"dispreferred {i}"}
            for i in range(160)]


class CalibrationTests(unittest.TestCase):
    def test_validation_only_reproducible(self):
        raw = fixture()
        splits = prepare(raw)
        pairs, key = select_pairs(raw, splits["validation"])
        self.assertEqual((pairs, key), select_pairs(raw, splits["validation"]))
        self.assertEqual(len(pairs), 15)
        self.assertEqual(len({entry["validation_id"] for entry in key.values()}), 15)
        self.assertLessEqual({entry["validation_id"] for entry in key.values()},
                             {row["id"] for row in splits["validation"]})
        self.assertTrue(all("reference" not in row and "chosen" not in row for row in pairs))
        self.assertEqual({entry["A"] for entry in key.values()}, {"chosen", "rejected"})

    def test_reject_wrong_split(self):
        raw = fixture()
        with self.assertRaisesRegex(ValueError, "validation"):
            select_pairs(raw, prepare(raw)["train"])

    def test_agreement_and_ties(self):
        key = {"a": {"A":"chosen","B":"rejected"},
               "b": {"A":"rejected","B":"chosen"},
               "c": {"A":"chosen","B":"rejected"}}
        scores = []
        for identifier, a, b in [("a",2,0),("b",2,0),("c",1,1)]:
            for side, value in (("A",a),("B",b)):
                scores.append({"id":identifier,"side":side,**dict.fromkeys(CRITERIA,value)})
        result = summarize(scores,key)
        self.assertEqual(result["agreement_rate"],1/3)
        self.assertEqual(result["decisive_agreement_rate"],.5)
        self.assertEqual((result["chosen_wins"],result["ties"],result["rejected_wins"]),(1,1,1))
        self.assertEqual(result["per_criterion_delta_points"],dict.fromkeys(CRITERIA,0))
        with self.assertRaises(ValueError):
            summarize(scores[:-1],key)
        with self.assertRaises(ValueError):
            summarize(scores+[scores[0]],key)

    def test_blank_grades_and_tamper_rejected(self):
        raw = fixture()
        with tempfile.TemporaryDirectory() as directory:
            out = Path(directory)
            generate(raw, prepare(raw)["validation"], out)
            with self.assertRaises(ValueError):
                score(out)
            self.assertFalse((out/"calibration.json").exists())
            with self.assertRaises(ValueError):
                generate(raw, prepare(raw)["validation"], out)
            (out/"answer_key.json").write_text("{}")
            with self.assertRaisesRegex(ValueError, "changed"):
                score(out)

    def test_completed_fixture_round(self):
        import csv
        import json
        raw = fixture()
        with tempfile.TemporaryDirectory() as directory:
            out = Path(directory)
            generate(raw, prepare(raw)["validation"], out)
            key = json.loads((out/"answer_key.json").read_text())
            with (out/"grades.csv").open("w", newline="") as file:
                writer = csv.DictWriter(file, fieldnames=["id","side",*CRITERIA])
                writer.writeheader()
                for identifier, entry in key.items():
                    for side in ("A","B"):
                        value = 2 if entry[side] == "chosen" else 0
                        writer.writerow({"id":identifier,"side":side,**dict.fromkeys(CRITERIA,value)})
            result = score(out)
            self.assertEqual(result["agreement_rate"],1)
            self.assertEqual(result["weighted_delta_points"],100)
            self.assertEqual(result["n"],15)
            self.assertTrue((out/"calibration.json").exists())

    def test_calibration_charts(self):
        from src.plot_results import calibration_charts
        key = {"a": {"A":"chosen","B":"rejected"}}
        scores = [{"id":"a","side":side,**dict.fromkeys(CRITERIA,value)}
                  for side,value in (("A",2),("B",0))]
        result = summarize(scores,key)
        with tempfile.TemporaryDirectory() as directory:
            out = Path(directory)
            calibration_charts(result,out)
            self.assertIn("100.00",(out/"preference_scores.svg").read_text())
            self.assertIn("Chosen wins: 1",(out/"preference_agreement.svg").read_text())
            with self.assertRaises(ValueError):
                calibration_charts(dict(result,chosen_wins=2),out)
