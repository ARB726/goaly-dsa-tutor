import tempfile
import unittest
from pathlib import Path
from src.plot_results import line_chart
from src.prepare_hf import prepare

class ArtifactTests(unittest.TestCase):
    def test_graph(self):
        with tempfile.TemporaryDirectory() as d:
            path = Path(d) / "chart.svg"
            line_chart([(1,3.0),(2,1.0)],"Loss","Step","Loss",path)
            self.assertIn("3.000000",path.read_text())
            with self.assertRaises(ValueError):
                line_chart([(1,float("nan"))],"Loss","Step","Loss",path)

    def test_hf_preparation(self):
        rows = [{"topic":"Classical Search & Planning","concept":str(i),
                 "student_code":str(i),"student_query":"why","chosen":"hint"} for i in range(3)]
        parts = prepare(rows)
        self.assertEqual(sum(map(len,parts.values())),3)
        self.assertEqual(parts,prepare(rows))
