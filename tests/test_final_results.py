"""Offline regression checks for grade preservation and public artifact consistency."""
import json
import tempfile
import unittest
import xml.etree.ElementTree as ET
from pathlib import Path

from src.final_results import adapt_validation, independent_scores
from src.prepare_dataset import write_jsonl
from src.plot_results import experimental_charts


class FinalResultsTests(unittest.TestCase):
    def test_validation_conversion_preserves_model_grades(self):
        baseline = [{'id': 'source', 'prompt': ['question'], 'reference': 'hint', 'response': 'base'}]
        tuned = [dict(baseline[0], response='tuned')]
        with tempfile.TemporaryDirectory() as tmp:
            directory = Path(tmp)
            key = {'V01': {'original_id': 'source', 'A': 'finetuned', 'B': 'baseline'}}
            (directory / 'answer_key.json').write_text(json.dumps(key))
            write_jsonl(directory / 'blind_pairs.jsonl', [{'id': 'V01', 'prompt': ['question'], 'A': 'tuned', 'B': 'base'}])
            grades = 'id,side,correctness,misconception,hint,no_leakage\nV01,A,2,1,2,2\nV01,B,0,1,0,2\n'
            (directory / 'grades.csv').write_text(grades)
            scores, converted_key = adapt_validation(directory, baseline, tuned)
            values = independent_scores(scores, converted_key)
            self.assertEqual(values['finetuned']['source'], 85)
            self.assertEqual(values['baseline']['source'], 35)
            self.assertEqual((directory / 'grades.csv').read_text(), grades)
            self.assertEqual(adapt_validation(directory, baseline, tuned), (scores, converted_key))
            write_jsonl(directory / 'blind_pairs.jsonl', [{'id': 'V01', 'prompt': ['question'], 'A': 'changed', 'B': 'base'}])
            with self.assertRaises(AssertionError):
                adapt_validation(directory, baseline, tuned)

    def test_published_aggregates_and_figures(self):
        result = json.loads(Path('docs/experimental-results.json').read_text())
        training = result['training']
        self.assertEqual(len(training['series']), training['steps'])
        self.assertEqual(sum(row['num_tokens'] for row in training['series']), training['input_tokens'])
        for split, data in result['evaluation'].items():
            self.assertEqual(data['n'], result['split_counts'][split])
            self.assertEqual(sum(data[k] for k in ('finetuned_wins', 'ties', 'finetuned_losses')), data['n'])
            for model in ('baseline', 'finetuned'):
                criteria = data['per_criterion'][model]
                weighted = (3*criteria['correctness'] + 3*criteria['misconception'] + 2*criteria['hint'] + 2*criteria['no_leakage'])/10
                self.assertAlmostEqual(weighted, data[f'{model}_score'])
                generation = data['generation'][model]
                self.assertAlmostEqual(generation['mean_tokens'] * data['n'], generation['total_tokens'])
                self.assertAlmostEqual(generation['truncation_rate'] * data['n'], generation['truncated_count'])
        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp)
            experimental_charts(result, out)
            self.assertEqual(len(list(out.glob('*.svg'))), 8)
            for figure in out.glob('*.svg'):
                ET.parse(figure)
                self.assertEqual(figure.read_bytes(), (Path('docs/graphs') / figure.name).read_bytes())
