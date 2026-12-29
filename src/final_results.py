"""Audit completed local experiments and publish only aggregate numeric artifacts.

No network or GPU calls. Original grading and response files are never overwritten.
"""
import csv
import json
import io
from fractions import Fraction
from pathlib import Path

from src.evaluate import CRITERIA, aggregate, blind_pairs, response_metrics
from src.prepare_dataset import audit_splits, read_jsonl
from src.reliability import validate_outputs


def independent_scores(scores, key):
    """Separate exact-rational implementation of the published 30/30/20/20 rubric."""
    weights = dict(zip(CRITERIA, (30, 30, 20, 20)))
    totals = {model: {} for model in ('baseline', 'finetuned')}
    for row in scores:
        totals[key[row['id']][row['side']]][row['id']] = sum(
            Fraction(int(row[k]) * w, 2) for k, w in weights.items())
    return totals


def adapt_validation(directory, baseline, finetuned):
    source_key = json.loads((directory / 'answer_key.json').read_text())
    with (directory / 'grades.csv').open(newline='') as file:
        grades = list(csv.DictReader(file))
    original = {p['id']: p for p in read_jsonl(directory / 'blind_pairs.jsonl')}
    responses = {model: {r['id']: r for r in rows}
                 for model, rows in (('baseline', baseline), ('finetuned', finetuned))}
    pairs, key = blind_pairs(baseline, finetuned)
    assert set(source_key) == set(original)
    assert len({entry['original_id'] for entry in source_key.values()}) == len(key)
    assert {entry['original_id'] for entry in source_key.values()} == set(key)
    for opaque, entry in source_key.items():
        identifier = entry['original_id']
        assert {entry['A'], entry['B']} == {'baseline', 'finetuned'}
        for side in ('A', 'B'):
            response = responses[entry[side]][identifier]
            assert original[opaque][side] == response['response']
            assert original[opaque]['prompt'] == response['prompt']
    converted = []
    for row in grades:
        entry = source_key[row['id']]
        identifier, model = entry['original_id'], entry[row['side']]
        side = next(s for s in ('A', 'B') if key[identifier][s] == model)
        converted.append(dict(row, id=identifier, side=side))
    # The official aggregator checks completeness, uniqueness and grade ranges.
    aggregate(converted, key)
    before = {(source_key[r['id']]['original_id'], source_key[r['id']][r['side']]):
              tuple(r[k] for k in CRITERIA) for r in grades}
    after = {(r['id'], key[r['id']][r['side']]): tuple(r[k] for k in CRITERIA)
             for r in converted}
    assert before == after
    out = directory / 'official'
    out.mkdir(exist_ok=True)
    payloads = {'baseline.jsonl': ''.join(json.dumps(r) + '\n' for r in baseline),
                'finetuned.jsonl': ''.join(json.dumps(r) + '\n' for r in finetuned),
                'blind_pairs.jsonl': ''.join(json.dumps(p) + '\n' for p in pairs),
                'blind_key.json': json.dumps(key, indent=2)}
    buffer = io.StringIO(newline='')
    writer = csv.DictWriter(buffer, fieldnames=['id', 'side', *CRITERIA])
    writer.writeheader()
    writer.writerows(converted)
    payloads['scores.csv'] = buffer.getvalue()
    for name, text in payloads.items():
        path = out / name
        if path.exists():
            assert path.read_text(encoding='utf-8') == text.replace('\r\n', '\n'), 'Existing adaptation differs'
        else:
            path.write_text(text, encoding='utf-8', newline='')
    return converted, key


def audit(root=Path('.')):
    if not __debug__:
        raise RuntimeError('Run the audit without Python optimization; assertions are required')
    parts = {s: read_jsonl(root / 'data/prepared_hf' / f'{s}.jsonl')
             for s in ('train', 'validation', 'test')}
    audit_splits(parts)
    assert [len(parts[s]) for s in parts] == [285, 29, 33]
    training = read_jsonl(root / 'results/hf/train.jsonl')
    assert [r['step'] for r in training] == list(range(1, 145))
    assert sum(r['num_tokens'] for r in training) == 217234
    assert round(training[0]['loss'], 6) == 2.239326
    assert round(training[-1]['loss'], 6) == 1.113878
    published = {'experiment': 'expanded_model_evaluation',
                 'split_counts': {s: len(v) for s, v in parts.items()},
                 'training': {'steps': len(training), 'input_tokens': sum(r['num_tokens'] for r in training),
                              'first_loss': training[0]['loss'], 'last_loss': training[-1]['loss']},
                 'evaluation': {}}
    for split in ('validation', 'test'):
        directory = root / 'results' / f'hf_{split}'
        baseline, finetuned = [read_jsonl(directory / f'{m}.jsonl') for m in ('baseline', 'finetuned')]
        for rows in (baseline, finetuned):
            assert len(rows) == len(parts[split])
            validate_outputs(rows, parts[split], 384)
        if split == 'validation':
            scores, key = adapt_validation(directory, baseline, finetuned)
        else:
            with (directory / 'scores.csv').open(newline='') as file:
                scores = list(csv.DictReader(file))
            key = json.loads((directory / 'blind_key.json').read_text())
            pairs, regenerated_key = blind_pairs(baseline, finetuned)
            assert key == regenerated_key
            assert pairs == read_jsonl(directory / 'blind_pairs.jsonl')
        result = aggregate(scores, key)
        exact = independent_scores(scores, key)
        for model in exact:
            assert abs(float(sum(exact[model].values()) / len(key)) - result[f'{model}_score']) < 1e-10
            assert all(float(exact[model][p['id']]) == p[model] for p in result['paired'])
            for criterion in CRITERIA:
                values = [int(r[criterion]) * 50 for r in scores if key[r['id']][r['side']] == model]
                assert abs(sum(values) / len(values) - result['per_criterion'][model][criterion]) < 1e-10
        result['generation'] = {m: response_metrics(rows) for m, rows in (('baseline', baseline), ('finetuned', finetuned))}
        differences = [exact['finetuned'][i] - exact['baseline'][i] for i in key]
        assert [sum(d > 0 for d in differences), sum(d == 0 for d in differences), sum(d < 0 for d in differences)] == [result[k] for k in ('finetuned_wins', 'ties', 'finetuned_losses')]
        for model, rows in (('baseline', baseline), ('finetuned', finetuned)):
            counts = [r['generated_tokens'] for r in rows]
            truncated = sum(r['finish_reason'] == 'length' for r in rows)
            assert result['generation'][model] == {
                'total_tokens': sum(counts), 'mean_tokens': sum(counts) / len(rows),
                'min_tokens': min(counts), 'max_tokens': max(counts),
                'truncated_count': truncated, 'truncation_rate': truncated / len(rows)}
        if split == 'test':
            assert result == json.loads((directory / 'comparison.json').read_text())
            assert [result[k] for k in ('finetuned_wins', 'ties', 'finetuned_losses')] == [22, 6, 5]
            assert [result['generation'][m]['total_tokens'] for m in exact] == [6815, 3749]
            assert [result['generation'][m]['truncated_count'] for m in exact] == [4, 0]
        expected = (57.93, 80.52) if split == 'validation' else (62.88, 85.61)
        assert tuple(round(result[f'{m}_score'], 2) for m in exact) == expected
        published['evaluation'][split] = {k: v for k, v in result.items() if k != 'paired'}
    # Numeric training series are aggregate optimization telemetry, never prompts or responses.
    published['training']['series'] = [{k: r[k] for k in ('step', 'loss', 'grad_norm', 'num_tokens')} for r in training]
    pilot = read_jsonl(root / 'results/train.jsonl')
    assert len(pilot) == 6 and round(pilot[0]['loss'], 6) == 3.312910 and round(pilot[-1]['loss'], 6) == 1.074668
    from src.preference_calibration import summarize
    directory = root / 'results/preference-calibration'
    with (directory / 'grades.csv').open(newline='') as file:
        calibration = summarize(list(csv.DictReader(file)), json.loads((directory / 'answer_key.json').read_text()))
    prior = json.loads((root / 'docs/preference-calibration-results.json').read_text())
    assert all(prior[k] == value for k, value in calibration.items())
    return published


def main():
    result = audit()
    Path('docs/experimental-results.json').write_text(json.dumps(result, indent=2) + '\n')
    from src.plot_results import experimental_charts
    experimental_charts(result, Path('docs/graphs'))
    print('Verified completed training, split isolation, unchanged validation grades, and both evaluations.')


if __name__ == '__main__':
    main()
