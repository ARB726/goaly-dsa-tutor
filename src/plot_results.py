"""Generate standalone SVG graphs from recorded training or comparison data."""
import argparse
import json
import math
from pathlib import Path
from xml.sax.saxutils import escape
from src.prepare_dataset import read_jsonl


def line_chart(points, title, x_label, y_label, output):
    if not points or any(not math.isfinite(x) or not math.isfinite(y) for x, y in points):
        raise ValueError("Expected finite, nonempty chart data")
    if any(b[0] <= a[0] for a, b in zip(points, points[1:])):
        raise ValueError("Chart steps must increase")
    width, height = 720, 420
    left, right, top, bottom = 80, 680, 65, 340
    xmin, xmax = points[0][0], max(points[-1][0], points[0][0] + 1)
    ymax = max(1, max(y for _, y in points) * 1.12)
    ymin = min(0, min(y for _, y in points))
    x = lambda value: left + (value - xmin) / (xmax - xmin) * (right - left)
    y = lambda value: bottom - (value - ymin) / (ymax - ymin) * (bottom - top)
    parts = [f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}" viewBox="0 0 {width} {height}">',
             '<rect width="100%" height="100%" fill="white"/>',
             '<g font-family="Arial,sans-serif" fill="#17263b" font-size="13">',
             f'<text x="{left}" y="35" font-size="23" font-weight="bold">{escape(title)}</text>']
    for i in range(6):
        tick = ymin + (ymax - ymin) * i / 5
        py = y(tick)
        parts.append(f'<path d="M{left} {py}H{right}" stroke="#dbe3ec"/><text x="{left-10}" y="{py+4}" text-anchor="end">{tick:.2f}</text>')
    ticks = points if len(points) <= 10 else [points[i] for i in sorted({0, len(points)-1, *(round(j*(len(points)-1)/6) for j in range(1, 6))})]
    for step, _ in ticks:
        parts.append(f'<text x="{x(step)}" y="{bottom+24}" text-anchor="middle">{step:g}</text>')
    parts.append(f'<text x="380" y="390" text-anchor="middle">{escape(x_label)}</text>')
    parts.append(f'<text transform="translate(21 205) rotate(-90)" text-anchor="middle">{escape(y_label)}</text>')
    parts.append('<polyline fill="none" stroke="#176e7e" stroke-width="3" points="' + " ".join(f"{x(a)},{y(b)}" for a,b in points) + '"/>')
    for step, value in (points if len(points) <= 10 else [points[0], points[-1]]):
        parts.append(f'<circle cx="{x(step)}" cy="{y(value)}" r="5" fill="#176e7e"><title>{step}: {value:.6f}</title></circle>')
    parts.append('</g></svg>')
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text("\n".join(parts), encoding="utf-8")


def calibration_charts(result, out):
    if result["experiment"] != "dataset_preference_calibration":
        raise ValueError("Expected dataset preference calibration results")
    from src.evaluate import CRITERIA
    names = {"correctness": "Correctness", "misconception": "Misconception",
             "hint": "Hint", "no_leakage": "No leakage"}
    rows = [("Weighted score", result["weighted_scores"]["chosen"],
             result["weighted_scores"]["rejected"])]
    rows += [(names[k], result["per_criterion"]["chosen"][k],
              result["per_criterion"]["rejected"][k]) for k in CRITERIA]
    if any(not math.isfinite(v) or not 0 <= v <= 100 for _, a, b in rows for v in (a, b)):
        raise ValueError("Invalid calibration scores")
    n = result["n"]
    counts = [result[k] for k in ("chosen_wins", "ties", "rejected_wins")]
    if n <= 0 or any(type(v) is not int or v < 0 for v in counts) or sum(counts) != n:
        raise ValueError("Invalid calibration counts")
    out.mkdir(parents=True, exist_ok=True)
    parts = ['<svg xmlns="http://www.w3.org/2000/svg" width="820" height="490" viewBox="0 0 820 490">',
             '<rect width="100%" height="100%" fill="white"/>',
             '<g font-family="Arial,sans-serif" font-size="14" fill="#17263b">',
             '<text x="28" y="35" font-size="23" font-weight="bold">Dataset preference calibration</text>',
             f'<text x="28" y="59">AI-assisted blind grading | {n} validation pairs | scores out of 100</text>',
             '<rect x="28" y="76" width="14" height="14" fill="#176e7e"/><text x="49" y="88">Chosen</text>',
             '<rect x="145" y="76" width="14" height="14" fill="#b76c35"/><text x="166" y="88">Rejected</text>']
    for tick in range(0, 101, 20):
        px = 175 + tick * 5.6
        parts.append(f'<path d="M{px} 110V440" stroke="#dbe3ec"/><text x="{px}" y="461" text-anchor="middle">{tick}</text>')
    for index, (label, chosen, rejected) in enumerate(rows):
        y = 116 + index * 65
        parts.append(f'<text x="28" y="{y+26}">{escape(label)}</text>')
        for offset, value, color in ((0, chosen, "#176e7e"), (24, rejected, "#b76c35")):
            parts.append(f'<rect x="175" y="{y+offset}" width="{value*5.6}" height="19" rx="2" fill="{color}"/>')
            parts.append(f'<text x="{181+value*5.6}" y="{y+offset+15}">{value:.2f}</text>')
    parts.append("</g></svg>")
    (out / "preference_scores.svg").write_text("\n".join(parts), encoding="utf-8")
    parts = ['<svg xmlns="http://www.w3.org/2000/svg" width="720" height="220" viewBox="0 0 720 220">',
             '<rect width="100%" height="100%" fill="white"/>',
             '<g font-family="Arial,sans-serif" fill="#17263b" font-size="15">',
             '<text x="28" y="35" font-size="23" font-weight="bold">Dataset preference agreement</text>',
             f'<text x="28" y="62">AI-assisted blind grading | {n} validation pairs</text>']
    position = 28
    for count, color in zip(counts, ("#176e7e", "#a7b1bf", "#b76c35")):
        width = 664 * count / n
        parts.append(f'<rect x="{position}" y="86" width="{width}" height="38" fill="{color}"/>')
        position += width
    for index, (label, count, color) in enumerate(zip(("Chosen wins", "Ties", "Rejected wins"), counts,
                                                     ("#176e7e", "#a7b1bf", "#b76c35"))):
        x = 28 + index * 220
        parts.append(f'<rect x="{x}" y="144" width="14" height="14" fill="{color}"/><text x="{x+21}" y="156">{label}: {count}</text>')
    decisive = counts[0] + counts[2]
    decisive_label = f"{counts[0]/decisive:.2%}" if decisive else "undefined"
    parts.append(f'<text x="28" y="196" font-weight="bold">Agreement {counts[0]/n:.2%} | Decisive agreement {decisive_label}</text></g></svg>')
    (out / "preference_agreement.svg").write_text("\n".join(parts), encoding="utf-8")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--training", type=Path, default=Path("results/train.jsonl"))
    parser.add_argument("--comparison", type=Path)
    parser.add_argument("--calibration", type=Path)
    parser.add_argument("--out", type=Path, default=Path("results/graphs"))
    args = parser.parse_args()
    if args.calibration:
        calibration_charts(json.loads(args.calibration.read_text(encoding="utf-8")), args.out)
        return
    rows = read_jsonl(args.training)
    for metric, title in (("loss", "Training loss"), ("grad_norm", "Gradient norm")):
        line_chart([(r["step"], r[metric]) for r in rows], title, "Optimizer step", title, args.out / f"{metric}.svg")
    if args.comparison:
        comparison = json.loads(args.comparison.read_text())
        line_chart([(i, row["delta"]) for i, row in enumerate(comparison["paired"], 1)],
                   "Paired score differences", "Pair index", "Fine-tuned minus baseline (points)",
                   args.out / "paired_delta.svg")


def aggregate_bars(rows, title, subtitle, axis, output, maximum=None):
    """Accessible vector figure with numeric labels and a common zero baseline."""
    maximum = maximum or max(v for _, a, b in rows for v in (a, b)) * 1.15 or 1
    height = 160 + 78 * len(rows)
    parts = [f'<svg xmlns="http://www.w3.org/2000/svg" width="960" height="{height}" viewBox="0 0 960 {height}" role="img" aria-labelledby="title desc">',
             f'<title id="title">{escape(title)}</title><desc id="desc">{escape(subtitle)}</desc>',
             '<rect width="100%" height="100%" fill="white"/>',
             '<g font-family="Arial,sans-serif" fill="#17263b" font-size="14">',
             f'<text x="28" y="32" font-size="23" font-weight="bold">{escape(title)}</text>',
             f'<text x="28" y="57">{escape(subtitle)}</text>',
             '<rect x="28" y="73" width="14" height="14" fill="#b76c35"/><text x="49" y="86">Baseline</text>',
             '<rect x="170" y="73" width="14" height="14" fill="#176e7e"/><text x="191" y="86">Fine-tuned</text>']
    bottom = height - 54
    for i in range(6):
        value = maximum * i / 5
        x = 230 + 620 * i / 5
        parts.append(f'<path d="M{x} 104V{bottom}" stroke="#dbe3ec"/><text x="{x}" y="{bottom+20}" text-anchor="middle">{value:g}</text>')
    for i, (label, baseline, tuned) in enumerate(rows):
        y = 112 + i * 78
        parts.append(f'<text x="28" y="{y+27}">{escape(label)}</text>')
        for offset, value, color in ((0, baseline, '#b76c35'), (27, tuned, '#176e7e')):
            assert math.isfinite(value) and value >= 0
            width = value / maximum * 620
            parts.append(f'<rect x="230" y="{y+offset}" width="{width}" height="21" fill="{color}"/>')
            parts.append(f'<text x="{237+width}" y="{y+offset+16}">{value:.2f}</text>')
    parts.append(f'<text x="540" y="{height-9}" text-anchor="middle">{escape(axis)}</text></g></svg>')
    output.write_text('\n'.join(parts), encoding='utf-8')


def experimental_charts(result, out):
    out.mkdir(parents=True, exist_ok=True)
    series = result['training']['series']
    for metric, title in (('loss', 'Expanded training loss'), ('grad_norm', 'Expanded gradient norm')):
        line_chart([(r['step'], r[metric]) for r in series], title,
                   'Optimizer step (144 completed)', metric.replace('_', ' ').capitalize(), out / f'{metric}.svg')
    evaluations = result['evaluation']
    aggregate_bars([(s.capitalize(), r['baseline_score'], r['finetuned_score']) for s, r in evaluations.items()],
                   'Expanded model evaluation', 'Single AI-assisted grading | validation n=29; held-out test n=33',
                   'Weighted rubric score / 100', out / 'evaluation_scores.svg', 100)
    names = {'correctness': 'Correctness', 'misconception': 'Misconception', 'hint': 'Hint quality', 'no_leakage': 'No solution leakage'}
    for split, r in evaluations.items():
        aggregate_bars([(names[k], r['per_criterion']['baseline'][k], r['per_criterion']['finetuned'][k]) for k in names],
                       f'{split.capitalize()}: per-criterion scores',
                       f'Single AI-assisted grading | n={r["n"]} | grades 0/1/2 scaled to 0–100',
                       'Criterion score / 100', out / f'{split}_criteria.svg', 100)
    r = evaluations['test']
    aggregate_bars([('Total generated tokens', r['generation']['baseline']['total_tokens'], r['generation']['finetuned']['total_tokens'])],
                   'Held-out test: generated token efficiency', '33 identical prompts per model | 384-token generation cap',
                   'Generated tokens (lower is shorter)', out / 'generated_tokens.svg', 8000)
    aggregate_bars([('Length termination', r['generation']['baseline']['truncated_count'], r['generation']['finetuned']['truncated_count'])], 'Held-out test: truncation',
                   'SDK length finish reason | baseline 4/33 (12.12%); fine-tuned 0/33 (0%)',
                   'Responses truncated / 33', out / 'truncation.svg', 5)
    counts = [r[k] for k in ('finetuned_wins', 'ties', 'finetuned_losses')]
    parts = ['<svg xmlns="http://www.w3.org/2000/svg" width="960" height="220" viewBox="0 0 960 220" role="img">',
             '<title>Held-out test paired outcomes: 22 fine-tuned wins, 6 ties, 5 losses</title>',
             '<rect width="100%" height="100%" fill="white"/><g font-family="Arial,sans-serif" fill="#17263b">',
             '<text x="28" y="35" font-size="23" font-weight="bold">Held-out test: paired evaluation outcomes</text>',
             '<text x="28" y="65" font-size="15">Single AI-assisted grading | n=33 | comparison of weighted scores</text>']
    x = 28
    for i, (label, count, color) in enumerate(zip(('Fine-tuned wins', 'Ties', 'Fine-tuned losses'), counts, ('#176e7e', '#a7b1bf', '#b76c35'))):
        width = 900 * count / 33
        parts.append(f'<rect x="{x}" y="92" width="{width}" height="42" fill="{color}"/>')
        parts.append(f'<text x="{28+i*300}" y="175" font-size="16">{label}: {count} ({count/33:.1%})</text>')
        x += width
    parts.append('</g></svg>')
    (out / 'paired_outcomes.svg').write_text('\n'.join(parts), encoding='utf-8')


if __name__ == "__main__":
    main()
