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
    for step, _ in points:
        parts.append(f'<text x="{x(step)}" y="{bottom+24}" text-anchor="middle">{step:g}</text>')
    parts.append(f'<text x="380" y="390" text-anchor="middle">{escape(x_label)}</text>')
    parts.append(f'<text transform="translate(21 205) rotate(-90)" text-anchor="middle">{escape(y_label)}</text>')
    parts.append('<polyline fill="none" stroke="#176e7e" stroke-width="3" points="' + " ".join(f"{x(a)},{y(b)}" for a,b in points) + '"/>')
    for step, value in points:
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

if __name__ == "__main__":
    main()
