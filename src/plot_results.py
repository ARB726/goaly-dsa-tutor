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


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--training", type=Path, default=Path("results/train.jsonl"))
    parser.add_argument("--comparison", type=Path)
    parser.add_argument("--out", type=Path, default=Path("results/graphs"))
    args = parser.parse_args()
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
