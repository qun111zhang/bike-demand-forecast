"""Regenerate report figures as SVG, with the exact plotted points in CSV."""
import argparse
import csv
import json
import math
from collections import defaultdict
from pathlib import Path
from statistics import mean

ROOT = Path(__file__).resolve().parent
OUT = ROOT / "analysis"
TEAL, ORANGE, INK = "#006F69", "#BF5625", "#14324B"


def training_profile():
    # Reuse the same timestamp filtering as training, including missing lags.
    from forecast import VALID, design, load_data

    raw = load_data()
    times, _, counts = design(raw)
    groups = defaultdict(list)
    for t, count in zip(times, counts):
        if t < VALID:
            groups[t.hour, int(raw[t]["workingday"])].append(float(count))
    return [(h, mean(groups[h, 1]), mean(groups[h, 0])) for h in range(24)]


def write_csv(name, header, rows):
    with (OUT / name).open("w", encoding="utf8", newline="") as f:
        writer = csv.writer(f, lineterminator="\n")
        writer.writerow(header)
        writer.writerows(rows)


def line_chart(filename, title, unit, labels, series, tick, highlight=None):
    """Small, dependency-free SVG writer for the two fixed report charts."""
    values = [v for _, _, seq in series for v in seq]
    low = 0 if highlight is None else tick * math.floor(min(values) / tick)
    high = max(low + tick, tick * math.ceil(max(values) / tick))

    def x(i):
        return 72 + 824 * i / max(1, len(labels) - 1)

    def y(v):
        return 310 - 220 * (v - low) / (high - low)

    svg = ['<svg xmlns="http://www.w3.org/2000/svg" width="960" height="370" '
           'viewBox="0 0 960 370" role="img">',
           f'<title>{title}</title>', '<rect width="960" height="370" fill="white"/>',
           f'<g font-family="Microsoft YaHei, Noto Sans CJK SC, sans-serif" fill="{INK}">']

    def label(a, b, text, size=14, anchor="middle", color=INK, weight=400):
        svg.append(f'<text x="{a:.2f}" y="{b:.2f}" text-anchor="{anchor}" '
                   f'font-size="{size}" fill="{color}" font-weight="{weight}">{text}</text>')

    label(32, 36, title, 22, "start", weight=700)
    label(32, 63, unit, 15, "start", "#486578")
    for v in range(low, high + 1, tick):
        svg.append(f'<path d="M72 {y(v):.2f}h824" stroke="#D4E1E8"/>')
        label(58, y(v) + 5, v, anchor="end")
    for i, text in enumerate(labels):
        if i % math.ceil(len(labels) / 24) == 0:
            label(x(i), 337, text)
    for n, (name, color, seq) in enumerate(series):
        if name:
            start = 680 + n * 120
            svg.append(f'<path d="M{start} 34h28" stroke="{color}" stroke-width="3"/>')
            label(start + 36, 39, name, 15, "start")
        points = " ".join(f"{x(i):.2f},{y(v):.2f}" for i, v in enumerate(seq))
        svg.append(f'<polyline points="{points}" fill="none" stroke="{color}" '
                   'stroke-width="3" stroke-linejoin="round"/>')
        for i, v in enumerate(seq):
            svg.append(f'<circle cx="{x(i):.2f}" cy="{y(v):.2f}" r="3" fill="{color}"/>')
    if highlight is not None:
        v = series[0][2][highlight]
        a, b = x(highlight), y(v)
        svg.append(f'<circle cx="{a:.2f}" cy="{b:.2f}" r="6" fill="{ORANGE}"/>')
        label(898, 39, f"最佳轮次 {highlight+1}    MAE {v:.2f} 次", 16, "end", ORANGE, 700)
    svg.append("</g></svg>")
    (OUT / filename).write_bytes(("\n".join(svg) + "\n").encode("utf8"))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cached", action="store_true",
                        help="use committed hourly means without PyTorch or UCI download")
    args = parser.parse_args()
    OUT.mkdir(exist_ok=True)
    if args.cached:
        with (OUT / "hourly.csv").open(encoding="utf8", newline="") as f:
            profile = [(int(r["hour"]), float(r["workday"]), float(r["non_workday"]))
                       for r in csv.DictReader(f)]
    else:
        profile = training_profile()
        write_csv("hourly.csv", ["hour", "workday", "non_workday"], profile)
    hours, workday, other = zip(*profile)
    line_chart("hourly.svg", "图 1   工作日与非工作日的租借规律",
               "训练集平均租借量（次）  /  横轴为当地小时", [f"{h:02d}" for h in hours],
               [("工作日", TEAL, workday), ("非工作日", ORANGE, other)], 100)

    run = json.loads((ROOT / "results.json").read_text(encoding="utf8"))["runs"]["full_42"]
    history = run["val_mae"]
    best = history.index(min(history))
    if best + 1 != run["epoch"]:
        raise ValueError("Checkpoint does not match minimum validation MAE")
    write_csv("validation.csv", ["epoch", "val_mae"], enumerate(history, 1))
    line_chart("validation.svg", "图 2   完整模型的验证误差",
               "验证集 MAE（次）  /  横轴为训练轮次，随机种子为 42",
               range(1, len(history) + 1), [("", TEAL, history)], 5, best)
    print(f"Figures saved in {OUT.name}/. Best epoch: {best+1}, MAE: {history[best]:.2f}")


if __name__ == "__main__":
    main()
