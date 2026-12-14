"""Reproduce report Table 4 from the checked-in test predictions (stdlib only)."""
import argparse
import csv
import math
from pathlib import Path

ROOT = Path(__file__).resolve().parent


def summarize(records, model, threshold):
    """Count strict exceedances. A positive error means overforecasting."""
    if not math.isfinite(threshold) or threshold < 0:
        raise ValueError("threshold must be finite and non-negative")
    errors = [float(r[model]) - float(r["actual"]) for r in records]
    if not errors or not all(map(math.isfinite, errors)):
        raise ValueError("Expected non-empty, finite predictions and observations")
    over = sum(e > threshold for e in errors)
    under = sum(e < -threshold for e in errors)
    idx = max(range(len(errors)), key=lambda i: abs(errors[i]))
    worst = records[idx]
    return {
        "model": model, "threshold": threshold, "hours": len(errors),
        "over": over, "under": under, "total": over + under,
        "max_abs_error": f"{abs(errors[idx]):.2f}", "worst_hour": worst["time"],
        "actual": worst["actual"], "predicted": f"{float(worst[model]):.2f}",
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--threshold", type=float, default=100.0, help="absolute error in rentals")
    parser.add_argument("--output", type=Path, help="optional summary CSV path")
    args = parser.parse_args()
    with (ROOT / "predictions.csv").open(encoding="utf8", newline="") as f:
        records = list(csv.DictReader(f))
    summaries = [summarize(records, k, args.threshold) for k in ("no_weather", "full")]
    for row in summaries:
        print("{model}: over={over}, under={under}, total={total}/{hours} "
              "(absolute error > {threshold:g})".format(**row))
        print("  worst={worst_hour}, observed={actual}, predicted={predicted}, "
              "absolute error={max_abs_error}".format(**row))
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        with args.output.open("w", encoding="utf8", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=summaries[0], lineterminator="\n")
            writer.writeheader()
            writer.writerows(summaries)


if __name__ == "__main__":
    main()
