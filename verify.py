"""Check temporal alignment, test scores and paired day-level uncertainty."""
import csv
import json
from collections import defaultdict
from datetime import datetime, timedelta

import numpy as np

from forecast import ROOT, TEST, VALID, design, load_data, metrics, standardize


def paired_days(records, baseline, draws=5000):
    # Keep all available hours of a sampled date together.
    by_day = defaultdict(list)
    for row in records:
        actual = float(row["actual"])
        gap = abs(float(row[baseline])-actual) - abs(float(row["full"])-actual)
        by_day[row["time"][:10]].append(gap)
    sums = np.array([sum(v) for v in by_day.values()])
    sizes = np.array([len(v) for v in by_day.values()])
    rng = np.random.default_rng(2026)
    idx = rng.integers(0, len(sums), size=(draws, len(sums)))
    samples = sums[idx].sum(axis=1) / sizes[idx].sum(axis=1)
    return sums.sum()/sizes.sum(), *np.quantile(samples, [.025, .975])


def main():
    rows = load_data()
    t, x, y = design(rows)
    assert x.shape == (16837, 44) and np.all(t[1:] > t[:-1])
    assert ((t < VALID).sum(), (t >= TEST).sum()) == (12535, 2094)
    train = t < VALID
    changed = x.copy()
    changed[~train] += 100
    np.testing.assert_array_equal(standardize(x, train)[train], standardize(changed, train)[train])
    for i, h in enumerate(t):
        assert x[i, -4] == rows[h-timedelta(hours=1)]["cnt"]
        assert x[i, -1] == rows[h-timedelta(days=7)]["cnt"]
        assert x[i, 36] == rows[h-timedelta(hours=1)]["temp"]
    # Changing target-hour measurements must not change that hour's inputs.
    last = t[-1]
    altered = {**rows, last: {**rows[last], "cnt": 1e6, "temp": 1e6,
                              "registered": 1e6, "casual": 1e6}}
    np.testing.assert_array_equal(design(altered)[1], x)
    with (ROOT / "predictions.csv").open(encoding="utf8") as f:
        records = list(csv.DictReader(f))
    results = json.loads((ROOT / "results.json").read_text(encoding="utf8"))
    assert [datetime.fromisoformat(r["time"]) for r in records] == list(t[t >= TEST])
    np.testing.assert_array_equal([int(r["actual"]) for r in records], y[t >= TEST])
    for name, run in results["runs"].items():
        p = np.array([float(r[name]) for r in records])
        assert np.isfinite(p).all() and p.min() >= 0
        for key, value in metrics(y[t >= TEST], p).items():
            np.testing.assert_allclose(value, run["test"][key], atol=1e-5)
        if "epoch" in run:
            assert run["epoch"] == 1 + np.argmin(run["val_mae"])
    print("Alignment, leakage, split, checkpoint and test score checks passed.")
    print("MAE difference (baseline - full), paired day bootstrap 95% interval:")
    for name in ("ridge", "no_counts", "no_weather"):
        print(name, " ".join(f"{n:.3f}" for n in paired_days(records, name)))


if __name__ == "__main__":
    main()
