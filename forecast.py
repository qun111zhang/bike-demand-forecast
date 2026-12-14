"""One-step-ahead demand forecasts on UCI Bike Sharing, using only past observations."""
import csv
import hashlib
import io
import json
import os
import platform
import urllib.request
import zipfile
from copy import deepcopy
from datetime import datetime, timedelta
from pathlib import Path

os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
import numpy as np
import torch
from torch import nn

ROOT = Path(__file__).resolve().parent
URL = "https://archive.ics.uci.edu/static/public/275/bike+sharing+dataset.zip"
SHA = "b70182d0d0508e9abbb79306ce5c0cec34869000f8220175ac83d11dbe845401"
SEEDS = (7, 42, 2026)
VALID, TEST = datetime(2012, 7, 1), datetime(2012, 10, 1)
LAGS = (1, 2, 24, 168)


def load_data():
    path = ROOT / "data" / "bike.zip"
    if not path.exists():
        path.parent.mkdir(exist_ok=True)
        with urllib.request.urlopen(URL, timeout=60) as response:
            archive = response.read()
        if hashlib.sha256(archive).hexdigest() != SHA:
            raise ValueError("Unexpected UCI archive; check source before use")
        path.write_bytes(archive)
    if hashlib.sha256(path.read_bytes()).hexdigest() != SHA:
        raise ValueError("Check data/bike.zip against the documented SHA-256")
    rows = {}
    with zipfile.ZipFile(path) as z, z.open("hour.csv") as f:
        for row in csv.DictReader(io.TextIOWrapper(f, encoding="ascii")):
            t = datetime.fromisoformat(row["dteday"]).replace(hour=int(row["hr"]))
            if t in rows:
                raise ValueError(f"Duplicate hour: {t}")
            rows[t] = {k: float(v) for k, v in row.items() if k != "dteday"}
    return rows


def design(rows):
    # Exact timestamps matter: the original file skips some hours.
    times, features, targets = [], [], []
    for t, row in sorted(rows.items()):
        past = [rows.get(t - timedelta(hours=h)) for h in LAGS]
        if any(p is None for p in past):
            continue
        cal = ([int(t.hour == h) for h in range(24)] +
               [int(t.weekday() == d) for d in range(7)] +
               [np.sin(2*np.pi*(t.month-1)/12), np.cos(2*np.pi*(t.month-1)/12),
                row["holiday"], row["workingday"], row["yr"]])
        weather = [past[0][k] for k in ("temp", "hum", "windspeed", "weathersit")]
        features.append(cal + weather + [p["cnt"] for p in past])
        times.append(t)
        targets.append(row["cnt"])
    return np.array(times), np.array(features, dtype=float), np.array(targets)


def standardize(x, train):
    mu, sd = x[train].mean(axis=0), x[train].std(axis=0)
    return (x - mu) / np.where(sd > 1e-10, sd, 1.0)


def ridge(x, y, train):
    x = np.column_stack([x, np.ones(len(x))])
    a, b = x[train], y[train]
    penalty = np.eye(x.shape[1])
    penalty[-1, -1] = 0
    return (x @ np.linalg.solve(a.T @ a + penalty, a.T @ b)).clip(min=0)


def fit_mlp(x, y, train, val, seed):
    torch.manual_seed(seed)
    x = torch.tensor(x, dtype=torch.float32)
    mu, sd = y[train].mean(), y[train].std()
    z = torch.tensor((y - mu) / sd, dtype=torch.float32)
    xt, zt, xv = x[train], z[train], x[val]
    model = nn.Sequential(nn.Linear(x.shape[1], 64), nn.ReLU(),
                          nn.Linear(64, 32), nn.ReLU(), nn.Linear(32, 1))
    optimizer = torch.optim.Adam(model.parameters(), lr=0.002)
    best, history = float("inf"), []
    for epoch in range(1, 81):
        model.train()
        for ix in torch.randperm(len(xt)).split(256):
            loss = nn.functional.mse_loss(model(xt[ix]).flatten(), zt[ix])
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
        model.eval()
        with torch.no_grad():
            pred = (model(xv).flatten().numpy() * sd + mu).clip(min=0)
        mae = float(np.abs(pred - y[val]).mean())
        history.append(mae)
        if mae < best:
            best, best_epoch, weights = mae, epoch, deepcopy(model.state_dict())
        if epoch - best_epoch >= 10:
            break
    model.load_state_dict(weights)
    with torch.no_grad():
        pred = (model(x).flatten().numpy() * sd + mu).clip(min=0)
    return pred, best_epoch, history


def metrics(actual, pred):
    diff = np.asarray(pred) - actual
    return dict(mae=float(np.abs(diff).mean()), rmse=float(np.sqrt((diff**2).mean())),
                r2=float(1 - (diff**2).sum() / ((actual - actual.mean())**2).sum()),
                bias=float(diff.mean()))


def main():
    torch.set_num_threads(1)
    rows = load_data()
    t, raw, y = design(rows)
    train, val, test = t < VALID, (t >= VALID) & (t < TEST), t >= TEST
    x = standardize(raw, train)
    peak = np.array([h.hour in (7, 8, 9, 16, 17, 18) for h in t]) & (raw[:, 34] == 1)
    groups = dict(validation=val, test=test, peak=test & peak, other=test & ~peak)
    out = dict(python=platform.python_version(), torch=torch.__version__, numpy=np.__version__,
               rows=len(rows), first=str(t[0]), last=str(t[-1]), train=int(train.sum()),
               counts={k: int(g.sum()) for k, g in groups.items()}, runs={})
    preds = {"last_hour": raw[:, -4], "last_day": raw[:, -2], "last_week": raw[:, -1],
             "ridge": ridge(x, y, train)}
    variants = {"no_counts": x[:, :-4], "no_weather": np.c_[x[:, :36], x[:, -4:]], "full": x}
    for name, matrix in variants.items():
        for seed in SEEDS:
            key = f"{name}_{seed}"
            preds[key], epoch, history = fit_mlp(matrix, y, train, val, seed)
            out["runs"][key] = dict(epoch=epoch, val_mae=history)
        preds[name] = np.mean([preds[f"{name}_{s}"] for s in SEEDS], axis=0)
    for name, pred in preds.items():
        run = out["runs"].setdefault(name, {})
        for k, mask in groups.items():
            run[k] = metrics(y[mask], pred[mask])
        print(name, run.get("epoch", "-"), run["test"], flush=True)
    (ROOT / "results.json").write_text(json.dumps(out, indent=2) + "\n", encoding="utf8")
    with (ROOT / "predictions.csv").open("w", newline="", encoding="utf8") as f:
        w = csv.writer(f, lineterminator="\n")
        w.writerow(["time", "workingday", "peak", "actual", *preds])
        for i in np.flatnonzero(test):
            w.writerow([t[i].isoformat(), int(raw[i, 34]), int(peak[i]), int(y[i]),
                        *[f"{p[i]:.6f}" for p in preds.values()]])


if __name__ == "__main__":
    main()
