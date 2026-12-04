"""Leakage-safe preprocessing for the WTI volatility-regime task.

Definitions (t = row index of a trading day, r_t = ln(C_t / C_{t-1})):
  features at t (use only information up to and including day t):
    ret_0      = r_t
    vol_5/10/20 = sample std (ddof=1) of r over the window of 5/10/20 returns ending at t
    hl_range   = ln(High_t / Low_t)
    ret_lag1..3 = r_{t-1}, r_{t-2}, r_{t-3}
  target (future 5-day realised volatility):
    RV_{t+1:t+5} = sqrt( sum_{k=1..5} r_{t+k}^2 )
  classes: thresholds = 33.3% / 66.7% quantiles of RV over TRAIN samples only
    0 = Low, 1 = Medium, 2 = High
Splits are chronological by row index (70/15/15). A sample at t belongs to a split
only if its whole target window t+1..t+5 lies inside the same split, so the last 5
rows of each split are not used as samples. Feature look-back windows may reach into
earlier rows (past data only), which is not leakage. Samples whose look-back (20 rows)
or look-ahead (5 rows) window contains a calendar gap > 7 days are dropped.
"""
import numpy as np
import pandas as pd

FEATURES = ["ret_0", "vol_5", "vol_10", "vol_20", "hl_range",
            "ret_lag1", "ret_lag2", "ret_lag3"]
H = 5
GAP_DAYS = 7
REQUIRED = ["date", "open", "high", "low", "close"]


def build_dataset(path, train_frac=0.70, val_frac=0.15):
    df = pd.read_csv(path, parse_dates=["date"])
    missing = [c for c in REQUIRED if c not in df.columns]
    if missing:
        raise ValueError(f"Missing required columns: {missing}")
    df = df.sort_values("date").reset_index(drop=True)
    n = len(df)

    r = np.log(df["close"]).diff()
    gap = (df["date"].diff().dt.days > GAP_DAYS).astype(float)

    feat = pd.DataFrame(index=df.index)
    feat["ret_0"] = r
    for w in (5, 10, 20):
        feat[f"vol_{w}"] = r.rolling(w).std(ddof=1)
    feat["hl_range"] = np.log(df["high"] / df["low"])
    for k in (1, 2, 3):
        feat[f"ret_lag{k}"] = r.shift(k)

    fut_rv = np.sqrt((r ** 2).rolling(H).sum().shift(-H))      # uses r_{t+1..t+5}
    bad_back = gap.rolling(20, min_periods=1).max() > 0          # gap in r_{t-19..t}
    bad_fwd = (gap.rolling(H).sum().shift(-H) > 0)               # gap in r_{t+1..t+5}

    i1, i2 = int(train_frac * n), int((train_frac + val_frac) * n)
    bounds = {"train": (0, i1), "val": (i1, i2), "test": (i2, n)}

    ok = feat.notna().all(axis=1) & fut_rv.notna() & ~bad_back & ~bad_fwd
    idx = {}
    for name, (a, b) in bounds.items():
        rows = np.arange(a, b - H)                 # t + H <= b - 1  (purge last H rows)
        idx[name] = rows[ok.values[rows]]
        assert idx[name].max() + H <= b - 1        # target window inside split
    assert idx["train"].max() < idx["val"].min() and idx["val"].max() < idx["test"].min()
    # target windows of an earlier split end before the first sample of the next split
    assert idx["train"].max() + H < idx["val"].min() and idx["val"].max() + H < idx["test"].min()

    q1, q2 = np.quantile(fut_rv.values[idx["train"]], [1 / 3, 2 / 3])  # TRAIN only

    def label(v):
        return np.where(v < q1, 0, np.where(v < q2, 1, 2)).astype(int)

    Xraw = {k: feat[FEATURES].values[v] for k, v in idx.items()}
    mu, sd = Xraw["train"].mean(0), Xraw["train"].std(0, ddof=0)       # TRAIN only
    out = {"features": FEATURES, "thresholds": (float(q1), float(q2)),
           "scaler_mean": mu, "scaler_std": sd}
    for k, v in idx.items():
        out[f"X_{k}"] = (Xraw[k] - mu) / sd
        out[f"y_{k}"] = label(fut_rv.values[v])
        out[f"rv_{k}"] = fut_rv.values[v]
        out[f"dates_{k}"] = df["date"].values[v]
    out["info"] = {
        "n_rows": n, "date_min": str(df.date.min().date()), "date_max": str(df.date.max().date()),
        "columns": list(df.columns), "split_rows": {k: [int(a), int(b)] for k, (a, b) in bounds.items()},
        "split_dates": {k: [str(df.date[a].date()), str(df.date[b - 1].date())] for k, (a, b) in bounds.items()},
        "n_samples": {k: int(len(v)) for k, v in idx.items()},
        "class_counts": {k: np.bincount(out[f"y_{k}"], minlength=3).tolist() for k in idx},
        "thresholds_rv": [float(q1), float(q2)],
        "gaps_gt_7d": [str(d.date()) for d in df.date[gap.values > 0]],
        "samples_dropped_for_gaps": int((~(~bad_back & ~bad_fwd) & feat.notna().all(axis=1) & fut_rv.notna()).sum()),
    }
    return out


if __name__ == "__main__":
    import json, sys
    d = build_dataset(sys.argv[1])
    print(json.dumps(d["info"], indent=2))
