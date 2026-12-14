"""Out-of-sample predictions for every Taiwan validation design (Table 1).

Designs (LightGBM, F0, averaged over SEEDS):
  random 5-fold | location-grouped 5-fold | spatial-block (~1 km) 5-fold |
  temporal holdout (final 20%, split 2023-04-11) | rolling origin 2018-2026 |
  leave-one-city-out | leave-one-station-area-out (LOSAO, full period) |
  LOSAO + future (train other areas before split, score held-out area).
Predictions are cached to output/cache/taiwan_preds.parquet.
"""
import time

import numpy as np
import pandas as pd
from sklearn.model_selection import GroupKFold, KFold

import common as C


def run(force: bool = False) -> pd.DataFrame:
    out = C.CACHE / "taiwan_preds.parquet"
    if out.exists() and not force:
        return pd.read_parquet(out)
    d = C.load_taiwan()
    X, y = d[C.F0], d["unit_price"].values
    P = pd.DataFrame(index=d.index)
    t0 = time.time()

    def kfold(name, splitter, groups=None):
        p = np.full(len(d), np.nan)
        for tr, te in splitter.split(X, y, groups):
            p[te] = C.predict_seeds(X.iloc[tr], y[tr], X.iloc[te])
        P[name] = p
        print(f"  {name:<12} done ({time.time() - t0:.0f}s)")

    kfold("random", KFold(5, shuffle=True, random_state=42))
    loc = d["lat"].round(4).astype(str) + "_" + d["lon"].round(4).astype(str)
    kfold("locgroup", GroupKFold(5, shuffle=True, random_state=42), loc)
    blk = (np.floor(d["lat"] / 0.009)).astype(int).astype(str) + "_" + \
        (np.floor(d["lon"] / 0.01)).astype(int).astype(str)       # ~1 km cells
    kfold("block", GroupKFold(5, shuffle=True, random_state=42), blk)

    pre = (d["date"] < C.SPLIT_DATE).values
    p = np.full(len(d), np.nan)
    p[~pre] = C.predict_seeds(X[pre], y[pre], X[~pre])
    P["temporal"] = p

    p = np.full(len(d), np.nan)
    for yr in range(2018, 2027):
        tr = (d["date"] < pd.Timestamp(f"{yr}-01-01")).values
        te = (d["date"].dt.year == yr).values
        p[te] = C.predict_seeds(X[tr], y[tr], X[te])
    P["rolling"] = p
    print(f"  temporal/rolling done ({time.time() - t0:.0f}s)")

    p = np.full(len(d), np.nan)
    for c in d["city"].cat.categories:
        te = (d["city"] == c).values
        p[te] = C.predict_seeds(X[~te], y[~te], X[te])
    P["loco_city"] = p
    print(f"  leave-one-city-out done ({time.time() - t0:.0f}s)")

    p_full = np.full(len(d), np.nan)
    p_fut = np.full(len(d), np.nan)
    for s in C.STATIONS:
        te = (d["station"] == s).values
        p_full[te] = C.predict_seeds(X[~te], y[~te], X[te])
        tr = ~te & pre      # LOSAO + future: other areas, before the split date
        p_fut[te] = C.predict_seeds(X[tr], y[tr], X[te])   # all local rows
    P["losao"] = p_full
    P["losao_future_model"] = p_fut   # score on post-split rows; probe on pre-split rows
    print(f"  LOSAO done ({time.time() - t0:.0f}s)")
    P.to_parquet(out)
    return P


if __name__ == "__main__":
    run(force=True)
