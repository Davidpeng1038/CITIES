"""California case: random / spatial-block (0.1 deg) / leave-one-county-out.

Counties with >= CA_MIN_N block groups are the held-out units; models for a
held-out county are trained on all other block groups.  Outputs cached in
output/cache/ca_preds.parquet and ca_units.csv (per-county diagnostics).
"""
import numpy as np
import pandas as pd
from scipy.stats import spearmanr
from sklearn.model_selection import GroupKFold, KFold

import common as C

COASTAL_BAY = {"Del Norte", "Humboldt", "Mendocino", "Sonoma", "Marin", "San Francisco",
               "San Mateo", "Santa Cruz", "Monterey", "San Luis Obispo", "Santa Barbara",
               "Ventura", "Los Angeles", "Orange", "San Diego", "Alameda", "Contra Costa",
               "Santa Clara", "Napa", "Solano"}


def run(force: bool = False):
    fp, fu = C.CACHE / "ca_preds.parquet", C.CACHE / "ca_units.csv"
    if fp.exists() and fu.exists() and not force:
        return pd.read_parquet(fp), pd.read_csv(fu)
    d = C.load_california()
    X, y = d[C.CA_FEATURES], d["median_house_value"].values
    P = pd.DataFrame(index=d.index)

    p = np.full(len(d), np.nan)
    for tr, te in KFold(5, shuffle=True, random_state=42).split(X):
        p[te] = C.predict_seeds(X.iloc[tr], y[tr], X.iloc[te])
    P["random"] = p
    blk = (np.floor(d.latitude / 0.1)).astype(int).astype(str) + "_" + \
        (np.floor(d.longitude / 0.1)).astype(int).astype(str)
    p = np.full(len(d), np.nan)
    for tr, te in GroupKFold(5, shuffle=True, random_state=42).split(X, y, blk):
        p[te] = C.predict_seeds(X.iloc[tr], y[tr], X.iloc[te])
    P["block"] = p

    counts = d["county"].value_counts()
    held = sorted(counts[counts >= C.CA_MIN_N].index)
    p = np.full(len(d), np.nan)
    for c in held:
        te = (d["county"] == c).values
        p[te] = C.predict_seeds(X[~te], y[~te], X[te])
    P["logo"] = p
    P["county"] = d["county"].values
    P["y"] = y

    rows = []
    for c in held:
        m = (d["county"] == c).values
        yy, pp = y[m], p[m]
        ytr = y[~m]
        bench = C.mape(yy, np.full(m.sum(), ytr.mean()))
        res = pp - yy
        mae0, mae1 = np.mean(np.abs(res)), np.mean(np.abs(res - res.mean()))
        r2g, mp = C.r2(yy, pp), C.mape(yy, pp)
        rows.append(dict(county=c, n=int(m.sum()), r2=r2g, mape=mp, bench_mape=bench,
                         bias=C.bias(yy, pp), fail=bool(r2g <= 0 or mp >= bench),
                         mae_reduction=(1 - mae1 / mae0) * 100,
                         rho=spearmanr(yy, pp).statistic,
                         mean_value=yy.mean(), coastal_bay=c in COASTAL_BAY))
    U = pd.DataFrame(rows)
    P.to_parquet(fp)
    U.to_csv(fu, index=False)
    print(U.round(3).to_string())
    return P, U


if __name__ == "__main__":
    run(force=True)
