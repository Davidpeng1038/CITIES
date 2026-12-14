"""Unit-level diagnostics for the 26 held-out station areas (Table 2).

AOA follows Meyer & Pebesma (2021) on object-level (F2) features: features are
standardised and weighted by LightGBM gain importance, the dissimilarity index
DI = d_nn / mean pairwise training distance, and the threshold is the upper
whisker (Q3 + 1.5 IQR) of training DI computed against other station areas.
Adversarial validation = 5-fold CV AUC of a LightGBM classifier separating the
held-out area from the training areas (F2 features).
"""
import lightgbm as lgb
import numpy as np
import pandas as pd
from scipy.spatial import cKDTree
from scipy.stats import spearmanr
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedKFold

import common as C
import s01_taiwan_predictions as S1

RNG = np.random.default_rng(2026)


def aoa_share(Xtr, gtr, Xte, ytr):
    m = lgb.LGBMRegressor(n_estimators=100, learning_rate=0.1, num_leaves=31, verbose=-1,
                          n_jobs=C.N_JOBS, importance_type="gain", random_state=0)
    m.fit(Xtr, np.log(ytr))
    w = m.feature_importances_ / m.feature_importances_.sum()
    mu, sd = Xtr.mean(0), Xtr.std(0) + 1e-9
    Ztr, Zte = (Xtr - mu) / sd * w, (Xte - mu) / sd * w
    i = RNG.choice(len(Ztr), min(4000, len(Ztr)), replace=False)
    dbar = np.mean(np.linalg.norm(Ztr[i][:, None, :] - Ztr[i[:1000]][None, :, :], axis=2))
    # training DI: nearest neighbour in *other* station areas (CV-style)
    samp = RNG.choice(len(Ztr), min(20000, len(Ztr)), replace=False)
    di_tr = np.empty(len(samp))
    for g in np.unique(gtr[samp]):
        sel = samp[gtr[samp] == g]
        tree = cKDTree(Ztr[gtr != g])
        di_tr[gtr[samp] == g] = tree.query(Ztr[sel], k=1)[0] / dbar
    q1, q3 = np.percentile(di_tr, [25, 75])
    thr = min(di_tr.max(), q3 + 1.5 * (q3 - q1))
    di_te = cKDTree(Ztr).query(Zte, k=1)[0] / dbar
    return float(np.mean(di_te <= thr) * 100)


def adversarial_auc(Xtr, Xte):
    n_o = min(len(Xtr), max(5 * len(Xte), 20000), 60000)
    o = Xtr[RNG.choice(len(Xtr), n_o, replace=False)]
    X = np.vstack([o, Xte])
    y = np.r_[np.zeros(len(o)), np.ones(len(Xte))]
    p = np.zeros(len(y))
    for tr, te in StratifiedKFold(5, shuffle=True, random_state=0).split(X, y):
        m = lgb.LGBMClassifier(n_estimators=100, learning_rate=0.1, num_leaves=31,
                               verbose=-1, n_jobs=C.N_JOBS, random_state=0)
        m.fit(X[tr], y[tr])
        p[te] = m.predict_proba(X[te])[:, 1]
    return float(roc_auc_score(y, p))


def icc_oneway(e, g):
    """ANOVA estimator of the intraclass correlation of e within groups g."""
    df = pd.DataFrame({"e": e, "g": g})
    k = df.groupby("g")["e"].agg(["count", "mean"])
    k = k[k["count"] > 0]
    N, G = len(df), len(k)
    if G < 2 or N <= G:
        return 0.0
    msb = np.sum(k["count"] * (k["mean"] - df.e.mean()) ** 2) / (G - 1)
    msw = np.sum((df.e - df.g.map(k["mean"])) ** 2) / (N - G)
    n0 = (N - np.sum(k["count"] ** 2) / N) / (G - 1)
    return float(max(0.0, (msb - msw) / (msb + (n0 - 1) * msw)))


def run(force: bool = False) -> pd.DataFrame:
    out = C.CACHE / "taiwan_units.csv"
    if out.exists() and not force:
        return pd.read_csv(out)
    d, P = C.load_taiwan(), S1.run()
    y = d["unit_price"].values
    pre = (d["date"] < C.SPLIT_DATE).values
    XF2 = d[C.F2].to_numpy(float)
    bldg = (d["lat"].round(4).astype(str) + "_" + d["lon"].round(4).astype(str)).values
    st = d["station"].astype(str).values
    rows = []
    for s in C.STATIONS:
        m = st == s
        yy, pf = y[m], P["losao"].values[m]
        ytr = y[~m]
        res = pf - yy
        mae0, mae1 = np.mean(np.abs(res)), np.mean(np.abs(res - res.mean()))
        r2g, mp = C.r2(yy, pf), C.mape(yy, pf)
        bench = C.mape(yy, np.full(m.sum(), ytr.mean()))
        # probe / post-split with the model trained on other areas before the split
        mpre, mpost = m & pre, m & ~pre
        ipre = np.where(mpre)[0]
        probe = ipre[-C.K_MIN:]                      # 30 most recent pre-split sales
        pfut = P["losao_future_model"].values
        e_probe = (pfut[probe] - y[probe]) / y[probe]
        e_pre = (pfut[ipre] - y[ipre]) / y[ipre]
        icc = icc_oneway(e_pre, bldg[ipre])
        pb = bldg[probe]
        same = sum((pb[i] == pb[j]) for i in range(len(pb)) for j in range(i + 1, len(pb)))
        rho_bar = icc * same / (len(pb) * (len(pb) - 1) / 2)
        p99 = np.percentile(y[~m & pre], 99)
        rows.append(dict(
            station=s, n=int(m.sum()), n_pre=int(mpre.sum()), n_post=int(mpost.sum()),
            mean_price=yy.mean(),
            mape_random=C.mape(yy, P["random"].values[m]), mape_losao=mp, bench_mape=bench,
            r2_losao=r2g, fail=bool(r2g <= 0 or mp >= bench),
            aoa=aoa_share(XF2[~m], st[~m], XF2[m], ytr), adv_auc=adversarial_auc(XF2[~m], XF2[m]),
            bias=C.bias(yy, pf), probe_bias=float(np.mean(e_probe) * 100),
            post_bias=C.bias(y[mpost], pfut[mpost]) if mpost.any() else np.nan,
            mae_reduction=(1 - mae1 / mae0) * 100, rho=spearmanr(yy, pf).statistic,
            sigma_w=float(np.std(e_probe, ddof=1)), icc_building=icc, rho_bar=rho_bar,
            share_above_p99=float(np.mean(yy > np.percentile(ytr, 99)) * 100),
            probe_share_above_p99=float(np.mean(y[probe] > p99) * 100),
            hub_lat=d.loc[m, "hub_lat"].iloc[0], hub_lon=d.loc[m, "hub_lon"].iloc[0]))
        print(f"  {s:<20} R2={r2g:6.2f} bias={rows[-1]['bias']:6.1f} AOA={rows[-1]['aoa']:5.1f} "
              f"AUC={rows[-1]['adv_auc']:.3f}")
    U = pd.DataFrame(rows)
    U.to_csv(out, index=False)
    return U


def table2(U: pd.DataFrame):
    f = lambda v, k=1: f"{v:+.{k}f}"
    T = pd.DataFrame({
        "Station area": [C.short(s) for s in U.station],
        "MAPE (%) random → LOSAO": [f"{a:.1f} → {b:.1f}" for a, b in zip(U.mape_random, U.mape_losao)],
        "Bench. MAPE⁰ (%)": U.bench_mape.round(1),
        "LOSAO R²": [f"{r:.2f}" + (" (F)" if fl else "") for r, fl in zip(U.r2_losao, U.fail)],
        "AOA (%) / adv. AUC": [f"{a:.1f} / {b:.3f}" for a, b in zip(U.aoa, U.adv_auc)],
        "Bias / probe / post-split (%)": [f"{f(a)} / {f(b)} / {f(c)}" for a, b, c in
                                          zip(U.bias, U.probe_bias, U.post_bias)],
        "MAE reduction (%) / ρ": [f"{a:.1f} / {b:.2f}" for a, b in zip(U.mae_reduction, U.rho)],
    })
    note = ("(F) = failure (LOSAO R² ≤ 0 or MAPE ≥ Bench. MAPE⁰). Bench. MAPE⁰ = MAPE of predicting "
            "each transaction by the mean unit price of the other 25 station areas. AOA = share of "
            "transactions inside the area of applicability of object-level (F2) features. Bias = "
            "full-period LOSAO mean signed error (ŷ − y)/y; probe = the same for the 30 most recent "
            f"pre-split local transactions; post-split = all later local transactions (probe and "
            f"post-split use models trained on the other station areas before "
            f"{C.SPLIT_DATE.date()}). MAE reduction = after removing the station-area mean residual "
            f"(oracle); ρ = within-station Spearman correlation. Last four rows: metro-only areas. "
            f"Failing areas: {int(U.fail.sum())}/26; station-level mean R² = {U.r2_losao.mean():.2f} "
            f"(median {U.r2_losao.median():.2f}); mean LOSAO MAPE = {U.mape_losao.mean():.1f}%.")
    C.write_table(T, "Table2_failure_diagnostics_by_station", note,
                  "Table 2. Failure diagnostics by held-out station area (Taiwan, LightGBM F0).")


if __name__ == "__main__":
    U = run(force=True)
    table2(U)
