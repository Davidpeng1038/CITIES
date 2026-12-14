"""Few-shot local calibration under LOSAO + future holdout (Table 3, Fig. 5).

For each held-out station area h: base models are trained on the other 25
areas before the split date; the k most recent pre-split local sales are the
calibration (probe) sample; all post-split local sales are the evaluation set.
Methods: level shift, empirical-Bayes shrinkage of the level shift, weighted
retraining (k local sales added with weight w = 10), F3 multiplicative
correction (log-target model without station-level variables) and local mean.
"""
import time

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

import common as C
import s01_taiwan_predictions as S1

METHODS = ["Level shift", "EB shrinkage", "Weighted retraining (w = 10)",
           "F3 multiplicative correction", "Local mean"]


def eb_prior(d, P, h):
    """Between-area variance of mean residuals and within-area residual variance,
    estimated from the LOSAO residuals of the *other* areas (Phase A)."""
    st = d["station"].astype(str).values
    a = P["losao"].values - d["unit_price"].values
    means, within, ns = [], [], []
    for s in C.STATIONS:
        if s == h:
            continue
        r = a[st == s]
        means.append(r.mean()); within.append(r.var(ddof=1)); ns.append(len(r))
    sig2 = float(np.average(within, weights=ns))
    tau2 = max(float(np.var(means, ddof=1) - np.mean(sig2 / np.array(ns))), 1e-9)
    return tau2, sig2


def run(force: bool = False) -> pd.DataFrame:
    out = C.CACHE / "calibration_long.csv"
    if out.exists() and not force:
        return pd.read_csv(out)
    d, P = C.load_taiwan(), S1.run()
    y = d["unit_price"].values
    st = d["station"].astype(str).values
    pre = (d["date"] < C.SPLIT_DATE).values
    pfut = P["losao_future_model"].values
    rows, t0 = [], time.time()
    for h in C.STATIONS:
        m = st == h
        tr = ~m & pre
        ipre, ipost = np.where(m & pre)[0], np.where(m & ~pre)[0]
        ye, base = y[ipost], pfut[ipost]
        tau2, sig2 = eb_prior(d, P, h)
        f3_all = C.predict_seeds(d.loc[tr, C.F3], y[tr], d.loc[m, C.F3], log_target=True)
        f3 = pd.Series(f3_all, index=np.where(m)[0])

        def add(method, k, pred):
            rows.append(dict(station=h, method=method, k=k, n_cal=min(k, len(ipre)),
                             mape=C.mape(ye, pred), r2=C.r2(ye, pred), bias=C.bias(ye, pred),
                             bias_v=C.bias(ye[:C.M_VAL], pred[:C.M_VAL])))   # B6: next m labels

        add("Oracle level correction", -1, base - np.mean(base - ye))
        for k in C.K_GRID:
            cal = ipre[-k:] if k > 0 else ipre[:0]
            kk = len(cal)
            if kk == 0:
                for meth in METHODS[:3]:
                    add(meth, k, base)
                add(METHODS[3], k, f3[ipost].values)
                add(METHODS[4], k, np.full(len(ipost), y[tr].mean()))
                continue
            shift = np.mean(pfut[cal] - y[cal])
            add(METHODS[0], k, base - shift)
            lam = kk * tau2 / (kk * tau2 + sig2)
            add(METHODS[1], k, base - lam * shift)
            Xw = pd.concat([d.loc[tr, C.F0], d.loc[cal, C.F0]])
            yw = np.r_[y[tr], y[cal]]
            ww = np.r_[np.ones(tr.sum()), np.full(kk, float(C.W_RETRAIN))]
            add(METHODS[2], k, C.predict_seeds(Xw, yw, d.loc[ipost, C.F0], weight=ww))
            fac = np.exp(np.mean(np.log(y[cal]) - np.log(f3[cal].values)))
            add(METHODS[3], k, f3[ipost].values * fac)
            add(METHODS[4], k, np.full(len(ipost), y[cal].mean()))
        print(f"  {h:<20} done ({time.time() - t0:.0f}s)")
    L = pd.DataFrame(rows)
    L.to_csv(out, index=False)
    return L


def table3(L: pd.DataFrame):
    g = L[L.k >= 0].groupby(["method", "k"])[["mape", "r2"]].mean().reset_index()
    T = pd.DataFrame({"Method": METHODS})
    for k in C.K_GRID:
        T[f"k = {k}"] = [f"{g.query('method == @mth and k == @k').mape.iloc[0]:.1f} / "
                         f"{g.query('method == @mth and k == @k').r2.iloc[0]:.2f}" for mth in METHODS]
    o = L[L.k == -1]
    wr = METHODS[2]
    w0 = g.query("method == @wr and k == 0").mape.iloc[0]
    w30 = g.query("method == @wr and k == 30").mape.iloc[0]
    # station-bootstrap CI for the k=30 weighted-retraining gain
    a = L.query("method == @wr and k == 0").set_index("station").mape
    b = L.query("method == @wr and k == 30").set_index("station").mape
    diff = (a - b).values
    rng = np.random.default_rng(1)
    bs = [rng.choice(diff, len(diff)).mean() for _ in range(10000)]
    lo, hi = np.percentile(bs, [2.5, 97.5])
    kee = L.query("station == 'Keelung' and k == 300").n_cal.iloc[0]
    note = (f"Models trained on the other 25 station areas' transactions before {C.SPLIT_DATE.date()} "
            f"(seeds {C.SEEDS}), calibrated with the k most recent pre-split local transactions "
            f"(Keelung: all {kee} at k = 300), and evaluated on all post-split local transactions. "
            f"Oracle level correction: {o.mape.mean():.1f} / {o.r2.mean():.2f}. Local mean at k = 0 = "
            f"mean unit price of the training station areas. Weighted retraining at k = 30 reduces "
            f"mean MAPE from {w0:.1f}% to {w30:.1f}% ({diff.mean():.1f} pp, 95% station-bootstrap CI "
            f"[{lo:.1f}, {hi:.1f}]). F3 = object-level features + distance + time, log target, "
            f"corrected by exp(mean log residual) of the calibration sample. GPBoost not estimated.")
    C.write_table(T, "Table3_few_shot_calibration", note,
                  "Table 3. Few-shot local calibration under leave-one-station-area-out + future "
                  "holdout (Taiwan; MAPE / R², macro-average across 26 station areas).")
    L.round(4).to_csv(C.TAB / "TableS_calibration_by_station.csv", index=False)


def fig5(L: pd.DataFrame, fail: dict):
    g = L[L.k >= 0].groupby(["method", "k"]).mape.mean().unstack(0)
    xs = np.arange(len(C.K_GRID))
    fig, ax = plt.subplots(1, 2, figsize=(13, 5), dpi=300)
    sty = {"Level shift": ("#1f77b4", "o", "-", "F0 + level shift"),
           "Weighted retraining (w = 10)": ("#1b9e77", "D", "-", "F0 + weighted retraining"),
           "F3 multiplicative correction": ("#d62728", "s", "-", "F3 + multiplicative correction"),
           "Local mean": ("#333333", "^", "--", "Local mean"),
           "EB shrinkage": ("#9467bd", "v", ":", "F0 + EB shrinkage")}
    for mth, (c, mk, ls, lab) in sty.items():
        ax[0].plot(xs, g.loc[C.K_GRID, mth].values, color=c, marker=mk, ls=ls, lw=2.2, ms=7, label=lab)
    ax[0].axhline(L[L.k == -1].mape.mean(), color="#1f77b4", ls=":", lw=1.8,
                  label="Oracle level correction (F0)")
    ax[0].set_title("(a) Average MAPE across 26 station areas", loc="left")
    ax[0].legend(fontsize=9.5)
    cmap = plt.get_cmap("tab20")
    w = L[L.method == "Weighted retraining (w = 10)"]
    for i, s in enumerate(C.STATIONS):
        v = w[w.station == s].set_index("k").mape.loc[C.K_GRID].values
        col = cmap(i % 20) if i < 20 else plt.get_cmap("Dark2")(i - 20)
        ax[1].plot(xs, v, color=col, marker="o", ms=3.5, lw=1.1,
                   label=s + (" (F)" if fail.get(s) else ""))
    ax[1].set_title("(b) Weighted retraining (w = 10) by station area", loc="left")
    ax[1].legend(ncol=3, fontsize=6.3, title="Held-out station (F = failure)", title_fontsize=7.5)
    for a in ax:
        a.set_xticks(xs, [str(k) for k in C.K_GRID])
        a.set_xlabel("k = most recent local transactions used for calibration")
        a.set_ylabel("MAPE (%)")
        a.grid(alpha=0.3)
    fig.tight_layout()
    for ext in ("png", "pdf"):
        fig.savefig(C.FIG / f"Fig5_few_shot_calibration.{ext}", dpi=300)
    plt.close(fig)
    print("wrote Fig5_few_shot_calibration")


if __name__ == "__main__":
    import s03_taiwan_diagnostics as S3
    L = run(force=True)
    table3(L)
    U = S3.run()
    fig5(L, dict(zip(U.station, U.fail)))
