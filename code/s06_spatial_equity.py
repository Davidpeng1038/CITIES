"""Section 4.3: spatial distribution of transfer bias and valuation equity.

Fig. 4 (maps of b_g for Taiwan station areas and California counties), global
Moran's I (row-standardised k = 4 nearest neighbours, 9,999 permutations) and
the price-regressivity statistics, written to TableS_spatial_equity_stats.csv.
"""
import geopandas as gpd
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.colors import TwoSlopeNorm
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
from scipy.spatial import cKDTree
from scipy.stats import linregress, spearmanr

import common as C
import s02_california as S2
import s03_taiwan_diagnostics as S3

VMAX = 75
CMAP = plt.get_cmap("RdBu_r")
NORM = TwoSlopeNorm(0, -VMAX, VMAX)


def morans_i(xy, z, k=4, perms=9999, seed=0):
    xy, z = np.asarray(xy, float), np.asarray(z, float)
    n = len(z)
    _, nn = cKDTree(xy).query(xy, k=k + 1)
    W = np.zeros((n, n))
    for i in range(n):
        W[i, nn[i, 1:]] = 1.0 / k
    zc = z - z.mean()
    I = n / W.sum() * (zc @ W @ zc) / (zc @ zc)
    rng = np.random.default_rng(seed)
    sims = np.empty(perms)
    for p in range(perms):
        zp = rng.permutation(zc)
        sims[p] = n / W.sum() * (zp @ W @ zp) / (zp @ zp)
    pval = (np.sum(sims >= I) + 1) / (perms + 1)
    return float(I), float(pval)


def km_xy(lat, lon):
    lat, lon = np.asarray(lat), np.asarray(lon)
    return np.c_[lon * 111.32 * np.cos(np.radians(lat.mean())), lat * 110.57]


def stats(U, cu, cty):
    rows = []
    xy = km_xy(U.hub_lat, U.hub_lon)
    I, p = morans_i(xy, U.bias)
    rows.append(("Taiwan Moran's I of b_g (26 areas)", I, p))
    nm = ~U.station.isin(C.METRO_ONLY)
    I2, p2 = morans_i(xy[nm.values], U.bias[nm])
    rows.append(("Taiwan Moran's I excl. metro-only (22 areas)", I2, p2))
    cen = cty.to_crs(3310).set_index("NAME").geometry.centroid
    cxy = np.c_[cen.loc[cu.county].x, cen.loc[cu.county].y] / 1000
    I3, p3 = morans_i(cxy, cu.bias)
    rows.append((f"California Moran's I of b_g ({len(cu)} counties)", I3, p3))
    r = spearmanr(U.bias, np.log(U.mean_price))
    rows.append(("Taiwan Spearman ρ(b_g, log mean unit price)", r.statistic, r.pvalue))
    lr = linregress(np.log2(U.mean_price), U.bias / 100)
    rows.append(("Taiwan slope of b_g on log2 mean unit price (PRB analogue)", lr.slope, lr.pvalue))
    dmin = cKDTree(xy).query(xy, k=2)[0][:, 1]
    r2 = spearmanr(np.abs(U.bias), dmin)
    rows.append(("Taiwan Spearman ρ(|b_g|, km to nearest other hub)", r2.statistic, r2.pvalue))
    r3 = spearmanr(cu.bias, np.log(cu.mean_value))
    rows.append(("California Spearman ρ(b_g, log mean value)", r3.statistic, r3.pvalue))
    lr2 = linregress(np.log2(cu.mean_value), cu.bias / 100)
    rows.append(("California slope of b_g on log2 mean value", lr2.slope, lr2.pvalue))
    for flag, lab in [(True, "coastal/Bay Area"), (False, "inland")]:
        s = cu[cu.coastal_bay == flag]
        rows.append((f"California mean b_g, {lab} counties (n = {len(s)})", s.bias.mean(), np.nan))
    low = U.nsmallest(3, "mean_price")
    rows.append(("Taiwan b_g of 3 lowest-priced areas: " + ", ".join(low.station),
                 low.bias.min(), low.bias.max()))
    S = pd.DataFrame(rows, columns=["Statistic", "Value", "p-value / 2nd value"])
    S.round(4).to_csv(C.TAB / "TableS_spatial_equity_stats.csv", index=False)
    print(S.round(3).to_string())
    return I, p, I3, p3


# displaced marker positions (lon, lat) for metro clusters
TPE = ["Taipei", "Nangang", "Songshan", "Daan Forest Park", "Fu Jen University", "Banqiao"]
TCH = ["Taichung", "Wenxin Forest Park", "Songzhu"]
KHH = ["Gangshan", "Zuoying", "Kaohsiung", "Central Park"]
LABEL_OFF = {"Keelung": (0.07, 0.03, "left"), "Taoyuan": (-0.12, 0.06, "right"),
             "Yingge": (0.06, -0.07, "left"), "Hsinchu": (-0.07, 0.0, "right"),
             "Yilan": (0.07, -0.02, "left"), "Miaoli": (-0.07, 0.0, "right"),
             "Hualien": (0.07, 0.0, "left"), "Changhua": (-0.07, 0.0, "right"),
             "Yunlin": (-0.07, 0.0, "right"), "Chiayi": (-0.07, 0.0, "right"),
             "Tainan": (0.07, 0.0, "left"), "Pingtung": (0.06, -0.07, "left"),
             "Taitung": (0.07, 0.0, "left")}
DISPLACE = {"Taoyuan": (121.0, 25.06), "Yingge": (121.3, 24.97)}


def draw_unit(ax, x, y, b, fail, size=200):
    ax.scatter([x], [y], s=size, marker="o" if fail else "s", c=[CMAP(NORM(b))],
               edgecolors="black", linewidths=2.2 if fail else 0.8, zorder=5)


def fig4(U, cu, cty, I_tw, p_tw, I_ca, p_ca):
    tw = gpd.read_file(C.DATA / "geo" / "ne_10m_admin_0_countries.geojson")
    tw = tw[tw["ADMIN"] == "Taiwan"]
    fig = plt.figure(figsize=(12.5, 10), dpi=300)
    ax = fig.add_axes([0.0, 0.2, 0.5, 0.75])
    bx = fig.add_axes([0.5, 0.2, 0.5, 0.74])
    tw.plot(ax=ax, color="#e8e8e8", edgecolor="#999999", lw=0.4)
    ax.set_xlim(119.15, 122.6); ax.set_ylim(21.85, 26.05); ax.set_aspect(1.1); ax.axis("off")
    ax.set_title("(a) Taiwan: 26 station areas", loc="left", fontsize=13)
    u = U.set_index("station")
    for s in C.STATIONS:
        if s in TPE + TCH + KHH:
            continue
        r = u.loc[s]
        x, y = DISPLACE.get(s, (r.hub_lon, r.hub_lat))
        draw_unit(ax, x, y, r.bias, r.fail)
        dx, dy, ha = LABEL_OFF.get(s, (0.07, 0.0, "left"))
        ax.text(x + dx, y + dy, s, ha=ha, va="center", fontsize=10)
    # Taipei metro row
    ax.text(120.95, 25.55, "Taipei metro", ha="right", va="center", fontsize=10)
    for i, s in enumerate(TPE):
        r = u.loc[s]; x, y = 121.05 + i * 0.2, 25.55
        ax.plot([x, r.hub_lon], [y, r.hub_lat], color="#888888", lw=0.6, zorder=3)
        ax.plot(r.hub_lon, r.hub_lat, "o", color="#333333", ms=2.2, zorder=4)
        draw_unit(ax, x, y, r.bias, r.fail, 150)
        ax.text(x - 0.03, y + 0.08, C.short(s), rotation=45, fontsize=8.5,
                ha="left", va="bottom")
    for title, group, y0, x0 in [("Taichung metro", TCH, 24.38, 119.85),
                                 ("Kaohsiung metro", KHH, 22.95, 119.7)]:
        ax.text(x0 - 0.35, y0 + 0.17, title, ha="left", va="center", fontsize=10)
        for i, s in enumerate(group):
            r = u.loc[s]; x, y = x0, y0 - i * 0.17
            ax.plot([x, r.hub_lon], [y, r.hub_lat], color="#888888", lw=0.6, zorder=3)
            ax.plot(r.hub_lon, r.hub_lat, "o", color="#333333", ms=2.2, zorder=4)
            draw_unit(ax, x, y, r.bias, r.fail, 130)
            ax.text(x - 0.08, y, C.short(s), ha="right", va="center", fontsize=9)
    ax.text(119.2, 21.95, f"Moran's I = {I_tw:.2f} (p = {p_tw:.2f})", fontsize=9.5)

    c = cty.merge(cu, left_on="NAME", right_on="county", how="left")
    c[c.county.isna()].plot(ax=bx, color="#efefef", edgecolor="#b0b0b0", lw=0.4)
    h = c[c.county.notna()]
    h.plot(ax=bx, color=[CMAP(NORM(v)) for v in h.bias], edgecolor="#444444", lw=0.5)
    h[h.fail.astype(bool)].boundary.plot(ax=bx, color="black", lw=1.8)
    bx.set_title(f"(b) California: {len(cu)} held-out counties", loc="center", fontsize=13)
    bx.axis("off"); bx.set_aspect(1.2)
    bx.text(0.02, 0.02, f"Moran's I = {I_ca:.2f} (p = {p_ca:.3f})", transform=bx.transAxes,
            fontsize=9.5)
    cax = fig.add_axes([0.12, 0.13, 0.76, 0.022])
    sm = plt.cm.ScalarMappable(norm=NORM, cmap=CMAP)
    cb = fig.colorbar(sm, cax=cax, orientation="horizontal", ticks=range(-60, 61, 20))
    cb.set_label("Leave-one-group-out mean signed error (ŷ − y)/y (%):\n"
                 "blue = underestimated (ŷ < y), red = overestimated (ŷ > y)", fontsize=11)
    hd = [Line2D([], [], marker="o", ls="", mfc="white", mec="black", mew=2.2, ms=12,
                 label="Failing unit (thick outline)"),
          Line2D([], [], marker="s", ls="", mfc="white", mec="black", mew=0.8, ms=10,
                 label="Non-failing unit"),
          Patch(fc="#e0e0e0", ec="none", label="Not held out (California)")]
    fig.legend(handles=hd, loc="lower center", ncol=3, frameon=False, fontsize=11,
               bbox_to_anchor=(0.5, 0.0))
    for ext in ("png", "pdf"):
        fig.savefig(C.FIG / f"Fig4_spatial_bias_maps.{ext}", dpi=300)
    plt.close(fig)
    print("wrote Fig4_spatial_bias_maps")


def run():
    U = S3.run()
    _, cu = S2.run()
    cty = C.ca_counties()
    I_tw, p_tw, I_ca, p_ca = stats(U, cu, cty)
    fig4(U, cu, cty, I_tw, p_tw, I_ca, p_ca)


if __name__ == "__main__":
    run()
