"""Shared configuration, data loading and helpers for the DMV paper outputs.

Paper: "Can Housing Price Models Be Transferred to New Rail Station Areas?
Deployment-Matched Validation, Local Calibration and Valuation Equity" (V3.1).

All scripts read raw data from ``data/`` and write to ``output/figures`` and
``output/tables``; expensive model predictions are cached in ``output/cache``.
"""
from __future__ import annotations

import csv
import os
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data"
OUT = ROOT / "output"
FIG = OUT / "figures"
TAB = OUT / "tables"
CACHE = OUT / "cache"
for _p in (FIG, TAB, CACHE):
    _p.mkdir(parents=True, exist_ok=True)

# ---------------------------------------------------------------- settings
SEEDS = [int(s) for s in os.environ.get("DMV_SEEDS", "0,1").split(",")]
N_JOBS = int(os.environ.get("DMV_THREADS", str(os.cpu_count() or 2)))
LGB_PARAMS = dict(n_estimators=300, learning_rate=0.1, num_leaves=31,
                  subsample=0.8, subsample_freq=1, colsample_bytree=0.8,
                  min_child_samples=20, verbose=-1, n_jobs=N_JOBS)
SPLIT_DATE = pd.Timestamp("2023-04-11")      # last 20% of date-sorted sales
DATE_MIN, DATE_MAX = pd.Timestamp("2012-08-01"), pd.Timestamp("2026-05-31")
MIN_UNIT_PRICE = 10_000                      # NT$/m2
MAX_DIST_KM = 10.0
# gate parameters (Section 3.3)
TAU, C_OBS, K_MIN, A_MIN, R_MAX, M_VAL, W_RETRAIN = 0.20, 0.75, 30, 0.90, 0.20, 10, 10
K_GRID = [0, 10, 30, 100, 300]

# Station order used in Table 2 / Fig. 5 (last four = metro-only areas)
STATIONS = ["Taipei", "Nangang", "Banqiao", "Hsinchu", "Miaoli", "Taichung",
            "Tainan", "Zuoying", "Keelung", "Yilan", "Hualien", "Taitung",
            "Pingtung", "Songshan", "Songzhu", "Kaohsiung", "Gangshan", "Yingge",
            "Taoyuan", "Changhua", "Yunlin", "Chiayi", "Fu Jen University",
            "Daan Forest Park", "Wenxin Forest Park", "Central Park"]
METRO_ONLY = STATIONS[-4:]

NUM_F2 = ["land_area", "floor", "bedrooms", "living_rooms", "parking",
          "building_area", "building_age"]
NUM_LOC = ["dist_km", "dens_500", "dens_1000", "dens_1500"]
CAT_F0 = ["city", "district", "station"]
TIME = ["t_month"]
F0 = CAT_F0 + NUM_LOC + TIME + NUM_F2       # full feature set
F2 = NUM_F2                                  # object-level features only
F3 = NUM_F2 + ["dist_km"] + TIME             # no station-level variables (log target)


HUB_FIX = {  # (lat, lon) of the hub station
    "Keelung": (25.1319, 121.7389),   # TRA Keelung
    "Yilan": (24.7546, 121.7584),     # TRA Yilan
    "Hualien": (23.9929, 121.6013),   # TRA Hualien
    "Taitung": (22.7934, 121.1233),   # TRA Taitung
    "Pingtung": (22.6694, 120.4862),  # TRA Pingtung
    "Tainan": (22.9248, 120.2855),    # THSR Tainan (Guiren)
}


def _num(x: str) -> float:
    x = (x or "").replace(",", "").strip()
    try:
        return float(x)
    except ValueError:
        return np.nan


def _floor(x: str) -> float:
    """'6,7' -> 6 ; 'B1' etc. -> NaN."""
    parts = [p for p in str(x).replace("、", ",").split(",") if p.strip()]
    vals = [_num(p) for p in parts]
    vals = [v for v in vals if np.isfinite(v)]
    return min(vals) if vals else np.nan


def haversine_km(lat1, lon1, lat2, lon2):
    lat1, lon1, lat2, lon2 = map(np.radians, (lat1, lon1, lat2, lon2))
    a = (np.sin((lat2 - lat1) / 2) ** 2
         + np.cos(lat1) * np.cos(lat2) * np.sin((lon2 - lon1) / 2) ** 2)
    return 6371.0088 * 2 * np.arcsin(np.sqrt(a))


def load_taiwan(verbose: bool = True, raw: bool = False) -> pd.DataFrame:
    """Parse the transaction file, repairing the 68k column-shifted rows.

    Shifted rows (Fu Jen Univ., Daan F.P., Wenxin F.P., Central Park, ...)
    carry an extra field after ``Floor`` and no ``Station Distance``; the
    distance is recomputed with the haversine formula.
    """
    pq = CACHE / "taiwan_clean.parquet"
    if pq.exists() and not raw:
        return pd.read_parquet(pq)
    rows = []
    with open(DATA / "housing_price_cleaned_eng_1208.csv", encoding="utf-8-sig") as f:
        r = csv.reader(f)
        next(r)
        for x in r:
            if "Station" in x[12]:
                land, flr, bed, liv, tp, up, park, area, date, age, st, la1, lo1, la2, lo2, dist = (
                    x[2], x[3], x[4], x[5], x[6], x[7], x[8], x[9], x[10], x[11], x[12],
                    x[13], x[14], x[15], x[16], x[17])
                shifted = False
            elif "Station" in x[13]:
                land, flr, bed, liv, tp, up, park, area, date, age, st, la1, lo1, la2, lo2 = (
                    x[2], x[3], x[5], x[6], x[7], x[8], x[9], x[10], x[11], x[12], x[13],
                    x[14], x[15], x[16], x[17])
                dist, shifted = "", True
            else:
                continue
            rows.append((x[0], x[1], _num(land), _floor(flr), _num(bed), _num(liv), _num(tp),
                         _num(up), _num(park), _num(area), date, _num(age),
                         st.strip().replace(" Station", ""), _num(la1), _num(lo1),
                         _num(la2), _num(lo2), _num(dist), shifted))
    d = pd.DataFrame(rows, columns=[
        "city", "district", "land_area", "floor", "bedrooms", "living_rooms",
        "total_price", "unit_price", "parking", "building_area", "date_str",
        "building_age", "station", "hub_lat", "hub_lon", "lat", "lon", "dist_km", "shifted"])
    d["date"] = pd.to_datetime(d["date_str"], format="%Y/%m/%d", errors="coerce")
    # Hub coordinates in the source file are wrong for six station areas
    # (distances of 30-50 km); replace them with the station locations.
    for st, (la, lo) in HUB_FIX.items():
        m = d["station"] == st
        d.loc[m, "hub_lat"], d.loc[m, "hub_lon"] = la, lo
    d["dist_km"] = haversine_km(d.hub_lat, d.hub_lon, d.lat, d.lon)
    if raw:
        return d
    n0 = len(d)
    keep = (d["unit_price"] >= MIN_UNIT_PRICE) & d["dist_km"].le(MAX_DIST_KM) \
        & d["date"].between(DATE_MIN, DATE_MAX) & d["station"].isin(STATIONS) \
        & d["lat"].between(21.5, 25.5) & d["lon"].between(119.0, 122.5)
    d = d[keep].copy()
    # binary parking indicator (a few rows carry prices in this field)
    d["parking"] = (d["parking"] > 0).astype(float)
    dens = pd.read_csv(DATA / "TR_shops_density_1208.csv")
    dens.columns = ["station", "dens_500", "dens_1000", "dens_1500"]
    dens["station"] = dens["station"].str.strip().str.replace(" Station", "", regex=False)
    d = d.merge(dens, on="station", how="left")
    d["t_month"] = (d["date"].dt.year - 2012) * 12 + d["date"].dt.month
    for c in CAT_F0:
        d[c] = pd.Categorical(d[c])
    d = d.sort_values("date", kind="mergesort").reset_index(drop=True)
    if verbose:
        print(f"Taiwan: {n0:,} parsed -> {len(d):,} kept; {d.station.nunique()} station areas")
    d.to_parquet(pq)
    return d


# ------------------------------------------------------------ California
CA_FIPS_NAME = None


def load_california(verbose: bool = True) -> pd.DataFrame:
    """1990 block groups, censored/missing removed, county by point-in-polygon."""
    pq = CACHE / "california_clean.parquet"
    if pq.exists():
        return pd.read_parquet(pq)
    import geopandas as gpd
    d = pd.read_csv(DATA / "California_Housing_Dataset.csv")
    n0 = len(d)
    d = d.dropna()
    d = d[d.median_house_value < 500001].copy()   # top-coded values
    cty = ca_counties()
    pts = gpd.GeoDataFrame(d, geometry=gpd.points_from_xy(d.longitude, d.latitude), crs=4326)
    j = gpd.sjoin(pts, cty[["NAME", "geometry"]], how="left", predicate="within")
    j = j[~j.index.duplicated()]
    miss = j["NAME"].isna()
    if miss.any():   # coastal points just outside polygons -> nearest county
        near = gpd.sjoin_nearest(pts[miss].to_crs(3310), cty[["NAME", "geometry"]].to_crs(3310))
        near = near[~near.index.duplicated()]
        j.loc[miss, "NAME"] = near["NAME"]
    d["county"] = j["NAME"].values
    d["rooms_per_hh"] = d.total_rooms / d.households
    d["bedrooms_per_room"] = d.total_bedrooms / d.total_rooms
    d["pop_per_hh"] = d.population / d.households
    d["ocean_proximity"] = pd.Categorical(d["ocean_proximity"])
    d["county_c"] = pd.Categorical(d["county"])
    d = d.reset_index(drop=True)
    if verbose:
        print(f"California: {n0:,} -> {len(d):,} block groups; {d.county.nunique()} counties")
    d.to_parquet(pq)
    return d


# Analogue of Taiwan F0: block-group attributes + county identifier (no
# coordinates); the held-out county's identifier is unseen in training.
CA_FEATURES = ["housing_median_age", "total_rooms", "total_bedrooms", "population",
               "households", "median_income", "ocean_proximity", "rooms_per_hh",
               "bedrooms_per_room", "pop_per_hh", "county_c"]
CA_MIN_N = 120


def ca_counties():
    import _plotly_geo
    import geopandas as gpd
    p = Path(_plotly_geo.__file__).parent / "package_data" / "cb_2016_us_county_500k.shp"
    g = gpd.read_file(p)
    g = g.set_crs(4269, allow_override=True) if g.crs is None else g
    return g[g["STATEFP"] == "06"].to_crs(4326).reset_index(drop=True)


# ----------------------------------------------------------------- metrics
def mape(y, p):
    y, p = np.asarray(y, float), np.asarray(p, float)
    return float(np.mean(np.abs(p - y) / y) * 100)


def r2(y, p):
    y, p = np.asarray(y, float), np.asarray(p, float)
    ss = np.sum((y - y.mean()) ** 2)
    return float(1 - np.sum((p - y) ** 2) / ss) if ss > 0 else np.nan


def bias(y, p):
    y, p = np.asarray(y, float), np.asarray(p, float)
    return float(np.mean((p - y) / y) * 100)


def fit_lgb(X, y, seed, weight=None, cat="auto"):
    import lightgbm as lgb
    m = lgb.LGBMRegressor(random_state=seed, **LGB_PARAMS)
    m.fit(X, y, sample_weight=weight, categorical_feature=cat)
    return m


def predict_seeds(Xtr, ytr, Xte, weight=None, seeds=None, log_target=False):
    """Average prediction over seeds (paper: two seeds)."""
    seeds = SEEDS if seeds is None else seeds
    out = np.zeros(len(Xte))
    for s in seeds:
        m = fit_lgb(Xtr, np.log(ytr) if log_target else ytr, s, weight)
        p = m.predict(Xte)
        out += np.exp(p) if log_target else p
    return out / len(seeds)


def short(name: str) -> str:
    return {"Fu Jen University": "Fu Jen Univ.", "Daan Forest Park": "Daan F.P.",
            "Wenxin Forest Park": "Wenxin F.P."}.get(name, name)


def write_table(df: pd.DataFrame, stem: str, note: str = "", title: str = ""):
    """CSV + Markdown (with title and note) for each table."""
    df.to_csv(TAB / f"{stem}.csv", index=False, encoding="utf-8-sig")
    md = (f"**{title}**\n\n" if title else "") + df.to_markdown(index=False, disable_numparse=True)
    if note:
        md += f"\n\n*Note.* {note}\n"
    (TAB / f"{stem}.md").write_text(md, encoding="utf-8")
    print(f"wrote {stem}.csv/.md")
