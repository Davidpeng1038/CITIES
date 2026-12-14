"""Table 1: performance under validation designs that do / do not match the
deployment unit (Taiwan and California), plus unit-level LOGO summaries."""
import numpy as np
import pandas as pd

import common as C
import s01_taiwan_predictions as S1
import s02_california as S2
import s03_taiwan_diagnostics as S3


def run():
    d, P = C.load_taiwan(), S1.run()
    y = d["unit_price"].values
    post = (d["date"] >= C.SPLIT_DATE).values

    def tw(col, mask=None):
        m = P[col].notna().values if mask is None else mask
        return C.r2(y[m], P[col].values[m]), C.mape(y[m], P[col].values[m])

    cp, cu = S2.run()
    cy = cp["y"].values

    def ca(col):
        m = cp[col].notna().values
        return C.r2(cy[m], cp[col].values[m]), C.mape(cy[m], cp[col].values[m])

    rows = [("Random five-fold", tw("random"), ca("random")),
            ("Location-grouped five-fold", tw("locgroup"), None),
            ("Spatial-block five-fold", tw("block"), ca("block")),
            ("Temporal holdout (final 20%)", tw("temporal"), None),
            ("Rolling origin (2018–2026)", tw("rolling"), None),
            ("Leave-one-city-out", tw("loco_city"), None),
            ("Leave-one-group-out (station area / county)", tw("losao"), ca("logo")),
            ("Leave-one-group-out + future period", tw("losao_future_model", post), None)]
    fmt = lambda v, k: "—" if v is None else (f"{v[0]:.2f}" if k == 0 else f"{v[1]:.1f}%")
    T = pd.DataFrame({"Validation design": [r[0] for r in rows],
                      "Taiwan R²": [fmt(r[1], 0) for r in rows],
                      "Taiwan MAPE": [fmt(r[1], 1) for r in rows],
                      "California R²": [fmt(r[2], 0) for r in rows],
                      "California MAPE": [fmt(r[2], 1) for r in rows]})
    U = S3.run()
    top3 = d["station"].value_counts().iloc[:3].sum() / len(d) * 100
    big = cu.sort_values("n").iloc[-1]
    note = (f"Taiwan: feature set F0, LightGBM (300 trees, lr 0.1, 31 leaves), seeds {C.SEEDS}; "
            f"n = {len(d):,} transactions in 26 station areas; temporal / future test set = sales on "
            f"or after {C.SPLIT_DATE.date()} (n = {post.sum():,}); spatial blocks ≈ 1 km. "
            f"California: {len(cu)} held-out counties (≥ {C.CA_MIN_N} block groups); blocks ≈ 10 km "
            f"(0.1°). Leave-one-group-out rows are pooled over held-out units and thus weighted by "
            f"unit size (three largest Taiwan station areas: {top3:.1f}% of transactions; "
            f"{big.county}: {big.n / cu.n.sum() * 100:.1f}% of held-out California block groups). "
            f"Unit-level LOGO mean R², median R², mean MAPE and failing units: Taiwan "
            f"{U.r2_losao.mean():.2f}, {U.r2_losao.median():.2f}, {U.mape_losao.mean():.1f}%, "
            f"{int(U.fail.sum())}/26; California {cu.r2.mean():.2f}, {cu.r2.median():.2f}, "
            f"{cu.mape.mean():.1f}%, {int(cu.fail.sum())}/{len(cu)}.")
    C.write_table(T, "Table1_validation_designs", note,
                  "Table 1. Performance of LightGBM under validation designs that do and do not "
                  "match the deployment unit.")
    cu.round(4).to_csv(C.TAB / "TableS6_california_county_diagnostics.csv", index=False)


if __name__ == "__main__":
    run()
