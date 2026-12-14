**Table 1. Performance of LightGBM under validation designs that do and do not match the deployment unit.**

| Validation design                           | Taiwan R²   | Taiwan MAPE   | California R²   | California MAPE   |
|:--------------------------------------------|:------------|:--------------|:----------------|:------------------|
| Random five-fold                            | 0.91        | 12.2%         | 0.77            | 18.4%             |
| Location-grouped five-fold                  | 0.88        | 13.2%         | —               | —                 |
| Spatial-block five-fold                     | 0.82        | 17.4%         | 0.74            | 20.3%             |
| Temporal holdout (final 20%)                | 0.80        | 17.0%         | —               | —                 |
| Rolling origin (2018–2026)                  | 0.87        | 13.8%         | —               | —                 |
| Leave-one-city-out                          | -0.10       | 29.2%         | —               | —                 |
| Leave-one-group-out (station area / county) | 0.38        | 27.6%         | -0.32           | 38.6%             |
| Leave-one-group-out + future period         | 0.18        | 30.1%         | —               | —                 |

*Note.* Taiwan: feature set F0, LightGBM (300 trees, lr 0.1, 31 leaves), seeds [0, 1]; n = 299,742 transactions in 26 station areas; temporal / future test set = sales on or after 2023-04-11 (n = 59,859); spatial blocks ≈ 1 km. California: 30 held-out counties (≥ 120 block groups); blocks ≈ 10 km (0.1°). Leave-one-group-out rows are pooled over held-out units and thus weighted by unit size (three largest Taiwan station areas: 38.8% of transactions; Los Angeles: 29.3% of held-out California block groups). Unit-level LOGO mean R², median R², mean MAPE and failing units: Taiwan -0.43, -0.06, 33.8%, 13/26; California -0.81, -0.29, 33.5%, 17/30.
