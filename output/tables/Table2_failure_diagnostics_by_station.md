**Table 2. Failure diagnostics by held-out station area (Taiwan, LightGBM F0).**

| Station area   | MAPE (%) random → LOSAO   | Bench. MAPE⁰ (%)   | LOSAO R²   | AOA (%) / adv. AUC   | Bias / probe / post-split (%)   | MAE reduction (%) / ρ   |
|:---------------|:--------------------------|:-------------------|:-----------|:---------------------|:--------------------------------|:------------------------|
| Taipei         | 16.4 → 25.9               | 60.3               | -0.15 (F)  | 73.1 / 0.900         | -13.5 / +4.7 / -23.7            | 18.0 / 0.48             |
| Nangang        | 15.6 → 25.5               | 49.7               | 0.24       | 73.4 / 0.936         | +19.3 / +8.7 / +6.5             | 10.6 / 0.66             |
| Banqiao        | 14.6 → 45.0               | 39.0               | -1.16 (F)  | 89.6 / 0.868         | -35.8 / -41.4 / -44.1           | 51.3 / 0.60             |
| Hsinchu        | 11.4 → 23.8               | 39.9               | 0.06       | 87.8 / 0.873         | -20.0 / -37.3 / -41.5           | 20.1 / 0.83             |
| Miaoli         | 11.8 → 31.3               | 80.7               | -0.56 (F)  | 88.6 / 0.990         | +30.6 / +48.7 / +11.9           | 45.3 / 0.79             |
| Taichung       | 9.1 → 19.2                | 59.5               | 0.53       | 96.4 / 0.958         | +17.6 / +16.2 / +4.8            | 34.7 / 0.88             |
| Tainan         | 8.6 → 18.9                | 50.9               | 0.65       | 98.7 / 0.989         | +13.7 / +2.9 / -8.3             | 16.6 / 0.88             |
| Zuoying        | 14.0 → 18.1               | 69.1               | 0.60       | 87.3 / 0.898         | +3.5 / -2.6 / -12.7             | -0.2 / 0.80             |
| Keelung        | 16.4 → 28.3               | 43.0               | -0.45 (F)  | 81.2 / 0.955         | -26.2 / -26.5 / -33.5           | 42.8 / 0.76             |
| Yilan          | 13.5 → 25.3               | 66.5               | 0.34       | 85.5 / 0.967         | +18.7 / +25.5 / +8.9            | 16.2 / 0.70             |
| Hualien        | 11.5 → 21.2               | 61.9               | 0.03       | 89.1 / 0.949         | +16.9 / +27.9 / +18.1           | 16.6 / 0.68             |
| Taitung        | 15.9 → 41.1               | 112.7              | -0.74 (F)  | 71.2 / 0.982         | +39.6 / +47.2 / +35.3           | 38.9 / 0.71             |
| Pingtung       | 15.2 → 54.7               | 140.4              | -0.55 (F)  | 87.3 / 0.980         | +54.4 / +45.8 / +38.6           | 62.4 / 0.84             |
| Songshan       | 16.4 → 32.1               | 59.6               | -0.38 (F)  | 61.3 / 0.942         | -19.8 / -21.5 / -25.0           | 17.0 / 0.52             |
| Songzhu        | 10.0 → 16.7               | 51.4               | 0.43       | 95.2 / 0.843         | -9.9 / -20.6 / -23.3            | 11.1 / 0.86             |
| Kaohsiung      | 11.8 → 16.2               | 65.2               | 0.71       | 87.1 / 0.888         | +4.5 / -0.0 / -14.6             | -0.6 / 0.85             |
| Gangshan       | 13.7 → 43.1               | 114.0              | 0.18       | 90.1 / 0.974         | +42.0 / +23.1 / +12.5           | 51.8 / 0.83             |
| Yingge         | 9.3 → 48.8                | 47.8               | -1.93 (F)  | 94.4 / 0.958         | +48.8 / +37.8 / +23.4           | 73.6 / 0.77             |
| Taoyuan        | 11.7 → 19.8               | 51.6               | 0.38       | 93.0 / 0.825         | -12.2 / +1.9 / -17.2            | 14.9 / 0.85             |
| Changhua       | 22.4 → 86.5               | 172.3              | -2.56 (F)  | 17.2 / 0.997         | +86.0 / +69.3 / +68.8           | 64.4 / 0.69             |
| Yunlin         | 14.3 → 59.5               | 118.7              | -2.74 (F)  | 87.7 / 0.982         | +59.5 / +69.4 / +39.3           | 62.0 / 0.72             |
| Chiayi         | 10.5 → 45.4               | 87.2               | -0.74 (F)  | 83.1 / 0.994         | +44.9 / +36.8 / +16.2           | 66.2 / 0.80             |
| Fu Jen Univ.   | 12.5 → 45.0               | 25.7               | -2.29 (F)  | 84.4 / 0.852         | -44.0 / -42.5 / -45.8           | 62.5 / 0.62             |
| Daan F.P.      | 19.3 → 49.0               | 65.8               | -1.64 (F)  | 55.0 / 0.910         | -44.0 / -45.3 / -47.6           | 54.8 / 0.60             |
| Wenxin F.P.    | 11.8 → 24.3               | 43.7               | 0.13       | 84.7 / 0.862         | -17.5 / -20.1 / -24.8           | 29.4 / 0.80             |
| Central Park   | 12.6 → 15.5               | 45.2               | 0.35       | 77.4 / 0.972         | +1.2 / -1.9 / -5.3              | -0.4 / 0.65             |

*Note.* (F) = failure (LOSAO R² ≤ 0 or MAPE ≥ Bench. MAPE⁰). Bench. MAPE⁰ = MAPE of predicting each transaction by the mean unit price of the other 25 station areas. AOA = share of transactions inside the area of applicability of object-level (F2) features. Bias = full-period LOSAO mean signed error (ŷ − y)/y; probe = the same for the 30 most recent pre-split local transactions; post-split = all later local transactions (probe and post-split use models trained on the other station areas before 2023-04-11). MAE reduction = after removing the station-area mean residual (oracle); ρ = within-station Spearman correlation. Last four rows: metro-only areas. Failing areas: 13/26; station-level mean R² = -0.43 (median -0.06); mean LOSAO MAPE = 33.8%.
