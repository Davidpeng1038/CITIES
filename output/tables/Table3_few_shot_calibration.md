**Table 3. Few-shot local calibration under leave-one-station-area-out + future holdout (Taiwan; MAPE / R², macro-average across 26 station areas).**

| Method                       | k = 0        | k = 10       | k = 30       | k = 100      | k = 300      |
|:-----------------------------|:-------------|:-------------|:-------------|:-------------|:-------------|
| Level shift                  | 30.8 / -0.60 | 21.1 / 0.13  | 20.6 / 0.14  | 20.4 / 0.15  | 20.1 / 0.21  |
| EB shrinkage                 | 30.8 / -0.60 | 20.9 / 0.14  | 20.5 / 0.15  | 20.4 / 0.15  | 20.1 / 0.21  |
| Weighted retraining (w = 10) | 30.8 / -0.60 | 20.9 / 0.14  | 19.5 / 0.21  | 18.5 / 0.25  | 17.8 / 0.29  |
| F3 multiplicative correction | 41.3 / -1.73 | 27.6 / -0.39 | 26.9 / -0.31 | 26.3 / -0.28 | 26.3 / -0.25 |
| Local mean                   | 44.1 / -1.67 | 27.3 / -0.28 | 27.0 / -0.29 | 26.9 / -0.26 | 27.1 / -0.31 |

*Note.* Models trained on the other 25 station areas' transactions before 2023-04-11 (seeds [0, 1]), calibrated with the k most recent pre-split local transactions (Keelung: all 227 at k = 300), and evaluated on all post-split local transactions. Oracle level correction: 20.1 / 0.36. Local mean at k = 0 = mean unit price of the training station areas. Weighted retraining at k = 30 reduces mean MAPE from 30.8% to 19.5% (11.3 pp, 95% station-bootstrap CI [7.1, 15.9]). F3 = object-level features + distance + time, log target, corrected by exp(mean log residual) of the calibration sample. GPBoost not estimated.
