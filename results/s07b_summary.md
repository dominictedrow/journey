**Verdict (pre-registered reading):** a null at every series, and the oracle does not clear the margin at any of them

The DM test is two-sided: a small BH p with a negative improvement means the model is significantly *worse* than the bar, and it does not count (D-051).

| series | h | model | WAPE model | WAPE bar | improvement % | 90% CI % | BH p (family) | SPA p | placebo p | skill |
|---|---|---|---|---|---|---|---|---|---|---|
| bab_el_mandeb | 2 | gbm_exog | 11.08 | 5.46 | -102.9 | [-146.9, -58.9] | 0.001 | 0.864 | 0.8571 | no |
| bab_el_mandeb | 2 | sarimax_exog | 11.06 | 5.46 | -102.4 | [-137.2, -67.7] | 0.000 | 0.864 | 0.1194 | no |
| bab_el_mandeb | 4 | gbm_exog | 14.62 | 6.81 | -114.6 | [-170.4, -58.8] | 0.003 | 0.728 | 0.6667 | no |
| bab_el_mandeb | 4 | sarimax_exog | 21.20 | 6.81 | -211.2 | [-325.3, -97.0] | 0.006 | 0.728 | 0.8756 | no |
| bosporus | 2 | gbm_exog | 8.34 | 7.43 | -12.2 | [-19.2, -5.1] | 0.009 | 0.649 | 0.2857 | no |
| bosporus | 2 | sarimax_exog | 8.50 | 7.43 | -14.4 | [-26.1, -2.6] | 0.053 | 0.649 | 0.0149 | no |
| bosporus | 4 | gbm_exog | 8.71 | 7.94 | -9.6 | [-18.8, -0.5] | 0.087 | 0.963 | 0.0476 | no |
| bosporus | 4 | sarimax_exog | 10.69 | 7.94 | -34.6 | [-49.4, -19.8] | 0.001 | 0.963 | 0.0896 | no |
| cape | 2 | gbm_exog | 10.23 | 6.43 | -59.2 | [-85.3, -33.1] | 0.001 | 0.676 | 0.7619 | no |
| cape | 2 | sarimax_exog | 11.52 | 6.43 | -79.3 | [-100.7, -57.9] | 0.000 | 0.676 | 0.5821 | no |
| cape | 4 | gbm_exog | 11.25 | 7.63 | -47.5 | [-73.4, -21.5] | 0.006 | 0.760 | 0.2857 | no |
| cape | 4 | sarimax_exog | 15.97 | 7.63 | -109.3 | [-174.1, -44.6] | 0.010 | 0.760 | 0.5174 | no |
| gibraltar | 2 | gbm_exog | 4.12 | 3.75 | -9.9 | [-17.3, -2.4] | 0.038 | 0.377 | 0.1429 | no |
| gibraltar | 2 | sarimax_exog | 4.27 | 3.75 | -14.1 | [-22.8, -5.4] | 0.012 | 0.377 | 0.0299 | no |
| gibraltar | 4 | gbm_exog | 4.62 | 4.07 | -13.5 | [-24.6, -2.5] | 0.053 | 0.046 | 0.2857 | no |
| gibraltar | 4 | sarimax_exog | 7.06 | 4.07 | -73.6 | [-134.7, -12.5] | 0.055 | 0.046 | 0.5572 | no |
| malacca | 2 | gbm_exog | 3.71 | 2.93 | -26.5 | [-40.0, -13.1] | 0.003 | 0.516 | 0.1905 | no |
| malacca | 2 | sarimax_exog | 4.05 | 2.93 | -38.0 | [-55.1, -20.9] | 0.001 | 0.516 | 0.0299 | no |
| malacca | 4 | gbm_exog | 4.49 | 3.13 | -43.7 | [-69.2, -18.3] | 0.010 | 0.766 | 0.2381 | no |
| malacca | 4 | sarimax_exog | 7.77 | 3.13 | -148.6 | [-248.6, -48.6] | 0.022 | 0.766 | 0.2886 | no |
