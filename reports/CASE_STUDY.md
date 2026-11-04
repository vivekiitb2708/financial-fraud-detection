# Fraud review capacity

How many simulated fraud cases can the selected model catch under different review budgets?

| Validation cap | Validation alert rate | Test alert rate | Test precision | Test recall | Caught / actual fraud |
|---|---:|---:|---:|---:|---:|
| 1% | 0.87% | 0.73% | 47.7% | 22.6% | 21 / 93 |
| 3% | 2.63% | 2.38% | 26.6% | 40.9% | 38 / 93 |
| 5% | 4.91% | 4.01% | 19.9% | 51.6% | 48 / 93 |

Thresholds minimize FP + 25 × FN subject to the cap on validation data. The same thresholds are then evaluated on the later test window. Test alert rates can exceed validation caps. A hard review queue limit would require a separate top-K policy and its own evaluation. Costs and data are simulated.
