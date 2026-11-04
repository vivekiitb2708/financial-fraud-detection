"""Estimate the recall trade-off for different review capacities."""
import joblib
import numpy as np
from train import ROOT, evaluate, generate, split_masks

bundle = joblib.load(ROOT / "artifacts" / "model.joblib")
X, y, days = generate()
_, validation, test = split_masks(days)
model = bundle["model"]
val_scores = model.predict_proba(X[validation])[:, 1]
test_scores = model.predict_proba(X[test])[:, 1]
candidates = np.r_[np.unique(val_scores), np.inf]
rows = []
for cap in (0.01, 0.03, 0.05):
    eligible = [t for t in candidates if np.mean(val_scores >= t) <= cap]
    threshold = min(eligible, key=lambda t: (
        np.sum((val_scores >= t) & (y[validation] == 0))
        + 25 * np.sum((val_scores < t) & (y[validation] == 1)), -t
    ))
    val_rate = np.mean(val_scores >= threshold)
    assert val_rate <= cap
    rows.append((cap, val_rate, evaluate(y[test], test_scores, threshold)))

lines = ["# Fraud review capacity", "",
         "How many simulated fraud cases can the selected model catch under different review budgets?", "",
         "| Validation cap | Validation alert rate | Test alert rate | Test precision | Test recall | Caught / actual fraud |",
         "|---|---:|---:|---:|---:|---:|"]
for cap, val_rate, r in rows:
    lines.append(f"| {cap:.0%} | {val_rate:.2%} | {r['alert_rate']:.2%} | "
                 f"{r['precision']:.1%} | {r['recall']:.1%} | {r['tp']} / {r['tp'] + r['fn']} |")
lines += ["", "Thresholds minimize FP + 25 × FN subject to the cap on validation data. "
          "The same thresholds are then evaluated on the later test window. "
          "Test alert rates can exceed validation caps. A hard review queue limit would "
          "require a separate top-K policy and its own evaluation. Costs and data are simulated."]
report = "\n".join(lines) + "\n"
(ROOT / "reports" / "CASE_STUDY.md").write_text(report, encoding="utf-8")
print(report)
