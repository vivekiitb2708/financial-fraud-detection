# Financial Fraud Detection Lab

[![Python Tests](https://github.com/vivekiitb2708/financial-fraud-detection/actions/workflows/tests.yml/badge.svg)](https://github.com/vivekiitb2708/financial-fraud-detection/actions/workflows/tests.yml)

A reproducible machine-learning evaluation project using **30,000 simulated transactions**. Compares logistic regression and random forest with a no-alert baseline and a fixed heuristic, then demonstrates the selected model in an optional local Streamlit app.

**AI-assisted learning project. All data and labels are synthetic. Not a real fraud detector, financial service or client engagement.** The implementation and simulated data were generated for this learning project. Scores and performance cannot be generalized to real transactions.

## Case study

**Review capacity changes what the model catches.** Increasing the validation alert cap from 1% to 5% raised held-out recall from 22.6% to 51.6%, while precision fell from 47.7% to 19.9%. The thresholds were chosen on validation data and applied to a later test window.

[Read the analysis and limitations](reports/CASE_STUDY.md). Reproduce with `python train.py` then `python case_study.py`.

![Precision–recall comparison](reports/precision_recall.svg)

## Quick start

Tested with Python 3.12. Use an isolated environment, then run from this folder:

```bash
python -m venv .venv
# Windows PowerShell: .venv\Scripts\Activate.ps1
# macOS/Linux: source .venv/bin/activate
python -m pip install -r requirements.txt
python train.py
python -m unittest -v
```

The script overwrites generated reports and local model/data artifacts. Training is CPU-only and typically takes seconds to a few minutes depending on the machine. See [results](reports/RESULTS.md) and [metrics](reports/metrics.json).

### Optional local demo

```bash
python -m pip install streamlit
python -m streamlit run app.py
```

Run training first. The app loads only the locally generated `artifacts/model.joblib`, accepts example input and displays an uncalibrated score and threshold decision. Never load untrusted pickle/joblib model files. **The app is not deployed to a public live URL.**

## Evaluation design

1. Generate events ordered across 180 simulated days, with six prediction-time features and stochastic labels.
2. Train on days 0–107, select model/threshold on 108–143, and evaluate on 144–179.
3. Fit the logistic scaler and model only on training data; random forest needs no scaling.
4. Choose each threshold and the final model using validation cost: **FP + 25 × FN**. These arbitrary costs illustrate a trade-off; they are not money lost.
5. Freeze the model choice before inspecting test results. Report both models and baselines without switching to a test winner.
6. Report precision, recall, average precision (AP), ROC-AUC, confusion counts, alert rate and assumed cost. No claim of 99.6% recall or real money saved.

Average precision is scikit-learn's weighted precision–recall summary, not trapezoidal PR-AUC. A constant-score baseline has AP equal to held-out prevalence. No-alert precision is reported as zero when no positives are predicted.

![Confusion matrix](reports/confusion_matrix.svg)
## Interactive Fraud Detection Dashboard

A Streamlit interface demonstrating transaction scoring
using a machine learning model trained on synthetic data.

### Example 1 — No Alert

![Low Risk Transaction](fraud-no-alert.png)

- Transaction amount: $75
- Model score: 0.003
- Decision threshold: 0.060
- Outcome: No alert

### Example 2 — Flag for Review

![High Risk Transaction](fraud-flag-review.png)

- Transaction amount: $8,500
- Model score: 0.415
- Decision threshold: 0.060
- Outcome: Flag for review

### Launch the Dashboard

```bash
python -m pip install -r requirements.txt
python -m pip install streamlit
python train.py
python -m streamlit run app.py
```

All transactions are simulated. Model scores are
uncalibrated and are not real-world fraud probabilities.
This application is for educational purposes only.
## Features

| Feature | Definition |
|---|---|
| log_amount | log(1 + illustrative USD transaction amount) |
| hour | Transaction hour, 0–23 |
| distance_km | Simulated distance from usual location |
| prior_transactions_1h | Count of prior transactions in the last hour |
| new_device | Simulated 0/1 new-device flag |
| account_age_days | Simulated account age |

The simulator assumes all six values exist at prediction time. The hidden probability used to draw labels is never passed to the model. Labels are probabilistic, leaving irreducible error. Simulator logic is documented in train.py; all patterns arise from these assumptions.

## Files

- `train.py`: generator, temporal split, validation selection, test evaluation and charts.
- `app.py`: optional local interactive demo.
- `test_model.py`: deterministic generation, temporal boundaries, metrics and threshold tests.
- `requirements.txt`: tested training dependencies.
- `reports/`: completed evaluation results and SVG charts.
- `LEARNING_GUIDE.md`: personal contribution exercises.

## Limits

Synthetic observations are not a real financial population. No customer IDs, group dependence, label delays, missing values, production drift or chargeback process are modeled. A temporal split demonstrates procedure but does not establish real-world validity. Scores are uncalibrated. The app explains input fields, not causal model explanations. Real deployment would require authorized representative data, leakage review, calibration, operational cost estimates, capacity limits and independent prospective validation.

## Method references

- [scikit-learn: common pitfalls and leakage](https://scikit-learn.org/stable/common_pitfalls.html)
- [scikit-learn: precision–recall evaluation](https://scikit-learn.org/stable/auto_examples/model_selection/plot_precision_recall.html)
- [scikit-learn: average precision](https://scikit-learn.org/stable/modules/generated/sklearn.metrics.average_precision_score.html)



## Continuous integration

GitHub Actions is configured to run the unit tests on Windows and Ubuntu using Python 3.12. See the status badge above for the latest run. Synthetic data and tests do not establish production performance.
