"""Optional synthetic experiment; threshold choices never use test labels."""
import argparse
import json
import math
from pathlib import Path


def select_cost_threshold(labels, scores, fn_cost=25.0):
    """Sweep every distinct score plus no-alert in O(n log n), handling ties."""
    if not math.isfinite(fn_cost) or fn_cost <= 0:
        raise ValueError("False-negative cost must be positive and finite")
    if len(labels) != len(scores) or not len(labels):
        raise ValueError("Expected aligned, nonempty observations")
    if any(v not in (0, 1) for v in labels) or any(not math.isfinite(s) or not 0 <= s <= 1 for s in scores):
        raise ValueError("Expected binary labels and probability scores")
    ranked = sorted(zip(scores, labels), reverse=True)
    positives = int(sum(labels))
    fp = tp = 0

    def candidate(threshold):
        fn = positives - tp
        cost = float(fp + fn_cost * fn)
        if not math.isfinite(cost):
            raise ValueError("Cost overflow")
        return {"threshold": float(threshold), "fp": fp, "fn": fn, "tp": tp,
                "alerts": fp + tp, "cost": cost}

    best = candidate(1.01)
    i = 0
    while i < len(ranked):
        threshold = ranked[i][0]
        while i < len(ranked) and ranked[i][0] == threshold:
            if ranked[i][1] == 1:
                tp += 1
            else:
                fp += 1
            i += 1
        trial = candidate(threshold)
        if (trial["cost"], trial["alerts"], -trial["threshold"]) < (best["cost"], best["alerts"], -best["threshold"]):
            best = trial
    return best


def experiment():
    from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
    from sklearn.linear_model import LogisticRegression
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler
    from train import generate, split_masks, evaluate

    X, y, days = generate()
    train, val, test = split_masks(days)
    models = {
        "logistic": make_pipeline(StandardScaler(), LogisticRegression(max_iter=1000, random_state=2708)),
        "random_forest": RandomForestClassifier(n_estimators=150, max_depth=10, min_samples_leaf=20, random_state=2708, n_jobs=1),
        "hist_gradient_boosting": HistGradientBoostingClassifier(max_iter=100, max_leaf_nodes=15, random_state=2708),
    }
    validation = {}
    heldout_scores = {}
    for name, model in models.items():
        model.fit(X[train], y[train])
        scores = model.predict_proba(X[val])[:, 1]
        validation[name] = {str(cost): select_cost_threshold(y[val], scores, cost) for cost in (5, 25, 100)}
        heldout_scores[name] = model.predict_proba(X[test])[:, 1]
    scenarios = []
    for cost in (5, 25, 100):
        key = str(cost)
        selected = min(models, key=lambda n: (validation[n][key]["cost"], validation[n][key]["alerts"], n))
        threshold = validation[selected][key]["threshold"]
        result = evaluate(y[test], heldout_scores[selected], threshold)
        result.pop("illustrative_cost")
        result["assumed_cost"] = result["fp"] + cost * result["fn"]
        scenarios.append({"fn_cost": cost, "validation_selected_model": selected,
                          "validation": {n: v[key] for n, v in validation.items()}, "heldout": result})
    return {"data_kind": "synthetic", "seed": 2708, "scenarios": scenarios,
            "note": "Assumed cost units, not dollars; no real-world fraud performance claimed."}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    args.output.write_text(json.dumps(experiment(), indent=2, allow_nan=False) + "\n", encoding="utf-8")
