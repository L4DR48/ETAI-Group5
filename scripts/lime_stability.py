"""LIME stability check for the saved model (class 14 challenge).

LIME explains one purchase by sampling thousands of fake purchases around it at random, so a
different random seed can give different rules. This script explains the same purchases with
several seeds (and with several values of num_features) and reports how often the top features
stay the same. If the top 3 change from seed to seed, one LIME explanation is not reliable.

It only reads: config.yaml, models/model.joblib (the model main.py saved last), train.csv,
test.csv and clientes.csv. Nothing is fitted or changed. The report is printed and saved to
results/classification/local/lime_stability_<run>.txt.

Purchases explained: the test.csv IDs in explain.ids in config.yaml; with none, the same two main.py
picks (one high and one low probability), so the result matches the README examples.

Run from the project folder (after main.py):
    python scripts/lime_stability.py
    python scripts/lime_stability.py --seeds 20 --num-features 5 10 --ids 10001654 10002191
"""
import argparse
import collections
import os
import sys
import warnings
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from main import load_config
from src.cleaning import predictors
from src.client import model_inputs
from src.data import load_data
from src.explain import choose_rows, lime_explanations
from src.validation import prepare_raw

warnings.filterwarnings("ignore")


def feature_of(rule, columns):
    """The column a LIME rule is about: "1.00 < purchase_count_365d <= 3.00" -> purchase_count_365d."""
    return next(col for col in sorted(columns, key=len, reverse=True) if col in rule)


def stability(pipeline, background, rows, seeds, num_features, num_samples):
    """For every row and seed: LIME's top 3 features (by |weight|), every weight and the fidelity R²."""
    runs = {row_id: [] for row_id in rows.index}
    for seed in range(seeds):
        for row_id, lime in zip(rows.index, lime_explanations(pipeline, background, rows, num_features,
                                                              num_samples, random_state=seed)):
            weights = {feature_of(rule, rows.columns): weight for rule, weight in lime.as_list()}
            runs[row_id].append({"top3": list(weights)[:3], "weights": weights, "r2": lime.score})
    return runs


def describe(row_id, probability, runs, num_features):
    """The report for one purchase and one num_features."""
    seeds = len(runs)
    orders = collections.Counter(tuple(run["top3"]) for run in runs)
    sets = collections.Counter(frozenset(run["top3"]) for run in runs)
    first = collections.Counter(run["top3"][0] for run in runs)
    in_top3 = collections.Counter(feature for run in runs for feature in run["top3"])
    r2 = np.array([run["r2"] for run in runs])
    weights = pd.DataFrame([run["weights"] for run in runs])

    if len(sets) == 1:
        verdict = "STABLE: the same 3 features in every seed"
    elif len(first) == 1:
        verdict = "MOSTLY STABLE: same top feature in every seed, the others change"
    else:
        verdict = "UNSTABLE: even the top feature changes with the seed"
    lines = [f"\nPurchase {row_id} (probability {probability:.3f}), num_features={num_features}: {verdict}",
             f"  fidelity R2: {r2.min():.2f} to {r2.max():.2f} (mean {r2.mean():.2f})"
             + ("   <- below 0.3: LIME fits the model poorly here" if r2.mean() < 0.3 else ""),
             f"  top feature: " + ", ".join(f"{f} ({n}/{seeds})" for f, n in first.most_common()),
             f"  {len(orders)} different top-3 orders, {len(sets)} different top-3 sets. Most common:"]
    lines += [f"    {n:>2}/{seeds}  {' > '.join(order)}" for order, n in orders.most_common(3)]
    lines.append("  how often each feature is in the top 3, and its weight over the seeds (mean ± std):")
    for feature, n in in_top3.most_common():
        w = weights[feature]
        lines.append(f"    {feature:<30s} {n:>2}/{seeds}   {w.mean():+.3f} ± {w.std(ddof=1) if w.count() > 1 else 0:.3f}")
    return "\n".join(lines)


def main():
    parser = argparse.ArgumentParser(description="How much LIME's explanations change with the random seed.")
    parser.add_argument("--config", default="config.yaml")
    parser.add_argument("--seeds", type=int, default=10, help="seeds per purchase (default 10)")
    parser.add_argument("--num-features", type=int, nargs="+", default=[5, 10],
                        help="values of LIME's num_features to compare (default 5 10)")
    parser.add_argument("--num-samples", type=int, default=None,
                        help="fake purchases per explanation (default: explain.lime_num_samples)")
    parser.add_argument("--ids", type=int, nargs="+", default=None, help="test.csv IDs (default: explain.ids, or main.py's picks)")
    args = parser.parse_args()

    config = load_config(args.config)
    settings = config.get("explain") or {}
    bundle = joblib.load(config["output"]["model_path"])
    pipeline, features = bundle["pipeline"], bundle["features"]
    horizon = config["cv"]["label_horizon_days"]
    smoothing = config["preprocessing"].get("past_repeat_smoothing", 5)
    num_samples = args.num_samples or settings.get("lime_num_samples", 5000)

    # The same rows main.py uses: training rows as LIME's background, test.csv purchases to explain
    customers = load_data(config["data"]["customers_path"])
    raw = prepare_raw(load_data(config["data"]["train_path"]))
    X_all = predictors(raw, is_train=True, history=raw, lookup=customers, features=features,
                       label_horizon_days=horizon, past_repeat_smoothing=smoothing)
    X_test = model_inputs(load_data(config["data"]["test_path"]), load_data(config["data"]["train_path"]),
                          customers, features, horizon, smoothing)
    rows = choose_rows(pipeline, X_test, args.ids or settings.get("ids"), settings.get("random_state"))
    probabilities = pipeline.predict_proba(rows)[:, 1]

    report = (f"LIME stability, model of run {bundle.get('run', '?')} ({type(pipeline[-1]).__name__})\n"
              f"{args.seeds} seeds per purchase, {num_samples} fake purchases each, num_features {args.num_features}")
    for num_features in args.num_features:
        runs = stability(pipeline, X_all, rows, args.seeds, num_features, num_samples)
        for (row_id, row_runs), probability in zip(runs.items(), probabilities):
            report += "\n" + describe(row_id, probability, row_runs, num_features)
    print(report)

    results_dir = config.get("output", {}).get("results_dir", "results/classification/local")
    os.makedirs(results_dir, exist_ok=True)
    path = os.path.join(results_dir, f"lime_stability_{bundle.get('run', 'model')}.txt")
    with open(path, "w", encoding="utf-8") as f:
        f.write(report + "\n")
    print(f"\nSaved: {path}")


if __name__ == "__main__":
    main()
