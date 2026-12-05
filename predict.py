"""
Batch prediction with the model saved by `main.py` (no retraining):

    python predict.py                              test.csv -> the Kaggle submission in config.yaml
    python predict.py data/test.csv submission.csv any CSV with the test.csv columns

new purchases -> the same cleaning as training, without dropping rows, checked only against the
training purchases (never against other new rows) -> features -> the saved pipeline
-> repeat_purchase_90d = 1 when the probability is at least the saved threshold.
"""
import argparse
import os

import joblib
import pandas as pd
import yaml

from src.cleaning import SPEND, TARGET, predictors


def predict(new, history, customers, bundle, label_horizon_days=90, past_repeat_smoothing=5) -> pd.DataFrame:
    """ID, probability and decision (0/1) for every row of `new`, in the same order.
    `history`: the training purchases (train.csv, with its labels); `bundle`: what main.py saved.
    Cleaning checks the new rows against `history` without its targets; past_repeat_rate learns
    from `history` with its labels (only labels more than label_horizon_days before each row)."""
    X = predictors(new, is_train=False, history=history.drop(columns=[TARGET, SPEND], errors="ignore"),
                   lookup=customers, features=bundle["features"], labelled=history,
                   label_horizon_days=label_horizon_days, past_repeat_smoothing=past_repeat_smoothing)
    probability = bundle["pipeline"].predict_proba(X)[:, 1]
    result = pd.DataFrame({"ID": X.index, "probability": probability,
                           TARGET: (probability >= bundle["threshold"]).astype(int)})
    if not result["ID"].equals(new["ID"].reset_index(drop=True)):
        raise RuntimeError("Prediction rows don't match the input rows.")
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Predict a CSV with the model saved by main.py.")
    parser.add_argument("input", nargs="?", help="CSV with the test.csv columns (default: data.test_path)")
    parser.add_argument("output", nargs="?", help="submission file (default: output.submission_path)")
    parser.add_argument("--config", default="config.yaml")
    args = parser.parse_args()

    with open(args.config, encoding="utf-8") as f:
        config = yaml.safe_load(f)
    input_path = args.input or config["data"]["test_path"]
    output_path = args.output or config["output"]["submission_path"]

    bundle = joblib.load(config["output"]["model_path"])
    predictions = predict(pd.read_csv(input_path), pd.read_csv(config["data"]["train_path"]),
                          pd.read_csv(config["data"]["customers_path"]), bundle,
                          label_horizon_days=config["cv"]["label_horizon_days"],
                          past_repeat_smoothing=config["preprocessing"].get("past_repeat_smoothing", 5))

    os.makedirs(os.path.dirname(output_path) or ".", exist_ok=True)
    predictions[["ID", TARGET]].to_csv(output_path, index=False)    # the Kaggle format (sample_submission.csv)
    print(f"{len(predictions)} rows predicted with the model of run {bundle.get('run')} "
          f"(threshold {bundle['threshold']:.2f}); {predictions[TARGET].mean():.0%} predicted to buy again "
          f"-> {output_path}")
