"""
Batch prediction with the model saved by `main.py` (no retraining):

    python predict.py                              test.csv -> the Kaggle submission in config.yaml
    python predict.py data/test.csv submission.csv any CSV with the test.csv columns

new purchases -> the same cleaning as training, without dropping rows, checked only against the
training purchases (never against other new rows) -> features -> the saved pipeline
-> repeat_purchase_90d = 1 when the probability is at least the saved threshold.

If the spend model exists too (python main_regression.py), a second file is written with the rows predicted
to buy again and their expected spend in the next 90 days: ID, repeat_purchase_90d, spend_next_90d
(output.regression_predictions_path). Both files use the same decision, so they never contradict each other.
"""
import argparse
import os

import joblib
import pandas as pd
import yaml

from src.cleaning import SPEND, TARGET
from src.client import load_artifacts, predict_batch, predict_purchases, regression_predictions


def predict(new, history, customers, bundle, label_horizon_days=90, past_repeat_smoothing=5) -> pd.DataFrame:
    """ID, probability and decision (0/1) for every row of `new`, in the same order.
    `history`: the training purchases (train.csv, with its labels); `bundle`: what main.py saved.
    Cleaning checks the new rows against `history` without its targets; past_repeat_rate learns
    from `history` with its labels (only labels more than label_horizon_days before each row).
    The code is in src/client.py, shared with the client interface (app.py), so both give exactly
    the same result for the same row."""
    return predict_purchases(new, history, customers, bundle, label_horizon_days, past_repeat_smoothing)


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

    # The regression file: only the predicted returners, with their expected spend
    artifacts = load_artifacts(config)
    if artifacts["regression"] is None:
        print(f"No spend model at {(config.get('client') or {}).get('regression_model_path')}: "
              "run python main_regression.py to also get the spend of the predicted returners.")
    else:
        spend_path = config["output"].get("regression_predictions_path", "submissions/regression_predictions.csv")
        returners = regression_predictions(predict_batch(pd.read_csv(input_path), artifacts))
        os.makedirs(os.path.dirname(spend_path) or ".", exist_ok=True)
        returners.to_csv(spend_path, index=False)
        print(f"{len(returners)} predicted returners with their expected spend (mean {returners[SPEND].mean():,.0f} EUR, "
              f"model of run {artifacts['regression'].get('run')}) -> {spend_path}")
