"""
Batch prediction with the model saved by `main.py` (no retraining):

    python predict.py                              test.csv -> the Kaggle submission in config.yaml
    python predict.py orders.csv forecast.csv     writes forecast.csv and forecast_regression.csv
    python predict.py orders.csv --regression-output spend.csv

new purchases -> the same cleaning as training, without dropping rows, checked only against the
training purchases (never against other new rows) -> features -> the saved pipeline
-> repeat_purchase_90d = 1 when the probability is at least the saved threshold.

If the spend model exists too (python main_regression.py), a second file is written with the rows predicted
to buy again and their estimated spend if they return. The columns are ID, repeat_purchase_90d, spend_next_90d
for the same set of decisions. Only the default export writes to the configured submission paths.
"""
import argparse
from pathlib import Path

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


def _same_path(left, right):
    """Recognise aliases including .., symlinks and existing hard links."""
    return left.resolve() == right.resolve() or (left.exists() and right.exists() and left.samefile(right))


def prediction_paths(config, input_path=None, output_path=None, regression_output=None, config_path="config.yaml"):
    """Reserve both configured output files for a run without custom CSV arguments."""
    data, output = config["data"], config["output"]
    official = Path(output["submission_path"])
    official_spend = Path(output.get("regression_predictions_path", "submissions/regression_predictions.csv"))
    source = Path(input_path or data["test_path"])
    protected = [source, Path(config_path), Path(data["test_path"]), Path(data["train_path"]),
                 Path(data["customers_path"]), Path(output["model_path"])]
    spend_model = (config.get("client") or {}).get("regression_model_path")
    if spend_model:
        protected.append(Path(spend_model))
    oof = (config.get("client") or {}).get("oof_path", "models/oof_predictions.csv")
    if oof:
        protected.append(Path(oof))

    if input_path or output_path or regression_output:
        protected.extend([official, official_spend])
        submission = Path(output_path) if output_path else source.with_name(f"{source.stem}_predictions.csv")
        spend = (Path(regression_output) if regression_output else
                 submission.with_name(f"{submission.stem}_regression.csv"))
    else:
        submission, spend = official, official_spend

    if _same_path(submission, spend):
        raise ValueError("Classification and regression must have different output paths.")
    for path in (submission, spend):
        if path.is_dir() or any(_same_path(path, p) for p in protected):
            raise ValueError(f"Choose another output file. {path} is a directory or a protected path.")
    return source, submission, spend


def main(argv=None):
    parser = argparse.ArgumentParser(description="Predict a CSV with the models saved by the training scripts.")
    parser.add_argument("input", nargs="?", help="CSV with the test.csv columns (default: data.test_path)")
    parser.add_argument("output", nargs="?", help="Classification CSV (custom input defaults to <input>_predictions.csv)")
    parser.add_argument("--regression-output", help="Spend CSV (custom export defaults to <output>_regression.csv)")
    parser.add_argument("--config", default="config.yaml")
    args = parser.parse_args(argv)

    with open(args.config, encoding="utf-8") as f:
        config = yaml.safe_load(f)
    try:
        source, submission, spend = prediction_paths(config, args.input, args.output, args.regression_output, args.config)
    except ValueError as exc:
        parser.error(str(exc))

    artifacts = load_artifacts(config)
    bundle, regression = artifacts["bundle"], artifacts["regression"]
    if regression is None:
        message = "No spend model found. Run python main_regression.py to train it."
        if spend.exists() or args.regression_output:
            parser.error(f"{message} No files were written. Any existing {spend} belongs to an earlier run.")
        print(f"{message} Writing classification only. No regression CSV will be created.")

    # Use one set of decisions and finish both predictions before writing either CSV.
    purchases = pd.read_csv(source)
    if "ID" not in purchases or purchases["ID"].isna().any() or not purchases["ID"].is_unique:
        parser.error("The input CSV must have a unique, non-missing ID for each purchase.")
    results = predict_batch(purchases, artifacts)
    predictions = pd.DataFrame({"ID": results["ID"], TARGET: results["decision"].astype(int)})
    returners = regression_predictions(results) if regression is not None else None
    submission.parent.mkdir(parents=True, exist_ok=True)
    if returners is not None:
        spend.parent.mkdir(parents=True, exist_ok=True)
    predictions.to_csv(submission, index=False)
    print(f"{len(predictions)} rows predicted with the model of run {bundle.get('run')} "
          f"(threshold {bundle['threshold']:.2f}); {predictions[TARGET].mean():.0%} predicted to buy again "
          f"-> {submission}")
    if returners is not None:
        returners.to_csv(spend, index=False)
        print(f"{len(returners)} predicted returners with spend conditional on returning (mean {returners[SPEND].mean():,.0f} EUR, "
              f"model of run {regression.get('run')}) -> {spend}")


if __name__ == "__main__":
    main()
