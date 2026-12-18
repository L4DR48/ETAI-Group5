"""
Batch prediction with the saved classifier (no retraining):

    python predict.py                           test.csv -> the Kaggle submission in config.yaml
    python predict.py orders.csv forecast.csv   any purchases -> forecast.csv
    python predict.py --local                   the local experiment (models/model.joblib) instead

Each purchase is cleaned against the training purchases only (never other new rows), and
repeat_purchase_90d = 1 when its probability reaches the saved threshold. The spend of the
predicted returners is the next step: python predict_regression.py.
"""
import argparse
from pathlib import Path

import pandas as pd
import yaml

from src.artifacts import protect
from src.cleaning import TARGET
from src.client import load_artifacts, predict_purchases


def predict(new, history, customers, bundle, label_horizon_days=90, past_repeat_smoothing=5) -> pd.DataFrame:
    """ID, probability and decision for every row of `new`, in order. Shares its code with the app
    (src/client.py), so both give the same result for the same purchase."""
    return predict_purchases(new, history, customers, bundle, label_horizon_days, past_repeat_smoothing)


def _same_path(left, right):
    """True when two paths name the same file."""
    return left.resolve() == right.resolve() or (left.exists() and right.exists() and left.samefile(right))


def prediction_paths(config, input_path=None, output_path=None, config_path="config.yaml"):
    """(input, output) of a run. Only a run without CSV arguments writes the configured submission,
    and no run may overwrite an input, a model or the official files."""
    data, output = config["data"], config["output"]
    official = Path(output["submission_path"])
    source = Path(input_path or data["test_path"])
    protected = [source, Path(config_path), Path(data["test_path"]), Path(data["train_path"]),
                 Path(data["customers_path"]), Path(output["model_path"]),
                 Path(output.get("regression_predictions_path", "submissions/regression_predictions.csv"))]
    spend_model = (config.get("client") or {}).get("regression_model_path")
    if spend_model:
        protected.append(Path(spend_model))
    oof = (config.get("client") or {}).get("oof_path", "models/oof_predictions.csv")
    if oof:
        protected.append(Path(oof))

    if input_path or output_path:
        protected.append(official)
        submission = Path(output_path) if output_path else source.with_name(f"{source.stem}_predictions.csv")
    else:
        submission = official

    protect(config, submission)
    if submission.is_dir() or any(_same_path(submission, p) for p in protected):
        raise ValueError(f"Choose another output file. {submission} is a directory or a protected path.")
    return source, submission


def main(argv=None):
    parser = argparse.ArgumentParser(description="Predict repeat purchases with the model saved by main.py.")
    parser.add_argument("input", nargs="?", help="CSV with the test.csv columns (default: data.test_path)")
    parser.add_argument("output", nargs="?", help="Classification CSV (custom input defaults to <input>_predictions.csv)")
    parser.add_argument("--config", default="config.yaml")
    parser.add_argument("--local", action="store_true", help="Use the local experiment and a separate output.")
    args = parser.parse_args(argv)

    with open(args.config, encoding="utf-8") as f:
        config = yaml.safe_load(f)
    if args.local and not args.input:
        args.input = config["data"]["test_path"]
        args.output = args.output or "submissions/local_predictions.csv"
    try:
        source, submission = prediction_paths(config, args.input, args.output, args.config)
    except ValueError as exc:
        parser.error(str(exc))

    try:
        artifacts = load_artifacts(config, local=args.local)
    except (OSError, ValueError, ImportError) as exc:
        parser.error(str(exc))
    bundle = artifacts["bundle"]
    purchases = pd.read_csv(source)
    if "ID" not in purchases or purchases["ID"].isna().any() or not purchases["ID"].is_unique:
        parser.error("The input CSV must have a unique, non-missing ID for each purchase.")
    results = predict(purchases, artifacts["history"], artifacts["customers"], bundle,
                      artifacts["horizon"], artifacts["smoothing"])
    predictions = results[["ID", TARGET]]
    submission.parent.mkdir(parents=True, exist_ok=True)
    predictions.to_csv(submission, index=False)
    print(f"{len(predictions)} rows predicted with the model of run {bundle.get('run')} "
          f"(threshold {bundle['threshold']:.2f}); {predictions[TARGET].mean():.0%} predicted to buy again "
          f"-> {submission}")
    print("For the spend of the predicted returners, run python predict_regression.py"
          + (f" {submission} --input {source}" if args.input or args.output else "")
          + (" --local" if args.local else ""))

if __name__ == "__main__":
    main()
