"""
Spend predictions for the returners of a chosen classification submission (no retraining):

    python predict_regression.py                                      the submission in config.yaml
    python predict_regression.py submissions/ATI_Group_05_Version13.csv  # writes Version13 spend separately
    python predict_regression.py my_submission.csv --output spend.csv
    python predict_regression.py forecast.csv --input orders.csv      writes forecast_regression.csv

Which rows get a spend comes from the submission file (repeat_purchase_90d = 1), so the two files always
agree, whichever classifier produced it. The spend comes from the model saved by main_regression.py, with
the same code as the client interface. Writes ID, repeat_purchase_90d, spend_next_90d. Run it after
predict.py. An alternative submission or --input defaults to
<submission>_regression.csv next to the classification file. The official spend file is reserved.
"""
import argparse
from pathlib import Path

import pandas as pd
import yaml

from predict import _same_path
from src.artifacts import protect
from src.cleaning import TARGET
from src.client import load_artifacts, predict_batch, regression_predictions


def spend_paths(config, submission_path=None, input_path=None, output_path=None, config_path="config.yaml"):
    """The submission, purchases and output of a run. Never writes over an input, a model or a submission."""
    data, output = config["data"], config["output"]
    official = Path(output["submission_path"])
    official_spend = Path(output.get("regression_predictions_path", "submissions/regression_predictions.csv"))
    chosen = Path(submission_path or official)
    source = Path(input_path or data["test_path"])
    protected = [chosen, source, official, Path(config_path), Path(data["test_path"]), Path(data["train_path"]),
                 Path(data["customers_path"]), Path(output["model_path"])]
    client = config.get("client") or {}
    protected += [Path(p) for p in (client.get("regression_model_path"),
                                    client.get("oof_path", "models/oof_predictions.csv")) if p]
    separate = input_path is not None or not _same_path(chosen, official)
    if output_path:
        spend = Path(output_path)
    else:
        spend = chosen.with_name(f"{chosen.stem}_regression.csv") if separate else official_spend
    if separate:
        protected.append(official_spend)
    protect(config, spend)
    if spend.is_dir() or any(_same_path(spend, p) for p in protected):
        raise ValueError(f"Choose another output file. {spend} is a directory or a protected path.")
    return chosen, source, spend


def main(argv=None):
    parser = argparse.ArgumentParser(description="Predict the spend of the returners in a classification submission.")
    parser.add_argument("submission", nargs="?", help="CSV with ID, repeat_purchase_90d (default: output.submission_path)")
    parser.add_argument("--input", help="The purchases the submission was made for (default: data.test_path)")
    parser.add_argument("--output", help="Spend CSV (default: output.regression_predictions_path, "
                                         "or <submission>_regression.csv for another submission or --input)")
    parser.add_argument("--config", default="config.yaml")
    parser.add_argument("--local", action="store_true", help="Use the local experiment and a separate output.")
    args = parser.parse_args(argv)

    with open(args.config, encoding="utf-8") as f:
        config = yaml.safe_load(f)
    if args.local:
        args.submission = args.submission or "submissions/local_predictions.csv"
        args.input = args.input or config["data"]["test_path"]
    try:
        chosen, source, output = spend_paths(config, args.submission, args.input, args.output, args.config)
    except ValueError as exc:
        parser.error(str(exc))

    purchases = pd.read_csv(source)
    submission = pd.read_csv(chosen)
    if not {"ID", TARGET} <= set(submission.columns):
        parser.error(f"{chosen} needs the columns ID and {TARGET}.")
    if "ID" not in purchases or not purchases["ID"].is_unique or not submission["ID"].is_unique:
        parser.error("IDs must be unique in both the input and the submission.")
    if set(submission["ID"]) != set(purchases["ID"]) or not submission[TARGET].isin([0, 1]).all():
        parser.error(f"{chosen} must have one row, with 0 or 1, for every ID in {source}.")

    try:
        artifacts = load_artifacts(config, local=args.local)
    except (OSError, ValueError, ImportError) as exc:
        parser.error(str(exc))
    if artifacts["regression"] is None:
        parser.error("No spend model found. Run python main_regression.py" + ("" if args.local else " --save-best"))
    results = predict_batch(purchases, artifacts)
    # The chosen submission decides who returns, not the classifier saved on this machine
    results["decision"] = results["ID"].map(submission.set_index("ID")[TARGET]).astype(bool)
    returners = regression_predictions(results)

    output.parent.mkdir(parents=True, exist_ok=True)
    returners.to_csv(output, index=False)
    print(f"{len(returners)} returners in {chosen} -> spend from the model of run "
          f"{artifacts['regression'].get('run')} -> {output}")


if __name__ == "__main__":
    main()
