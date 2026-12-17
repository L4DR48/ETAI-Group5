"""Generate temporal out-of-fold predictions for the Streamlit client.

main.py saves its validation probabilities during training. For a fixed classifier
such as V13, run `python scripts/make_oof.py` to rebuild a missing CSV from the
saved model settings. Each fold fits a fresh clone using earlier purchases only.
Threshold selection and the independent validation F1 belong to main.py.
"""
import sys
from pathlib import Path

import joblib
import pandas as pd
import yaml
from sklearn.base import clone

ROOT = Path(__file__).resolve().parents[1]
if __name__ == "__main__":
    sys.path.insert(0, str(ROOT))

from src.data import load_data
from src.validation import build_folds, prepare_raw, spend_targets


def save_oof(path, run, raw, folds, probabilities):
    """Align the training run's validation probabilities and outcomes by purchase ID."""
    parts = []
    for number, fold in enumerate(folds, start=1):
        parts.append(fold.y_val.rename("label").to_frame().assign(fold=number))
    rows = pd.concat(parts, verify_integrity=True)
    if not probabilities.index.is_unique or len(probabilities) != len(rows):
        raise ValueError("Expected one probability per validation purchase.")
    rows["probability"] = probabilities.reindex(rows.index)
    if not rows["probability"].between(0, 1).all():
        raise ValueError("Missing or invalid probability for a validation purchase.")

    purchases = raw.set_index("ID").loc[rows.index]
    rows["model_run"] = str(run)
    rows["customer_id"] = purchases["customer_id"]
    rows["purchase_date"] = purchases["purchase_date"].dt.date
    rows["spend"] = spend_targets(raw).reindex(rows.index)
    columns = ["model_run", "fold", "ID", "customer_id", "purchase_date", "probability", "label", "spend"]
    oof = rows.rename_axis("ID").reset_index()[columns]
    if not path:
        return oof
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    oof.to_csv(path, index=False)
    return oof


def main():
    with open(ROOT / "config.yaml", encoding="utf-8") as f:
        config = yaml.safe_load(f)
    from src.artifacts import check_outputs
    check_outputs(config)
    bundle = joblib.load(ROOT / config["output"]["model_path"])
    if (config.get("tuning") or {}).get("enabled") or "select" in bundle["pipeline"].named_steps:
        raise ValueError("Run main.py to regenerate predictions with tuning or feature selection inside each fold.")

    customers = load_data(str(ROOT / config["data"]["customers_path"]))
    raw = prepare_raw(load_data(str(ROOT / config["data"]["train_path"])))
    smoothing = config["preprocessing"].get("past_repeat_smoothing", 5)
    folds = build_folds(raw, config["cv"], customers, bundle["features"], smoothing)
    predictions = []
    for fold in folds:
        pipeline = clone(bundle["pipeline"]).fit(fold.X_train, fold.y_train)
        predictions.append(pd.Series(pipeline.predict_proba(fold.X_val)[:, 1], index=fold.X_val.index))

    path = ROOT / config.get("client", {}).get("oof_path", "models/oof_predictions.csv")
    oof = save_oof(path, bundle["run"], raw, folds, pd.concat(predictions))
    print(f"Saved {len(oof):,} validation purchases for run {bundle['run']} in {path}")
    print(oof.groupby("fold").agg(rows=("ID", "size"), mean_probability=("probability", "mean"),
                                  returned=("label", "mean")).to_string(float_format=lambda v: f"{v:.4f}"))


if __name__ == "__main__":
    main()
