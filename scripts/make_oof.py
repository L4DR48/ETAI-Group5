"""
Out-of-fold predictions of the saved model, for the client interface (app.py).

    python scripts/make_oof.py

For each validation fold of main.py (same folds, same 90-day label gap, src/validation.py), the saved
pipeline (models/model.joblib) is refit on that fold's training rows with its hyperparameters FIXED
(clone: same settings, no tuning) and predicts the fold's validation rows. Those rows were never seen by
that fit, so their probabilities are honest, unlike the final model's predictions on train.csv.

Saved in models/oof_predictions.csv: fold, ID, customer_id, purchase_date, probability, label and
spend (spend_next_90d after cleaning, spend_targets; empty when unknown or when the customer did not return).
The app uses it for the "more likely to return than X% of customers" line, the calibration chart and the
campaign planner. The final model, predict.py and the submission are not touched.

Note: the hyperparameters were tuned on all of train.csv, these validation rows included, so these
scores can be a little higher than main.py's nested-CV estimate (which tunes inside each fold).
"""
import sys
from pathlib import Path

import joblib
import pandas as pd
import yaml
from sklearn.base import clone
from sklearn.metrics import f1_score

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))                         # so "src" can be imported
from src.cleaning import TARGET
from src.data import load_data
from src.validation import build_folds, prepare_raw, spend_targets

OUTPUT = ROOT / "models" / "oof_predictions.csv"


def main():
    with open(ROOT / "config.yaml", encoding="utf-8") as f:
        config = yaml.safe_load(f)
    bundle = joblib.load(ROOT / config["output"]["model_path"])
    selection = config.get("feature_selection") or {}
    if selection.get("enabled"):
        raise ValueError("Feature selection is on in config.yaml; this script expects it off, as in the saved model.")

    customers = load_data(str(ROOT / config["data"]["customers_path"]))
    raw = prepare_raw(load_data(str(ROOT / config["data"]["train_path"])))
    cv_config = config["cv"]
    smoothing = config["preprocessing"].get("past_repeat_smoothing", 5)
    # The saved model's own input columns (bundle), so the refits get exactly what it was trained on
    folds = build_folds(raw, cv_config, customers, bundle["features"], smoothing)
    spend = spend_targets(raw)
    info = raw.set_index("ID")[["customer_id", "purchase_date"]]

    threshold, rows, scores = bundle["threshold"], [], []
    for number, fold in enumerate(folds, start=1):
        pipeline = clone(bundle["pipeline"])              # same steps and hyperparameters, not fitted
        pipeline.fit(fold.X_train, fold.y_train, **fold.fit_params)
        probability = pipeline.predict_proba(fold.X_val)[:, 1]
        scores.append(f1_score(fold.y_val, probability >= threshold))
        ids = fold.X_val.index
        rows.append(pd.DataFrame({"fold": number, "ID": ids, "customer_id": info.loc[ids, "customer_id"].to_numpy(),
                                  "purchase_date": info.loc[ids, "purchase_date"].dt.date.to_numpy(),
                                  "probability": probability, "label": fold.y_val.to_numpy(),
                                  "spend": spend.reindex(ids).to_numpy()}))

    oof = pd.concat(rows, ignore_index=True)
    OUTPUT.parent.mkdir(exist_ok=True)
    oof.to_csv(OUTPUT, index=False)

    scores = pd.Series(scores, index=range(1, len(folds) + 1))
    runs = pd.read_csv(ROOT / config["output"]["scoreboard"])
    reported = runs[runs["run"].astype(str) == str(bundle["run"])]
    print(f"Saved model: run {bundle['run']}, threshold {threshold:.2f}")
    print(f"Out-of-fold predictions: {len(oof)} rows in {OUTPUT.relative_to(ROOT)} "
          f"({oof['label'].mean():.1%} returned; spend known for {oof['spend'].notna().sum()} rows)")
    table = pd.DataFrame({"rows": oof.groupby("fold").size(), "F1 (fixed hyperparameters)": scores})
    if len(reported):
        table["F1 reported (nested CV)"] = [reported[f"fold_{i}"].iloc[0] for i in table.index]
    print(table.to_string(float_format=lambda v: f"{v:.3f}"))
    print(f"mean {scores.mean():.3f} ± {scores.std(ddof=1):.3f}"
          + (f"   |   reported: {reported['mean'].iloc[0]:.3f} ± {reported['std'].iloc[0]:.3f}" if len(reported) else ""))


if __name__ == "__main__":
    main()
