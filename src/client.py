"""
The logic behind the client interface (app.py is only the screens).

The rules of the brief, kept by every function here:
  - each purchase is predicted with that row, train.csv and clientes.csv only, never with other
    rows of test.csv or of an uploaded file (not even as history);
  - the probability is exactly the one predict.py gives for the same row: both call
    predict_purchases below.

A purchase typed in the app has no history columns, so history_features rebuilds them from the
customer's train.csv purchases before its date. A row of test.csv already has them, and they are
used as they are (that is what predict.py does).
"""
import math
import os
import re

import joblib
import numpy as np
import pandas as pd

from src.artifacts import load_official
from src.evaluate_regression import to_euros
from src.cleaning import SPEND, TARGET, clean_transactions, predictors
from src.data import CATEGORICALS, _prepare_history, _window_history, add_candidate_features, past_repeat_features
from src.validation import prepare_raw, spend_targets

WINDOWS = (30, 90, 180, 365)                           # the rolling windows of the history columns
HISTORY_COLUMNS = (["prior_purchase_count", "prior_total_spend", "prior_mean_purchase_value",
                    "prior_std_purchase_value", "prior_min_purchase_value", "prior_max_purchase_value",
                    "days_since_previous_purchase", "customer_tenure_days", "prior_mean_gap_days",
                    "prior_std_gap_days"]
                   + [f"{kind}_{days}d" for days in WINDOWS for kind in ("purchase_count", "spend")])

# Editing a recent purchase also requires matching counts and amounts in shorter windows.
EDITABLE_HISTORY = {
    "days_since_previous_purchase": "Days since the last purchase",
    "purchase_count_365d": "Purchases in the last 365 days",
    "spend_365d": "Spend in the last 365 days (EUR)",
    "prior_purchase_count": "Purchases before this one (all time)",
    "past_repeat_rate": "Past repeat rate (0-1)",
    **{f"{kind}_{days}d": f"{label} in the last {days} days{unit}"
       for days in WINDOWS[:-1] for kind, label, unit in
       (("purchase_count", "Purchases", ""), ("spend", "Spend", " (EUR)"))},
}

# Short names of the anonymised categories, for the screens only: "Maybe Tomorrow Payment 7" is shown
# as "Payment 7". The model still gets the original label (clean_transactions keeps only its number).
CATEGORY_NAMES = {"payment_type": "Payment", "transport_method": "Delivery", "salesperson": "Salesperson",
                  "commercial_zone": "Zone", "warehouse": "Warehouse", "document_series": "Series"}
NOT_RECORDED = "Not recorded"

# The four segments: (probability high?, spend high?) -> segment, and what to do with each
KEY_ACCOUNT, AT_RISK = "Key account: retain", "At risk: send incentive"
LOW_VALUE, LOW_PRIORITY = "Likely to return, low value: upsell", "Low priority"
SEGMENTS = {(True, True): KEY_ACCOUNT, (False, True): AT_RISK, (True, False): LOW_VALUE, (False, False): LOW_PRIORITY}
ACTIONS = {
    KEY_ACCOUNT: "Likely to come back and to spend a lot: keep the relationship close.",
    AT_RISK: "Would spend a lot but is unlikely to come back: a targeted offer is worth it.",
    LOW_VALUE: "Likely to come back but spends little: suggest more or bigger purchases.",
    LOW_PRIORITY: "Unlikely to come back and to spend much: no special action.",
}


# --- Loading -----------------------------------------------------------------------------------

def load_oof(path, run):
    """Only use validation scores from the classifier currently loaded by the app."""
    if not path or not run or not os.path.isfile(path):
        return None
    try:
        table = pd.read_csv(path, dtype={"model_run": str})
    except (OSError, ValueError):
        return None
    required = {"model_run", "ID", "fold", "label", "probability"}
    if (table.empty or not required.issubset(table) or table[list(required)].isna().any().any()
            or not table["model_run"].eq(str(run)).all() or not table["ID"].is_unique
            or not table["label"].isin([0, 1]).all()
            or not pd.to_numeric(table["probability"], errors="coerce").between(0, 1).all()):
        return None
    return table


def settings(bundle, config):
    """Use the training run's feature settings even after local experiments."""
    saved = bundle.get("metadata", {}).get("config", config)
    reg = saved.get("regression", {}) if "log_target" in bundle else {}
    cv = {**saved["cv"], **(reg.get("cv") or {})}
    prep = {**saved["preprocessing"], **(reg.get("preprocessing") or {})}
    return cv["label_horizon_days"], prep.get("past_repeat_smoothing", 5)


def load_artifacts(config, *, local=False):
    """Default to the reviewed models. Never substitute an experiment silently."""
    client = config.get("client") or {}
    if local:
        bundle = joblib.load(config["output"]["model_path"])
        path = client.get("regression_model_path")
        regression = joblib.load(path) if path and os.path.exists(path) else None
        oof_path = client.get("oof_path")
    else:
        bundle, regression, oof_path = load_official(config)
    horizon, smoothing = settings(bundle, config)
    spend_settings = settings(regression, config) if regression else None
    history = pd.read_csv(config["data"]["train_path"])
    artifacts = {
        "bundle": bundle, "regression": regression, "history": history,
        "customers": pd.read_csv(config["data"]["customers_path"]),
        "columns": [col for col in history.columns if col not in (TARGET, SPEND)],
        "horizon": horizon, "smoothing": smoothing, "spend_settings": spend_settings,
    }
    artifacts["oof"] = load_oof(oof_path, bundle.get("run"))
    if not local and artifacts["oof"] is None:
        raise ValueError("Restore the official validation CSV and classifier from the same commit.")
    artifacts["cuts"] = {"probability": bundle["threshold"],
                         "spend": spend_cut(history, client.get("spend_cut", "median")) if regression else None}
    return artifacts


def spend_cut(history, rule="median"):
    """The spend that separates "high" from "low": the median spend of the customers who came back in
    train (after cleaning, with the recovered targets: spend_targets), or a fixed number in EUR."""
    if rule == "median":
        return float(spend_targets(prepare_raw(history)).median())   # median skips the NaN (no return / unknown)
    return float(rule)


# --- History of a new purchase -----------------------------------------------------------------

def history_features(customer_id, purchase_date, history):
    """The history columns of a new purchase, from the customer's purchases in `history`
    (train.csv) strictly BEFORE its date, defined as in train.csv:
      prior_*: all earlier purchases (std with ddof=1); gaps: days between consecutive ones;
      days_since_previous_purchase / customer_tenure_days: days since the last / first one;
      purchase_count_Nd / spend_Nd: purchases in [date - N days, date).
    A customer with no earlier purchase gets the values of a first purchase in train.csv
    (counts and spends 0, tenure 0, the rest NaN); fill_no_history in the pipeline does the rest.
    Rows without a date (the empty rows of train.csv) can't be placed in time, so they are skipped."""
    date = pd.Timestamp(purchase_date)
    past = history.loc[history["customer_id"] == customer_id, ["ID", "customer_id", "purchase_date", "Total a Pagar"]]
    past = past.assign(purchase_date=pd.to_datetime(past["purchase_date"])).dropna(subset=["purchase_date"])
    past = past[past["purchase_date"] < date].sort_values("purchase_date", kind="stable")
    amounts = pd.to_numeric(past["Total a Pagar"], errors="coerce")
    gaps = past["purchase_date"].diff().dt.days.dropna()
    n = len(past)

    features = {
        "prior_purchase_count": n, "prior_total_spend": float(amounts.sum()),
        "prior_mean_purchase_value": amounts.mean() if n else np.nan,
        "prior_std_purchase_value": amounts.std(ddof=1) if n > 1 else np.nan,
        "prior_min_purchase_value": amounts.min() if n else np.nan,
        "prior_max_purchase_value": amounts.max() if n else np.nan,
        "days_since_previous_purchase": (date - past["purchase_date"].iloc[-1]).days if n else np.nan,
        "customer_tenure_days": (date - past["purchase_date"].iloc[0]).days if n else 0,
        "prior_mean_gap_days": gaps.mean() if len(gaps) else np.nan,
        "prior_std_gap_days": gaps.std(ddof=1) if len(gaps) > 1 else np.nan,
    }
    # Rolling windows: the same counting as the cleaning checks in src/data.py ([date - N days, date))
    base = pd.DataFrame({"customer_id": [customer_id], "purchase_date": [date]})
    prepared = _prepare_history(past)
    for days in WINDOWS:
        window = _window_history(base, prepared, days).iloc[0]
        features[f"purchase_count_{days}d"] = int(window["transactions_found"])
        features[f"spend_{days}d"] = float(window["observed_spend"])
    return features


def complete_purchase(purchase, artifacts):
    """A full test.csv-like row from `purchase` (a dict). Columns it doesn't have are NaN, except
    the history columns: if any is missing, all of them are rebuilt from train.csv
    (history_features). A test.csv row has them all, so it is used exactly as it is."""
    row = {col: np.nan for col in artifacts["columns"]}
    row.update(purchase)
    if pd.isna(row["ID"]):
        row["ID"] = -1                                  # predict_purchases needs an ID; -1 = typed in the app
    if any(col not in purchase for col in HISTORY_COLUMNS):
        row.update(history_features(row["customer_id"], row["purchase_date"], artifacts["history"]))
    return row


# --- Predictions -------------------------------------------------------------------------------

def model_inputs(new, history, customers, features, label_horizon_days=90, past_repeat_smoothing=5, edits=None):
    """The model inputs of the rows of `new`, as in predict.py: cleaned against `history`
    (train.csv without its targets), past_repeat_rate learnt from train.csv's labels. Each row
    only uses itself, train.csv and clientes.csv (cleaning never compares new rows with each other).
    `edits` (history values typed in the app) are applied after cleaning; without them this is exactly
    predict.py's path."""
    if not edits:
        return predictors(new, is_train=False, history=history.drop(columns=[TARGET, SPEND], errors="ignore"),
                          lookup=customers, features=features, labelled=history,
                          label_horizon_days=label_horizon_days, past_repeat_smoothing=past_repeat_smoothing)
    return engineered_rows(new, history, customers, label_horizon_days, past_repeat_smoothing, edits,
                           requested_features=features)[features]


def engineered_rows(new, history, customers, label_horizon_days=90, past_repeat_smoothing=5, edits=None,
                    *, requested_features=None):
    """The same two steps as predictors (clean_transactions, then add_candidate_features), with the edits
    applied in between: after cleaning, because cleaning checks the history columns against train.csv
    and would put back the train.csv values; before the engineered features, so gap_ratio follows the
    edited recency. Skip the spending terms for models that do not request them."""
    cleaned = clean_transactions(new, history=history.drop(columns=[TARGET, SPEND], errors="ignore"), is_train=False)
    cleaned = apply_history_edits(cleaned, edits or {})
    engineered = add_candidate_features(cleaned, customers, labelled=history, label_horizon_days=label_horizon_days,
                                        past_repeat_smoothing=past_repeat_smoothing,
                                        requested_features=requested_features)
    if edits and "past_repeat_rate" in edits:          # learnt from the labels; an edit replaces it
        rate = edits["past_repeat_rate"]
        engineered["past_repeat_rate"] = np.nan if rate is None else float(rate)
    return engineered.set_index("ID")


def predict_purchases(new, history, customers, bundle, label_horizon_days=90, past_repeat_smoothing=5, edits=None):
    """ID, probability and decision (0/1) for every row of `new`, in the same order: what predict.py
    writes. `history`: train.csv (with its labels); `bundle`: what main.py saved."""
    X = model_inputs(new, history, customers, bundle["features"], label_horizon_days, past_repeat_smoothing, edits)
    probability = bundle["pipeline"].predict_proba(X)[:, 1]
    result = pd.DataFrame({"ID": X.index, "probability": probability,
                           TARGET: (probability >= bundle["threshold"]).astype(int)})
    if not result["ID"].equals(new["ID"].reset_index(drop=True)):
        raise RuntimeError("Prediction rows don't match the input rows.")
    return result


def predict_spend(new, artifacts, edits=None):
    """Expected spend in the next 90 days if the customer returns (regression model), or None when
    there is no regression model yet. bundle["log_target"]: the model predicts log1p(spend)."""
    regression = artifacts["regression"]
    if regression is None:
        return None
    X = model_inputs(new, artifacts["history"], artifacts["customers"], regression["features"],
                     *artifacts["spend_settings"], edits)
    spend = regression["pipeline"].predict(X)
    # Use the policy saved with this fit, including the rule weight used in validation.
    return to_euros(spend, regression.get("log_target"), X, regression.get("fallback"))


def segment(probability, spend, cuts):
    """One of the four segments: probability cut = the model's threshold, spend cut = the median
    spend of the returners in train. None without a spend (no regression model)."""
    if spend is None or pd.isna(spend):
        return None
    return SEGMENTS[(probability >= cuts["probability"], spend >= cuts["spend"])]


def _predict_rows(new, artifacts, edits=None):
    """The result table for `new` (complete test.csv-like rows): every row predicted from itself,
    train.csv and clientes.csv only."""
    bundle = artifacts["bundle"]
    result = predict_purchases(new, artifacts["history"], artifacts["customers"], bundle,
                               artifacts["horizon"], artifacts["smoothing"], edits)
    spend = predict_spend(new, artifacts, edits)
    result["decision"] = result.pop(TARGET).astype(bool)
    result["spend"] = spend if spend is not None else np.nan
    result["expected_value"] = result["probability"] * result["spend"]
    result["segment"] = [segment(p, s if spend is not None else None, artifacts["cuts"])
                         for p, s in zip(result["probability"], result["spend"])]
    return result


def predict_one(purchase, artifacts, edits=None):
    """Probability, decision, spend and segment of one purchase (a dict with the test.csv columns
    it knows; at least customer_id and purchase_date). The spend is returned even when the decision
    is "won't return": it is the spend IF they return. `edits`: history values typed in the app
    (EDITABLE_HISTORY); checked with check_history first, a ValueError if they don't fit together."""
    row = complete_purchase(purchase, artifacts)
    new = pd.DataFrame([row])
    edits = {col: value for col, value in (edits or {}).items() if col in EDITABLE_HISTORY}
    values = history_values(row, artifacts, edits)
    if edits:
        problems = check_history(values, recorded=row)
        if problems:
            raise ValueError("The history doesn't fit together: " + "; ".join(problems))
    result = _predict_rows(new, artifacts, edits).iloc[0]
    spend = None if artifacts["regression"] is None else float(result["spend"])
    past = past_repeat_features(new, artifacts["history"], artifacts["horizon"], artifacts["smoothing"]).iloc[0]
    recency = values["days_since_previous_purchase"]
    previous = ((pd.Timestamp(row["purchase_date"]) - pd.Timedelta(days=recency)).date()
                if recency is not None else None)
    return {
        "probability": float(result["probability"]), "decision": bool(result["decision"]),
        "threshold": artifacts["bundle"]["threshold"], "spend": spend,
        "expected_value": None if spend is None else float(result["expected_value"]),
        "segment": result["segment"], "is_new_customer": not values["prior_purchase_count"],
        "history_summary": {"purchases": int(values["prior_purchase_count"] or 0),
                            "last_purchase": previous,
                            "spend_365d": values["spend_365d"], "past_repeat_rate": float(values["past_repeat_rate"]),
                            "labels_known": int(past["past_labels_known"])},
        "edits": edits, "row": row, "history_values": values,
    }


# --- Editable history ----------------------------------------------------------------------------

def history_values(purchase, artifacts, edits=None):
    """The history the model sees for this purchase (after cleaning, after `edits`): every history
    column plus past_repeat_rate. Without edits these are the values the app shows to start with."""
    row = complete_purchase(purchase, artifacts)
    fields = HISTORY_COLUMNS + ["past_repeat_rate"]
    engineered = engineered_rows(pd.DataFrame([row]), artifacts["history"], artifacts["customers"],
                                 artifacts["horizon"], artifacts["smoothing"], edits, requested_features=fields).iloc[0]
    return {col: (None if pd.isna(engineered[col]) else float(engineered[col])) for col in fields}


def apply_history_edits(cleaned, edits):
    """Put the edited history values into cleaned rows, and recompute the columns that follow from them:
      prior_total_spend moves by the same amount as spend_365d (last year's purchases are part of the total);
      prior_mean_purchase_value = prior_total_spend / prior_purchase_count (as cleaning does, notebook 01, 3.2);
      customer_tenure_days is at least the days since the last purchase (the first one can't be later);
      no earlier purchase: total spend 0 and tenure 0, as for a first purchase in train.csv.
    Min/max/std of prior purchase values and the historical gaps stay as computed.
    past_repeat_rate is not a cleaned column: engineered_rows sets it afterwards."""
    out = cleaned.copy()
    if edits.get("spend_365d") is not None:
        old = out["spend_365d"]
        new = float(edits["spend_365d"])
        out["prior_total_spend"] = (out["prior_total_spend"] + (new - old).where(old.notna(), 0)).clip(lower=new)
    for col, value in edits.items():
        if col in out.columns:
            out[col] = np.nan if value is None else float(value)
    count = out["prior_purchase_count"]
    out.loc[count.eq(0), ["prior_total_spend", "customer_tenure_days"]] = 0
    out["prior_mean_purchase_value"] = (out["prior_total_spend"] / count).where(count.gt(0))
    out["customer_tenure_days"] = np.fmax(out["customer_tenure_days"], out["days_since_previous_purchase"])
    return out


def check_history(values, recorded=None):
    """Check nested windows and preserve purchases already recorded before this date."""
    problems = []
    days = values.get("days_since_previous_purchase")
    if days is not None and (not math.isfinite(days) or days < 1 or days != int(days)):
        problems.append("days since the last purchase must be a positive whole number")
        days = None
    rate = values.get("past_repeat_rate")
    if rate is None or not 0 <= rate <= 1:
        problems.append("the past repeat rate must be between 0 and 1")

    recorded = {} if recorded is None else recorded
    last = recorded.get("days_since_previous_purchase")
    # Raw files may have negative day counts that cleaning has already repaired.
    if pd.notna(last) and last > 0 and days is not None and days > last:
        problems.append(f"the last recorded purchase was only {last:g} days ago")

    previous_count, previous_spend = 0, 0
    previous_added = 0
    for window in (*WINDOWS, None):
        period = f"the last {window} days" if window else "the full history"
        count_key = f"purchase_count_{window}d" if window else "prior_purchase_count"
        count = values.get(count_key)
        spend = values.get(f"spend_{window}d" if window else "prior_total_spend")
        if count is None or not math.isfinite(count) or count < 0 or count != int(count):
            problems.append(f"purchases in {period} must be a non-negative whole number")
            continue
        # A purchase added to a shorter window must also increase every longer
        # window, including the lifetime total, without erasing older purchases.
        known = recorded.get(count_key)
        if count < previous_count:
            problems.append(f"purchases in {period} cannot be fewer than in a shorter window")
        elif pd.notna(known) and count < known + previous_added:
            problems.append(f"purchases in {period} must include the {known:g} recorded purchases "
                            "and any additions in shorter windows")
        previous_added = max(0, count - known) if pd.notna(known) else 0
        if window is None:
            if count == 0 and any(pd.notna(values.get(col)) for col in
                                  ("prior_min_purchase_value", "prior_max_purchase_value", "prior_mean_gap_days")):
                problems.append("a first purchase cannot have earlier purchase amounts or gaps")
            if (count > 0) != (days is not None):
                problems.append("enter days since the last purchase only for customers with earlier purchases")
        elif days is not None and (days <= window) != (count > 0):
            expected = "at least one purchase" if days <= window else "zero purchases"
            problems.append(f"a last purchase {days:.0f} days ago requires {expected} in {period}")
        if spend is not None:
            if not math.isfinite(spend) or spend < 0:
                problems.append(f"spend in {period} must be a non-negative amount")
            elif count == 0 and spend > 0.01:
                problems.append(f"spend in {period} must be zero when there are no purchases")
            elif previous_spend is not None and spend < previous_spend - 0.01:
                problems.append(f"spend in {period} cannot be lower than in a shorter window")
            elif count == previous_count and previous_spend is not None and spend > previous_spend + 0.01:
                problems.append(f"spend in {period} must match the shorter window with the same purchases")
        previous_count, previous_spend = count, spend
    return problems


# --- Out-of-fold predictions: relative position, calibration, campaign -------------------------------

def relative_position(probability, oof):
    """Percent of validation purchases with a strictly lower return score."""
    sorted_oof = np.sort(oof["probability"].to_numpy())
    return 100 * np.searchsorted(sorted_oof, probability, side="left") / len(sorted_oof)


def _score_groups(oof, bins):
    """Group similar validation scores together, keeping ties in the same group."""
    p = oof["probability"].to_numpy()
    cuts = np.unique(np.quantile(p, np.arange(1, bins) / bins, method="lower"))
    cuts = cuts[cuts < p.max()]
    groups = oof.groupby(np.searchsorted(cuts, p, side="left"))
    table = groups.agg(mean_probability=("probability", "mean"), returned=("label", "mean"),
                       rows=("label", "size"))
    return table, cuts


def calibration_table(oof, bins=10):
    """Each point compares the mean prediction with the observed return frequency."""
    return _score_groups(oof, bins)[0]


def campaign(predictions, oof, share):
    """Rank one current purchase per customer, after scoring all purchases independently.

    Estimate non-returns using the calibration chart's historical frequencies.
    Keeping only the last validation row per customer would select for inactivity
    because the later purchases that reveal a return would replace earlier rows.
    """
    if not 0 < share <= 1:
        raise ValueError("Choose a share greater than zero and at most one.")
    dates = pd.to_datetime(predictions["purchase_date"], errors="coerce")
    if dates.isna().any() or predictions["customer_id"].isna().any():
        raise ValueError("Each purchase needs a date and customer ID.")
    latest = (predictions.assign(_date=dates).sort_values(["_date", "ID"])
              .drop_duplicates("customer_id", keep="last").drop(columns="_date"))
    count = math.ceil(round(share * len(latest), 12))
    selected = latest.sort_values(["probability", "ID"]).head(count)
    table, cuts = _score_groups(oof, 10)
    groups = np.searchsorted(cuts, selected["probability"], side="left")
    nonreturns = 1 - table["returned"].to_numpy()[groups]
    return selected, float(nonreturns.mean()), float(nonreturns.sum())


def campaign_list(selected):
    """One contact per row, with the purchase used to score that customer."""
    fields = ["ID", "customer_id", "purchase_date", "probability", "percentile"]
    return selected[[col for col in fields if col in selected]]


def parse_customer_ids(values):
    """Keep unknown integer IDs valid and avoid rounding large IDs through floats."""
    text = values.astype("string").str.strip()
    if not text.str.fullmatch(r"[+-]?[0-9]+(?:[.]0+)?", na=False).all():
        raise ValueError("Every customer_id must be a whole number, for example 258332.")
    try:
        return text.str.replace(r"[.]0+$", "", regex=True).astype("int64")
    except (ValueError, OverflowError) as exc:
        raise ValueError("A customer_id is outside the supported integer range.") from exc


def predict_batch(df, artifacts, one_by_one=False):
    """predict_one for every row of `df` (test.csv format): ID, probability, decision, spend,
    expected_value, segment. No row uses another: cleaning checks each row only against train.csv,
    so predicting all rows in one call gives exactly what each row gives alone (tests/check_client.py
    checks it), and takes about 1 s for test.csv instead of about 11 minutes row by row.
    one_by_one=True predicts each row in its own call."""
    rows = pd.DataFrame([complete_purchase(record, artifacts) for record in df.to_dict("records")])
    if one_by_one:
        return pd.concat([_predict_rows(rows.iloc[[i]], artifacts) for i in range(len(rows))], ignore_index=True)
    return _predict_rows(rows, artifacts)


def purchase_summary(purchases, predictions):
    """Describe scored purchases. A customer can appear in more than one group.

    Each forecast spans the 90 days after its purchase. Repeated purchases can
    cover the same future spend, so report the mean per purchase.
    """
    if not purchases["ID"].reset_index(drop=True).equals(predictions["ID"].reset_index(drop=True)):
        raise ValueError("Prediction rows do not match the purchases being summarised.")
    rows = predictions.assign(customer_id=purchases["customer_id"].to_numpy())
    metrics = dict(purchases=("ID", "size"), distinct_customers=("customer_id", "nunique"),
                   mean_probability=("probability", "mean"))
    if rows["segment"].notna().any():
        return rows.groupby("segment").agg(**metrics, mean_expected_spend=("expected_value", "mean"))
    decision = rows["decision"].map({True: "Will return", False: "Won't return"})
    return rows.groupby(decision).agg(**metrics)


def regression_predictions(result):
    """Generate the regression predictions for the returners."""
    if result["spend"].isna().any():
        raise ValueError("No spend for some rows: the regression model is missing (run main_regression.py).")
    returners = result[result["decision"]]
    return pd.DataFrame({"ID": returners["ID"].to_numpy(), TARGET: 1,
                         SPEND: returners["spend"].round(2).to_numpy()})


# --- Context for the app -----------------------------------------------------------------------

def customer_purchases(customer_id, purchase_date, history):
    """The customer's train.csv purchases before `purchase_date` (date, Total a Pagar and the categories,
    with their short names), for the chart."""
    past = history.loc[history["customer_id"] == customer_id, ["purchase_date", "Total a Pagar"] + CATEGORICALS]
    past = past.assign(**{col: past[col].map(lambda v, c=col: category_name(c, v)) for col in CATEGORICALS})
    past = past.assign(purchase_date=pd.to_datetime(past["purchase_date"])).dropna(subset=["purchase_date"])
    return past[past["purchase_date"] < pd.Timestamp(purchase_date)].sort_values("purchase_date")


def last_purchase(customer_id, purchase_date, history):
    """Date of the customer's last train.csv purchase before `purchase_date` (None if there is none)."""
    past = customer_purchases(customer_id, purchase_date, history)
    return None if past.empty else past["purchase_date"].iloc[-1].date()


def compare_to_train(row, history, columns):
    """Percentile of the purchase in each column, against all train.csv purchases (0-100)."""
    return {col: float((pd.to_numeric(history[col], errors="coerce").dropna() <= row[col]).mean() * 100)
            for col in columns if pd.notna(row.get(col))}


def category_number(value):
    """The number at the end of a category label, the same one clean_transactions keeps:
    "Maybe Tomorrow Payment 7" -> 7 (also "7" -> 7). None if the value is missing or has no number."""
    if pd.isna(value):
        return None
    match = re.search(r"(\d+)$", str(value).strip())
    return int(match.group(1)) if match else None


def category_name(col, value):
    """The short name shown in the app: "Maybe Tomorrow Payment 7" -> "Payment 7", missing -> "Not recorded".
    Only for display: what goes to the model is still the original value."""
    number = category_number(value)
    if number is None:
        return NOT_RECORDED if pd.isna(value) else str(value)
    return f"{CATEGORY_NAMES.get(col, col)} {number}"


def category_levels(history):
    """The levels of each categorical column seen in train.csv (the original labels, which the form sends
    to the model), sorted by their number: 2, 7, 9, 10, 12."""
    return {col: sorted(history[col].dropna().unique(), key=lambda label: (category_number(label) is None,
                                                                          category_number(label) or 0, str(label)))
            for col in CATEGORICALS}


# --- Customers page: clientes.csv next to the purchases --------------------------------------------

NOT_IN_CUSTOMERS = "Not in clientes.csv"


def place_code(value):
    """The short code of an anonymised place: "Country CT11: Land of ..." -> "CT11", missing -> "Not recorded"."""
    if pd.isna(value):
        return NOT_RECORDED
    match = re.search(r"\b[A-Z]+\d+\b", str(value))
    return match.group() if match else str(value)


def customer_profiles(customers):
    """One row per customer of clientes.csv, with the columns that can be grouped: country, commercial region
    and island (short codes) and the year they became a customer. The others are addresses or empty."""
    return pd.DataFrame({"customer_id": customers["customer_id"],
                         "country": customers["country_or_region"].map(place_code, na_action=None),
                         "region": customers["commercial_region"].map(place_code, na_action=None),
                         "island": customers["island"].map(place_code, na_action=None),
                         "since": customers["customer_since_year"]})


def add_profiles(purchases, profiles):
    """The purchases with their customer's profile. No purchase is lost: a customer who is not in
    clientes.csv goes to a group of their own."""
    out = purchases.merge(profiles, on="customer_id", how="left", validate="many_to_one", indicator=True)
    out["since"] = out["since"].map(lambda year: NOT_RECORDED if pd.isna(year) else f"{year:.0f}")
    out.loc[out.pop("_merge").eq("left_only"), ["country", "region", "island", "since"]] = NOT_IN_CUSTOMERS
    return out


def purchase_outcomes(history):
    """What happened in the 90 days after each train.csv purchase: returned (0/1) and, for the customers who
    returned, the spend (after cleaning, with the recovered targets: spend_targets)."""
    raw = prepare_raw(history)                             # without the empty rows
    return pd.DataFrame({"ID": raw["ID"], "customer_id": raw["customer_id"], "returned": raw[TARGET],
                         "spend": raw["ID"].map(spend_targets(history))})


def group_outcomes(purchases, column):
    """Per group of `column`: how many purchases and customers, the repeat rate, and the mean spend of the
    returners with a known spend (spend_known of them). Largest group first."""
    return (purchases.groupby(column)
            .agg(purchases=("ID", "size"), customers=("customer_id", "nunique"), repeat_rate=("returned", "mean"),
                 spend_known=("spend", "count"), mean_spend=("spend", "mean"))
            .sort_values("purchases", ascending=False, kind="stable"))


def at_risk_customers(predictions):
    """One row per customer whose latest purchase is in the "At risk" segment, highest spend first. As in the
    campaign planner, the latest purchase of a day is the one with the highest ID."""
    latest = (predictions.assign(_date=pd.to_datetime(predictions["purchase_date"])).sort_values(["_date", "ID"])
              .drop_duplicates("customer_id", keep="last").drop(columns="_date"))
    return latest[latest["segment"].eq(AT_RISK)].sort_values("spend", ascending=False)


# --- Explanations (src/explain.py, by Duarte) ---------------------------------------------------

def explain_purchase(row, artifacts, model="repeat", edits=None):
    """SHAP contributions of this purchase, summed per original variable (the one-hot levels of a
    column together), with the original values. None until src/explain.py exists.

    What this expects from src/explain.py (to agree with Duarte):
      shap_contributions(pipeline, X) -> pd.Series: one contribution per column the preprocessor
          outputs (its get_feature_names_out names), for the single row X;
      optionally lime_rules(pipeline, X, background) -> (DataFrame of rules and weights, fidelity R²).
    The background sample comes from the relevant training set. For the spend model,
    it contains only returners with verified spend. Older bundles without this sample
    can still explain trees with SHAP. Retrain the relevant model to enable LIME.
    Also returns base_value (the average purchase's output), prediction and units. For a spend model
    fitted on log1p(spend), the contributions are in log units: the sentences show them as % changes."""
    try:
        from src import explain
    except ImportError:
        return None
    bundle = artifacts["bundle"] if model == "repeat" else artifacts["regression"]
    if bundle is None:
        return None
    new = pd.DataFrame([row])
    params = (artifacts["horizon"], artifacts["smoothing"]) if model == "repeat" else artifacts["spend_settings"]
    X = model_inputs(new, artifacts["history"], artifacts["customers"], bundle["features"], *params, edits)
    background = bundle.get("background")
    try:
        contributions = explain.shap_contributions(bundle["pipeline"], X, background)
    except ValueError:                                  # e.g. a non-tree model in a bundle without background
        return None
    log_units = model == "spend" and bool(bundle.get("log_target"))
    by_feature = contributions.groupby(lambda name: original_feature(name, bundle["features"])).sum()
    table = pd.DataFrame({"feature": by_feature.index, "contribution": by_feature.to_numpy(),
                          "value": [X.iloc[0][f] if f in X.columns else np.nan for f in by_feature.index]})
    table = table.reindex(table["contribution"].abs().sort_values(ascending=False).index).reset_index(drop=True)
    table["sentence"] = [describe(f, v, c, percent=log_units)
                         for f, v, c in zip(table["feature"], table["value"], table["contribution"])]
    lime = (explain.lime_rules(bundle["pipeline"], X, background)
            if hasattr(explain, "lime_rules") and background is not None else None)
    return {"contributions": table, "lime": lime, "base_value": contributions.attrs.get("base_value"),
            "prediction": contributions.attrs.get("prediction"),
            "units": explain.spend_units(log_units) if model == "spend" else contributions.attrs.get("units")}


def original_feature(name, features):
    """The model input a preprocessor column comes from: "numeric__spend_365d" -> spend_365d,
    "categorical__payment_type_12" -> payment_type (one-hot levels belong to their column)."""
    short = name.split("__", 1)[-1]
    for feature in sorted(features, key=len, reverse=True):    # longest first: spend_365d before spend_36...
        if short == feature or short.startswith(feature + "_"):
            return feature
    return short


# Plain-language sentences for the most common inputs; the others use "name = value"
SENTENCES = {
    "purchase_count_365d": "Bought {v:.0f} times last year", "purchase_count_90d": "Bought {v:.0f} times in the last 90 days",
    "purchase_count_180d": "Bought {v:.0f} times in the last 180 days", "prior_purchase_count": "{v:.0f} purchases before this one",
    "spend_365d": "Spent {v:,.0f} EUR last year", "spend_90d": "Spent {v:,.0f} EUR in the last 90 days",
    "days_since_previous_purchase": "{v:.0f} days since the previous purchase",
    "prior_mean_gap_days": "Usually buys every {v:.0f} days", "past_repeat_rate": "Came back after {v:.0%} of past purchases",
    "customer_tenure_days": "Customer for {v:.0f} days", "Total a Pagar": "This purchase: {v:,.0f} EUR",
}


def describe(feature, value, contribution, percent=False):
    """One sentence for one contribution, e.g. "Bought 14 times last year (+0.18)". percent: the
    contribution is in log units (spend model on log1p), shown as the % change it makes, e.g. (+22%)."""
    effect = f"{np.expm1(contribution):+.0%}" if percent else f"{contribution:+.2f}"
    if feature in CATEGORY_NAMES:                       # a category: its short name, e.g. "Payment 7"
        text = (f"{feature.replace('_', ' ').capitalize()} not recorded" if pd.isna(value)
                else category_name(feature, value))
        return f"{text} ({effect})"
    if pd.isna(value):
        return f"{feature} not recorded ({effect})"
    try:
        text = SENTENCES[feature].format(v=float(value)) if feature in SENTENCES else f"{feature} = {value}"
    except (TypeError, ValueError):
        text = f"{feature} = {value}"
    return f"{text} ({effect})"
