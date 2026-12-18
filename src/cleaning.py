"""Rule-based cleaning of the raw transactions (notebook 01).

Each repair function fixes one problem using the customer's earlier purchases; clean_transactions
chains them in the order of notebook 01.
"""

import numpy as np
import pandas as pd

from src.data import (
    CATEGORICALS, add_candidate_features, flag_prior_maximum, mark_prior_maximum_missing,
    mark_rolling_spend_missing,
)

TARGET = "repeat_purchase_90d"
SPEND = "spend_next_90d"
AUDIT_COLUMNS = ["ID", "column", "original_value", "verified_value", "recovery_status"]


def rebuild_max(data, audit):
    """Put back the verified maxima; unresolved ones stay NaN."""
    result = data.copy()
    replacements = audit.set_index("ID")["verified_maximum"]
    flagged = result["ID"].isin(replacements.index)
    result.loc[flagged, "prior_max_purchase_value"] = result.loc[flagged, "ID"].map(replacements)
    return result


def rebuild_rolling_spend(data, audit):
    """Put back the verified rolling spends; unresolved ones stay NaN."""
    result = data.copy()
    for column, group in audit.groupby("spend_column"):
        replacements = group.set_index("ID")["verified_spend"]
        flagged = result["ID"].isin(replacements.index)
        result.loc[flagged, column] = result.loc[flagged, "ID"].map(replacements)
    return result


def _with_dates(history):
    return history.assign(purchase_date=pd.to_datetime(history["purchase_date"], errors="coerce"))


def _earlier_purchases(reference, customer, date):
    return reference.loc[reference["customer_id"].eq(customer) & reference["purchase_date"].lt(date)]


def _complete_history(past, count, total_spend, tolerance):
    """True when `past` holds exactly the customer's `count` earlier purchases: usable amounts that
    add up to their reported total spend."""
    amounts = past["Total a Pagar"]
    return (len(past) == count and amounts.notna().all() and np.isfinite(amounts).all() and amounts.ge(0).all()
            and np.isclose(amounts.sum(), total_spend, atol=tolerance, rtol=0))


def repair_negative_days(data, history, tolerance=0.01):
    """Replace negative days_since_previous_purchase / prior_mean_gap_days: first from the row's own
    tenure, count and the other gap, otherwise from the purchase dates when the history is complete."""
    days, mean = "days_since_previous_purchase", "prior_mean_gap_days"
    result = data.copy()
    base = data.reset_index(drop=True)
    n = base["prior_purchase_count"]
    n = n.where(np.isfinite(n) & n.ge(1) & n.eq(n.round()))
    tenure = base["customer_tenure_days"]
    tenure = tenure.where(np.isfinite(tenure) & tenure.ge(0))
    recency = base[days].where(base[days].between(0, tenure))
    avg_gap = base[mean].where(base[mean].between(0, tenure))

    # tenure = recency + (n - 1) * mean gap, solved for the negative one
    candidates = pd.DataFrame({days: (tenure - (n - 1) * avg_gap).where(n.gt(1)),
                               mean: (tenure - recency) / (n - 1).where(n.gt(1))})
    candidates.loc[n.eq(1), days] = tenure.loc[n.eq(1)]
    candidates = candidates.where(np.isfinite(candidates) & candidates.ge(0) & candidates.le(tenure, axis=0))

    reference = _with_dates(history)
    records = []
    for index, row in base.loc[base[[days, mean]].lt(0).any(axis=1)].iterrows():
        date = pd.to_datetime(row["purchase_date"], errors="coerce")
        past = _earlier_purchases(reference, row["customer_id"], date)
        complete = _complete_history(past, n.loc[index], row["prior_total_spend"], tolerance)
        for column in [days, mean]:
            if not row[column] < 0:
                continue
            value = candidates.at[index, column]
            status = "verified_from_row" if pd.notna(value) else "unresolved"
            if pd.isna(value) and complete:
                if column == days:
                    value = (date - past["purchase_date"].max()).days
                elif n.loc[index] > 1:
                    value = (past["purchase_date"].max() - past["purchase_date"].min()).days / (n.loc[index] - 1)
                if pd.notna(value):
                    status = "complete_history"
            result.loc[result["ID"].eq(row["ID"]), column] = value
            records.append((row["ID"], column, row[column], value, status))
    return result, pd.DataFrame(records, columns=AUDIT_COLUMNS)


def repair_missing_recency(data, history, tolerance=0.01):
    """Fill a missing days_since_previous_purchase (with earlier purchases): from the row's tenure,
    count and mean gap when that gives a whole number of days, otherwise from the purchase dates."""
    column = "days_since_previous_purchase"
    result = data.copy()
    reference = _with_dates(history)
    records = []
    for _, row in data.loc[data[column].isna() & data["prior_purchase_count"].gt(0)].iterrows():
        n, tenure, avg = row["prior_purchase_count"], row["customer_tenure_days"], row["prior_mean_gap_days"]
        valid_count = np.isfinite(n) and n == int(n)
        value = np.nan
        if valid_count and pd.notna(tenure) and np.isfinite(tenure) and tenure >= 0:
            if n == 1:
                value = tenure
            elif pd.notna(avg) and np.isfinite(avg) and avg >= 0:
                value = tenure - (n - 1) * avg
        valid_value = (np.isfinite(value) and -1e-8 <= value <= tenure + 1e-8
                       and np.isclose(value, np.rint(value), atol=1e-8, rtol=0))
        value = float(np.rint(value)) if valid_value else np.nan
        status = "verified_from_row" if pd.notna(value) else "unresolved"

        if pd.isna(value):
            date = pd.to_datetime(row["purchase_date"], errors="coerce")
            past = _earlier_purchases(reference, row["customer_id"], date)
            if valid_count and _complete_history(past, n, row["prior_total_spend"], tolerance):
                value = (date - past["purchase_date"].max()).days
                status = "complete_history"
        result.loc[result["ID"].eq(row["ID"]), column] = value
        records.append((row["ID"], column, np.nan, value, status))
    return result, pd.DataFrame(records, columns=AUDIT_COLUMNS)


def repair_missing_mean_gap(data):
    """Fill a missing prior_mean_gap_days (2+ earlier purchases) as (tenure - recency) / (n - 1)."""
    result = data.copy()
    column = "prior_mean_gap_days"
    n, tenure, recency = data["prior_purchase_count"], data["customer_tenure_days"], data["days_since_previous_purchase"]
    eligible = data[column].isna() & n.ge(2)
    valid_count = np.isfinite(n) & n.ge(2) & n.eq(n.round())
    valid_timing = np.isfinite(tenure) & tenure.ge(0) & np.isfinite(recency) & recency.between(0, tenure)
    candidate = (tenure - recency) / (n - 1).where(valid_count)
    candidate = candidate.where(valid_timing & np.isfinite(candidate))

    audit = data.loc[eligible, ["ID", "prior_purchase_count", column]].rename(columns={column: "original_value"})
    audit["verified_value"] = candidate.loc[eligible].to_numpy()
    audit["recovery_status"] = np.where(audit["verified_value"].notna(), "verified_from_row", "unresolved")
    result.loc[eligible, column] = candidate.loc[eligible].to_numpy()
    return result, audit


def recover_spending_targets(data, tolerance=0.01):
    """Fill a missing spend_next_90d of a returning customer with the sum of their purchases in the
    next 90 days, when the counts and totals show that no purchase in that window is missing."""
    result = data.copy()
    missing = result[TARGET].eq(1) & result[SPEND].isna()
    repairs = result.loc[missing, ["ID", "customer_id"]].set_index("ID")
    repairs["verified_spend"] = np.nan
    repairs["method"] = "unresolved"

    dated = result.dropna(subset=["customer_id", "purchase_date"])
    for _, group in dated.sort_values(["customer_id", "purchase_date"]).groupby("customer_id"):
        if group["purchase_date"].duplicated().any():          # same-day purchases: order unknown
            continue
        dates = group["purchase_date"].to_numpy()
        paid = group["Total a Pagar"].to_numpy(dtype=float, na_value=np.nan)
        counts = group["prior_purchase_count"].to_numpy(dtype=float, na_value=np.nan)
        totals = group["prior_total_spend"].to_numpy(dtype=float, na_value=np.nan)
        repeat = group[TARGET].to_numpy()

        def complete_between(i, j):
            """No purchase missing between rows i and j: counts grow by j - i, totals by the amounts."""
            ends_count, ends_total, amounts = counts[[i, j]], totals[[i, j]], paid[i:j + 1]
            return (np.isfinite(ends_count).all() and (ends_count >= 0).all()
                    and (ends_count == np.floor(ends_count)).all() and counts[j] - counts[i] == j - i
                    and np.isfinite(ends_total).all() and (ends_total >= 0).all()
                    and np.isfinite(amounts).all() and (amounts >= 0).all()
                    and np.isclose(totals[j] - totals[i], paid[i:j].sum(), atol=tolerance, rtol=0))

        for i, row_id in enumerate(group["ID"].to_numpy()):
            if row_id not in repairs.index:
                continue
            end = dates[i] + np.timedelta64(90, "D")
            inside = np.flatnonzero((dates > dates[i]) & (dates <= end))
            if not len(inside):
                continue
            closing = np.flatnonzero(dates >= end)
            method = None
            if len(closing) and complete_between(i, int(closing[0])):
                method = "verified_with_later_purchase"          # a purchase after the window closes it
            elif repeat[inside[-1]] == 0 and complete_between(i, int(inside[-1])):
                method = "verified_with_no_further_purchase"     # the last one in it has no repeat
            if method is not None:
                repairs.at[row_id, "verified_spend"] = round(float(paid[inside].sum()), 2)
                repairs.at[row_id, "method"] = method

    result.loc[missing, SPEND] = result.loc[missing, "ID"].map(repairs["verified_spend"]).to_numpy()
    return result, repairs.reset_index()


def clean_transactions(data, history, is_train):
    """Clean raw purchases. `history` (the training purchases) is what each row is checked against.
    Rows are dropped only when is_train is True."""
    out = data.copy()
    out["purchase_date"] = pd.to_datetime(out["purchase_date"])

    if is_train:
        # 01, Section 2: drop the empty rows (only ID, customer and target filled)
        predictors = out.columns.drop(["ID", "customer_id", TARGET, SPEND])
        out = out.loc[~out[predictors].isna().all(axis=1)].copy()

    # 01, Section 3.2: mean of past purchases = total spend / number of purchases
    has_history = out["prior_purchase_count"] > 0
    out["prior_mean_purchase_value"] = (out["prior_total_spend"] / out["prior_purchase_count"]).where(has_history)

    # 01, Section 3.3: impossible maxima set to NaN, then the verifiable ones rebuilt
    flagged = flag_prior_maximum(out)
    out, max_audit = mark_prior_maximum_missing(out, history=history, flagged_ids=flagged["ID"])
    out = rebuild_max(out, max_audit)

    # 01, Section 3.4: invalid rolling spend set to NaN, then the verifiable ones rebuilt
    out, rolling_audit = mark_rolling_spend_missing(out, history=history)
    out = rebuild_rolling_spend(out, rolling_audit)

    # 01, Sections 3.5-3.7: negative day counts, missing recency, missing mean gap
    out, _ = repair_negative_days(out, history=history)
    out, _ = repair_missing_recency(out, history=history)
    out, _ = repair_missing_mean_gap(out)

    if is_train:
        # 01, Section 5: recover missing spend targets from later purchases
        out, _ = recover_spending_targets(out)

    # 01, Section 6: keep only the number of each anonymised category label, as text
    for col in CATEGORICALS:
        out[col] = out[col].astype("string").str.strip().str.extract(r"(\d+)$", expand=False)
    return out


def predictors(raw, is_train, history, lookup, features, labelled=None, label_horizon_days=90,
               past_repeat_smoothing=5):
    """Raw purchases -> clean_transactions -> add_candidate_features, indexed by ID, only `features`.
    `history` is what cleaning checks against; `labelled` is what past_repeat_rate learns from
    (default: the rows themselves when they have labels); `lookup` is the customer table (island flag and geography)."""
    cleaned = clean_transactions(raw, history=history, is_train=is_train)
    engineered = add_candidate_features(cleaned, lookup, labelled=labelled, label_horizon_days=label_horizon_days,
                                        past_repeat_smoothing=past_repeat_smoothing, requested_features=features)
    return engineered.set_index("ID")[features]
