"""Data loading, consistency checks against the purchase history, and candidate features."""

import re
from numbers import Integral

import numpy as np
import pandas as pd


LABEL = "repeat_purchase_90d"     # the classification target (also TARGET in src/cleaning.py)

# The six category columns, defined once for the whole project
CATEGORICALS = ["payment_type", "salesperson", "commercial_zone",
                "transport_method", "warehouse", "document_series"]
PROFILE_FEATURES = ("country_or_region", "commercial_region")
SPENDING_FEATURES = ("annual_sin", "annual_cos", "recent_excess", "historical_pace")


def load_data(path: str) -> pd.DataFrame:
    """Load the raw dataset from a CSV file."""
    return pd.read_csv(path)


def load_clean(path):
    """Load a cleaned file from data/processed/ with the right types: category labels as text
    (they are numbers like "7", read as numbers otherwise) and purchase_date as a date."""
    return pd.read_csv(path, dtype={col: str for col in CATEGORICALS}, parse_dates=["purchase_date"])


# Inspect whether reported earlier purchases exist in a reference table.
#
# This module never modifies its input tables. When checking validation or test
# rows for use in a prediction pipeline, pass only the corresponding training
# transactions as ``history``. A matching count does not verify spend values.


def check_prior_transactions(data, history):
    """Compare each prior_purchase_count with strictly earlier reference rows.

    count_difference = reported count - number of earlier rows found.
    Positive differences indicate unavailable transactions in the reference.
    Negative differences indicate more reference rows than the reported count.
    Undated reference rows cannot be assigned to a historical time window.
    """
    reference = history[["customer_id", "purchase_date"]].copy()
    reference["purchase_date"] = pd.to_datetime(
        reference["purchase_date"], errors="coerce"
    )
    reference = reference.dropna(subset=["customer_id", "purchase_date"])
    dates_by_customer = {
        customer: group["purchase_date"].sort_values().to_numpy()
        for customer, group in reference.groupby("customer_id")
    }

    result = data[
        ["ID", "customer_id", "purchase_date", "prior_purchase_count"]
    ].copy()
    result["purchase_date"] = pd.to_datetime(
        result["purchase_date"], errors="coerce"
    )

    counts, statuses = [], []
    columns = ["customer_id", "purchase_date", "prior_purchase_count"]
    for customer, date, expected in result[columns].itertuples(
        index=False, name=None
    ):
        if (
            pd.isna(customer)
            or pd.isna(date)
            or pd.isna(expected)
            or not np.isfinite(expected)
            or expected < 0
            or expected != int(expected)
        ):
            counts.append(pd.NA)
            statuses.append("cannot_check")
            continue

        dates = dates_by_customer.get(customer)
        found = 0 if dates is None else int(
            np.searchsorted(dates, date.to_datetime64(), side="left")
        )
        counts.append(found)
        if found == expected:
            statuses.append("count_matches")
        elif found < expected:
            statuses.append("fewer_found")
        else:
            statuses.append("more_found")

    result["prior_transactions_found"] = pd.array(counts, dtype="Int64")
    result["count_difference"] = (
        result["prior_purchase_count"] - result["prior_transactions_found"]
    )
    result["status"] = statuses
    return result


def flag_prior_maximum(data, tolerance=0.01):
    """Inspect inconsistent maxima without changing the input data."""
    n = data["prior_purchase_count"]
    total = data["prior_total_spend"]
    minimum = data["prior_min_purchase_value"]
    maximum = data["prior_max_purchase_value"]
    std = data["prior_std_purchase_value"]

    mean = total / n.where(n > 0)

    upper_from_min = total - (n - 1) * minimum
    upper_from_std = mean + std * np.sqrt((n - 1).clip(lower=0))

    upper_limit = pd.concat(
        [total, upper_from_min, upper_from_std], axis=1
    ).min(axis=1)

    invalid = (n > 0) & (
        (maximum < mean - tolerance)
        | (maximum > upper_limit + tolerance)
    )

    columns = [
        "ID",
        "customer_id",
        "prior_purchase_count",
        "prior_total_spend",
        "prior_min_purchase_value",
        "prior_max_purchase_value",
        "prior_std_purchase_value",
    ]

    flagged = data.loc[invalid, columns].copy()
    flagged["recomputed_mean"] = mean.loc[invalid]
    flagged["upper_from_min"] = upper_from_min.loc[invalid]
    flagged["upper_from_std"] = upper_from_std.loc[invalid]
    flagged["upper_limit"] = upper_limit.loc[invalid]

    return flagged

def _numeric(frame, column):
    return pd.to_numeric(frame[column], errors="coerce").astype(float)


def _valid_count(values):
    return np.isfinite(values) & values.ge(0) & values.eq(values.round())


def _purchases_by_customer(history):
    """Keep dated transactions, including those with an unusable amount."""
    reference = history[["customer_id", "purchase_date", "Total a Pagar"]].copy()
    reference["purchase_date"] = pd.to_datetime(reference["purchase_date"], errors="coerce")
    reference["Total a Pagar"] = pd.to_numeric(reference["Total a Pagar"], errors="coerce")
    reference = reference.dropna(subset=["customer_id", "purchase_date"])
    return reference.groupby("customer_id")


def _prepare_history(history):
    if "ID" in history and (
        history["ID"].isna().any() or not history["ID"].is_unique
    ):
        raise ValueError("history must have non-missing, unique transaction IDs.")
    prepared = {}
    for customer, group in _purchases_by_customer(history):
        group = group.sort_values("purchase_date")
        dates = group["purchase_date"].to_numpy(dtype="datetime64[ns]")
        amounts = group["Total a Pagar"].to_numpy(dtype=float, na_value=np.nan)
        usable = np.isfinite(amounts) & (amounts >= 0)
        prepared[customer] = (
            dates,
            np.r_[0.0, np.cumsum(np.where(usable, amounts, 0.0))],
            np.r_[0, np.cumsum(~usable)],
        )
    return prepared


def _window_history(base, prepared, days):
    counts, sums, bad_amounts = [], [], []
    for customer, date in base[
        ["customer_id", "purchase_date"]
    ].itertuples(index=False, name=None):
        if pd.isna(customer) or pd.isna(date):
            counts.append(np.nan)
            sums.append(np.nan)
            bad_amounts.append(np.nan)
            continue
        customer_history = prepared.get(customer)
        if customer_history is None:
            counts.append(0)
            sums.append(0.0)
            bad_amounts.append(0)
            continue
        dates, prefix_spend, prefix_bad = customer_history
        end = date.to_datetime64().astype("datetime64[ns]")
        start = end - np.timedelta64(days, "D")
        left = np.searchsorted(dates, start, side="left")
        right = np.searchsorted(dates, end, side="left")
        counts.append(int(right - left))
        sums.append(float(prefix_spend[right] - prefix_spend[left]))
        bad_amounts.append(int(prefix_bad[right] - prefix_bad[left]))
    return pd.DataFrame({
        "transactions_found": counts,
        "observed_spend": sums,
        "unusable_amounts": bad_amounts,
    }, index=base.index)


def _consistent_candidate(candidates, info, historical_total, tolerance):
    values = pd.DataFrame(candidates, index=info.index)
    values = values.where(np.isfinite(values))
    consistent = (
        values.notna().any(axis=1)
        & values.max(axis=1).sub(values.min(axis=1)).le(tolerance)
    )
    verified = values.bfill(axis=1).iloc[:, 0].where(consistent)
    valid = (
        verified.ge(0)
        & (~np.isfinite(historical_total) | verified.le(historical_total + tolerance))
        & (
            ~info["usable_history"]
            | verified.ge(info["observed_spend"] - tolerance)
        )
        & (
            ~info["complete_window_history"]
            | verified.sub(info["observed_spend"]).abs().le(tolerance)
        )
        & (
            info["transactions_found"].isna()
            | info["transactions_found"].le(info["expected_count"])
        )
    )
    return verified.where(valid)


_MAXIMUM_AUDIT_COLUMNS = [
    "ID", "customer_id", "purchase_date", "original_maximum",
    "prior_purchase_count", "prior_transactions_found", "count_difference",
    "prior_total_spend", "observed_prior_spend", "spend_difference",
    "observed_maximum", "verified_maximum", "recovery_status", "reason",
]


def _maximum_recovery(record, all_usable, tolerance):
    """Return the status and the first reason that applies, in audit order."""
    count = record["prior_purchase_count"]
    total = record["prior_total_spend"]
    missing_count = record["count_difference"]
    missing_spend = record["spend_difference"]
    valid = (
        pd.notna(count) and np.isfinite(count) and count > 0 and count == int(count)
        and pd.notna(total) and np.isfinite(total) and total >= 0
    )
    if not valid:
        return "unresolved", "Historical count or total is missing/invalid."
    if not all_usable:
        return "unresolved", "An earlier dated row has an unusable purchase amount."
    if missing_count < 0:
        return "unresolved", "Found more earlier rows than the reported count."
    if missing_spend < -tolerance:
        return "unresolved", "Observed spend exceeds the reported historical total."
    if record["prior_transactions_found"] == 0:
        return "unresolved", "No usable earlier training transactions are available."
    if missing_count == 0 and abs(missing_spend) <= tolerance:
        return "complete_history", "Earlier transaction count and total spend both match."
    if missing_count > 0 and missing_spend <= record["observed_maximum"] + tolerance:
        return ("incomplete_but_max_verified",
                "Unobserved spend cannot exceed the largest observed purchase.")
    return "unresolved", "Available history and totals do not establish the maximum."


def _maximum_audit_row(row, histories, tolerance):
    """Check only the customer's purchases strictly before the flagged row."""
    record = dict.fromkeys(_MAXIMUM_AUDIT_COLUMNS, np.nan)
    record.update(
        ID=row.ID, customer_id=row.customer_id, purchase_date=row.purchase_date,
        original_maximum=row.prior_max_purchase_value,
        prior_purchase_count=row.prior_purchase_count, prior_total_spend=row.prior_total_spend,
    )
    if pd.isna(row.customer_id) or pd.isna(row.purchase_date):
        record.update(recovery_status="unresolved", reason="Missing customer ID or purchase date.")
        return record

    history = histories.get(row.customer_id)
    if history is None:
        amounts = pd.Series(dtype=float)
    else:
        amounts = history.loc[history["purchase_date"] < row.purchase_date, "Total a Pagar"]
    usable = (np.isfinite(amounts) & amounts.ge(0)).fillna(False)
    observed = amounts.loc[usable]
    spend = float(observed.sum())
    record.update(
        prior_transactions_found=len(amounts),
        count_difference=row.prior_purchase_count - len(amounts),
        observed_prior_spend=spend,
        spend_difference=row.prior_total_spend - spend,
        observed_maximum=float(observed.max()),
    )
    status, reason = _maximum_recovery(record, usable.all(), tolerance)
    record.update(recovery_status=status, reason=reason)
    if status != "unresolved":
        record["verified_maximum"] = record["observed_maximum"]
    return record


def mark_prior_maximum_missing(data, history, flagged_ids, tolerance=0.01):
    """Return a copy with flagged maxima set to NaN and a recovery audit.

    Use only training rows available to this fold as history. Given reliable
    prior counts, totals and non-negative purchase amounts, the maximum can
    be verified from complete history or when the missing spend cannot exceed
    the observed maximum. The tolerance is in EUR. Only the audit contains
    verified replacements, which rebuild_max applies in a separate step.
    """
    if not np.isfinite(tolerance) or tolerance < 0:
        raise ValueError("tolerance must be finite and non-negative.")
    if data["ID"].isna().any() or not data["ID"].is_unique:
        raise ValueError("data must contain non-missing, unique transaction IDs.")

    flagged_ids = set(flagged_ids)
    unknown_ids = flagged_ids.difference(data["ID"])
    if unknown_ids:
        raise ValueError("Some flagged IDs are not present in data.")

    result = data.copy()
    flagged_mask = result["ID"].isin(flagged_ids)
    selected = result.loc[flagged_mask, [
        "ID", "customer_id", "purchase_date", "prior_purchase_count",
        "prior_total_spend", "prior_max_purchase_value",
    ]].copy()
    selected["purchase_date"] = pd.to_datetime(
        selected["purchase_date"], errors="coerce"
    )
    for column in ["prior_purchase_count", "prior_total_spend"]:
        selected[column] = pd.to_numeric(selected[column], errors="coerce")

    histories = {customer: group for customer, group in _purchases_by_customer(history)}
    records = [_maximum_audit_row(row, histories, tolerance)
               for row in selected.itertuples(index=False)]
    result.loc[flagged_mask, "prior_max_purchase_value"] = np.nan
    return result, pd.DataFrame(records, columns=_MAXIMUM_AUDIT_COLUMNS)


def _annual_from_cumulative(base, history, lifetime_count, total, expected, sentinel):
    """Subtract cumulative spend at the last purchase before the 365-day window."""
    missing = pd.Series(np.nan, index=base.index)
    if not {"prior_purchase_count", "prior_total_spend"}.issubset(history.columns):
        return missing

    # If N of the customer's L prior purchases are in the year, purchase L-N
    # must be the last one outside it. Its own prior count must be L-N-1.
    outside = lifetime_count - expected
    query = pd.DataFrame({
        "customer_id": base["customer_id"].astype(object),
        "start": base["purchase_date"].astype("datetime64[ns]") - pd.Timedelta(days=365),
    }).dropna()
    past = history[["customer_id", "purchase_date", "prior_purchase_count",
                    "prior_total_spend", "Total a Pagar"]].copy()
    past["purchase_date"] = pd.to_datetime(past["purchase_date"], errors="coerce").astype("datetime64[ns]")
    past = past.dropna(subset=["customer_id", "purchase_date"])
    if query.empty or past.empty:
        return missing

    # The left endpoint belongs to the year. Do not select it as an anchor.
    past["customer_id"] = past["customer_id"].astype(object)
    past["ambiguous"] = past.duplicated(["customer_id", "purchase_date"], keep=False)
    anchor = pd.merge_asof(
        query.sort_values("start").reset_index(), past.sort_values("purchase_date"),
        by="customer_id", left_on="start", right_on="purchase_date",
        direction="backward", allow_exact_matches=False,
    ).set_index("index").reindex(base.index)
    paid = _numeric(anchor, "Total a Pagar")
    before = _numeric(anchor, "prior_total_spend")
    valid = (
        _valid_count(lifetime_count) & _valid_count(expected) & outside.gt(0)
        & _numeric(anchor, "prior_purchase_count").eq(outside - 1)
        & anchor["ambiguous"].eq(False)
        & total.between(0, sentinel, inclusive="left")
        & before.between(0, sentinel, inclusive="left")
        & paid.between(0, sentinel, inclusive="left")
    )
    return (total - (before + paid)).round(2).where(valid)


def _validate_spend_windows(data, windows, tolerance):
    """Distinguish requested changes from other windows available as evidence."""
    windows = tuple(windows)
    if not windows or any(
        isinstance(days, bool) or not isinstance(days, Integral) or days <= 0
        for days in windows
    ):
        raise ValueError("windows must contain positive integer day counts.")
    windows = tuple(sorted(set(int(days) for days in windows)))

    if not np.isfinite(tolerance) or tolerance < 0:
        raise ValueError("tolerance must be finite and non-negative.")
    if data["ID"].isna().any() or not data["ID"].is_unique:
        raise ValueError("data must have non-missing, unique transaction IDs.")

    for days in windows:
        needed = {f"spend_{days}d", f"purchase_count_{days}d"}
        if not needed.issubset(data.columns):
            raise ValueError(f"Missing spend/count columns for {days} days.")

    available = sorted({
        int(match.group(1))
        for column in data.columns
        if (match := re.fullmatch(r"spend_(\d+)d", column))
        and int(match.group(1)) > 0
        and f"purchase_count_{match.group(1)}d" in data.columns
    })
    return windows, available


def _window_inputs(base, prepared, days):
    """Find the counts and independent spend estimates for one window."""
    lifetime_count = base["prior_purchase_count"]
    total = base["prior_total_spend"]
    expected = _numeric(base, f"purchase_count_{days}d")
    info = _window_history(base, prepared, days)
    info["expected_count"] = expected
    info["count_valid"] = _valid_count(expected)
    info["usable_history"] = (
        info["count_valid"] & info["transactions_found"].notna()
        & info["transactions_found"].le(expected)
        & info["unusable_amounts"].eq(0)
    )
    info["complete_window_history"] = (
        info["usable_history"] & info["transactions_found"].eq(expected)
    )
    info["all_history"] = (
        info["count_valid"] & _valid_count(lifetime_count) & expected.eq(lifetime_count)
    )
    seeds = {
        "complete_history": info["observed_spend"].where(info["complete_window_history"]),
        "zero_count": pd.Series(0.0, index=base.index).where(info["count_valid"] & expected.eq(0)),
        "all_history": total.where(info["all_history"] & total.ge(0)),
    }
    return info, seeds


def _window_evidence(base, history, available, tolerance):
    """Check each window independently before comparing windows with equal counts."""
    prepared = _prepare_history(history)
    total = base["prior_total_spend"]
    information, annual_evidence = {}, {}
    for days in available:
        info, seeds = _window_inputs(base, prepared, days)
        info["seed"] = _consistent_candidate(seeds, info, total, tolerance)
        information[days] = info
        if days == 365:
            annual_evidence.update(seeds)

    # Equal counts in nested windows mean they cover the same purchases.
    # Always compare the independent estimates so the order cannot affect them.
    for days, info in information.items():
        candidates = {"own_window": info["seed"]}
        for other, source in information.items():
            if other == days:
                continue
            same_count = (
                info["count_valid"] & source["count_valid"]
                & info["expected_count"].eq(source["expected_count"])
            )
            candidates[f"same_count_{other}d"] = source["seed"].where(same_count)

        info["verified_spend"] = _consistent_candidate(candidates, info, total, tolerance)
        if days == 365:
            # Annual recovery must detect disagreement between any two sources.
            annual_evidence.update(candidates)
    return information, annual_evidence


def _spend_issues(base, days, information, tolerance, sentinel):
    """Keep all reasons for rejecting a reported amount, in audit order."""
    info = information[days]
    original = base[f"spend_{days}d"]
    spend = _numeric(base, f"spend_{days}d")
    expected = info["expected_count"]
    verified = info["verified_spend"]
    total = base["prior_total_spend"]
    reasons = pd.DataFrame({
        "sentinel": spend.eq(sentinel),
        "negative": spend.lt(0),
        "non_numeric": original.notna() & spend.isna(),
        "non_finite": spend.notna() & ~np.isfinite(spend),
        "above_historical_total": spend.gt(total + tolerance),
        "nonzero_without_purchases": (
            info["count_valid"] & expected.eq(0) & spend.abs().gt(tolerance)
        ),
        "all_history_count_but_different_spend": (
            info["all_history"] & spend.sub(total).abs().gt(tolerance)
        ),
        "below_observed_spend": (
            info["usable_history"]
            & spend.lt(info["observed_spend"] - tolerance)
        ),
        "complete_history_spend_mismatch": (
            info["complete_window_history"]
            & spend.sub(info["observed_spend"]).abs().gt(tolerance)
        ),
        "different_from_verified_spend": (
            verified.notna() & spend.sub(verified).abs().gt(tolerance)
        ),
    }, index=base.index)

    for other, source in information.items():
        anchor = source["verified_spend"]
        if other < days:
            reasons[f"below_verified_{other}d_spend"] = spend.lt(anchor - tolerance)
        elif other > days:
            reasons[f"above_verified_{other}d_spend"] = spend.gt(anchor + tolerance)

    reasons = reasons.fillna(False)
    invalid = original.notna() & reasons.any(axis=1)
    return spend, reasons, invalid


def _annual_recovery(base, history, information, annual_evidence, tolerance, sentinel):
    """Require agreement with shorter windows and the pre-window balance."""
    annual_evidence = annual_evidence.copy()
    info = information[365]
    expected = info["expected_count"]
    lifetime_count = base["prior_purchase_count"]
    total = base["prior_total_spend"]
    counts_ok = info["count_valid"] & (
        lifetime_count.isna()
        | (_valid_count(lifetime_count) & expected.le(lifetime_count))
    )
    lower_bounds = [info["observed_spend"]]

    for shorter, short_info in information.items():
        if shorter >= 365:
            continue
        shorter_spend = short_info["checked_spend"]
        short_count = short_info["expected_count"]

        # Purchases in the part of the year outside the shorter window.
        outer_count = expected - short_count
        outer_found = info["transactions_found"] - short_info["transactions_found"]

        counts_ok &= short_count.isna() | (
            short_info["count_valid"] & outer_count.ge(0)
            & (
                short_info["transactions_found"].isna()
                | short_info["transactions_found"].le(short_count)
            )
            & (outer_found.isna() | outer_found.le(outer_count))
        )

        # If there were no additional purchases, both spends must match.
        annual_evidence[f"checked_spend_{shorter}d"] = shorter_spend.where(
            outer_count.eq(0)
        )
        lower_bounds.append(shorter_spend)

    balance = _annual_from_cumulative(base, history, lifetime_count, total, expected, sentinel)
    annual_evidence["cumulative_history"] = balance
    verified = _consistent_candidate(annual_evidence, info, total, tolerance)
    lower_bound = pd.concat(lower_bounds, axis=1).max(axis=1)
    verified = verified.where(
        counts_ok & verified.ne(sentinel)
        & (lower_bound.isna() | verified.ge(lower_bound - tolerance))
    )
    return verified, balance


def _spend_audit(base, days, info, spend, reasons, tolerance):
    """Describe the checks for one window. Complete history takes priority."""
    column = f"spend_{days}d"
    expected = info["expected_count"]
    verified = info["verified_spend"]
    audit = base[["ID", "customer_id", "purchase_date"]].copy()
    audit["window_days"] = days
    audit["spend_column"] = column
    audit["original_spend"] = base[column]
    audit["expected_count"] = expected
    audit["transactions_found"] = info["transactions_found"]
    audit["count_difference"] = expected - info["transactions_found"]
    audit["observed_spend"] = info["observed_spend"]
    audit["unusable_amounts"] = info["unusable_amounts"]
    audit["prior_purchase_count"] = base["prior_purchase_count"]
    audit["prior_total_spend"] = base["prior_total_spend"]
    audit["complete_window_history"] = info["complete_window_history"]
    audit["verified_spend"] = verified
    audit["recovery_status"] = "unresolved"
    audit.loc[verified.notna(), "recovery_status"] = "verified_from_row"
    if days == 365:
        from_balance = verified.notna() & info["balance"].notna()
        audit.loc[from_balance, "recovery_status"] = "cumulative_history"
    audit.loc[
        verified.notna() & info["complete_window_history"], "recovery_status"
    ] = "complete_history"
    audit["sign_flip_verified"] = (
        spend.lt(0) & spend.abs().sub(verified).abs().le(tolerance)
    )

    reason = pd.Series("", index=base.index, dtype=object)
    for label in reasons.columns:
        reason += np.where(reasons[label], label + "; ", "")
    audit["reason"] = reason.str.rstrip("; ")
    return audit


def mark_rolling_spend_missing(
    data, history, windows=(30, 90, 180, 365), tolerance=0.01, sentinel=1e9
):
    """Return (cleaned_copy, audit), checking the requested rolling windows.

    Each integer N uses spend_Nd, purchase_count_Nd and reference purchases
    in [purchase_date - N days, purchase_date). Supply the training history
    available to the fold when checking validation or test purchases.

    Invalid recorded amounts are set to NaN. An already missing spend_365d
    also enters the audit when its amount can be recovered within tolerance.
    original_spend is missing on these extra audit rows, and reason is
    "verified_missing_annual_spend". rebuild_rolling_spend applies the
    amounts in verified_spend. Unresolved annual blanks stay missing.

    Shorter windows can confirm the annual spend when purchase counts
    match. A cumulative balance immediately before the window can also
    verify it. Only requested windows are modified.
    """
    windows, available = _validate_spend_windows(data, windows, tolerance)
    result = data.copy()
    # Use row positions internally, preserving the caller's index on the result.
    base = data.reset_index(drop=True)
    base["purchase_date"] = pd.to_datetime(base["purchase_date"], errors="coerce")
    for column in ("prior_total_spend", "prior_purchase_count"):
        base[column] = _numeric(base, column)
    information, annual_evidence = _window_evidence(base, history, available, tolerance)

    # Check shorter windows first, even if only annual spend was requested.
    check_windows = set(windows)
    if 365 in windows:
        check_windows.update(days for days in available if days < 365)

    audits = []
    for days in sorted(check_windows):
        info = information[days]
        spend, reasons, invalid = _spend_issues(base, days, information, tolerance, sentinel)
        if 365 in windows and days < 365:
            info["checked_spend"] = spend.where(info["count_valid"] & ~invalid)
        if days not in windows:
            continue

        column = f"spend_{days}d"
        audit_rows = invalid
        if days == 365:
            verified, balance = _annual_recovery(
                base, history, information, annual_evidence, tolerance, sentinel
            )
            # Keep the independent checks intact for any longer windows.
            info = info.assign(verified_spend=verified, balance=balance)
            recovered_blank = base[column].isna() & verified.notna()
            reasons["verified_missing_annual_spend"] = recovered_blank
            audit_rows = invalid | recovered_blank

        audit = _spend_audit(base, days, info, spend, reasons, tolerance)
        if audit_rows.any():
            audits.append(audit.loc[audit_rows].copy())
        if invalid.any():
            result.loc[invalid.to_numpy(), column] = np.nan

    if not audits:
        return result, audit.iloc[:0].copy()  # Preserve the last requested window's schema.
    return result, pd.concat(audits, ignore_index=True)


def future_spend(group, days=90):
    """Sum of Total a Pagar of one customer's later purchases within `days` after each purchase."""
    dates = group["purchase_date"].to_numpy()
    amounts = group["Total a Pagar"].to_numpy()

    totals = []
    for date in dates:
        in_window = (
            (dates > date)
            & (dates <= date + np.timedelta64(days, "D"))
        )
        totals.append(amounts[in_window].sum())

    return pd.Series(totals, index=group.index, dtype=float)


def past_repeat_features(data, labelled, label_horizon_days=90, smoothing=5):
    """past_labels_known and past_repeat_rate for each row of `data`, from the labelled history.

    For a purchase of customer c on date t, the labels used are those of c's purchases in `labelled`
    dated strictly before t - label_horizon_days: a 90-day label is only known once its 90 days
    have passed, so no label from the future is ever used. Rows without a date or a label in
    `labelled` (e.g. the empty rows) are ignored.
      past_labels_known = n, the number of those labels (0 when none is known yet)
      past_repeat_rate  = (repeats + prior * m) / (n + m), with m = `smoothing` (m = 0: the raw rate)
    The prior is the repeat rate across customers at that same cutoff. Before any
    outcome is available, use a neutral 0.5. A row never contributes its own label."""
    if not np.isfinite(smoothing) or smoothing < 0 or label_horizon_days < 0:
        raise ValueError("Smoothing and the label horizon must be non-negative.")
    known = labelled.dropna(subset=["purchase_date", LABEL])[["customer_id", "purchase_date", LABEL]].copy()
    known["purchase_date"] = pd.to_datetime(known["purchase_date"])
    known = known.sort_values("purchase_date", kind="stable")
    cutoffs = pd.to_datetime(data["purchase_date"]) - pd.Timedelta(days=label_horizon_days)
    # A single mean over the whole training set would include future outcomes.
    eligible = known["purchase_date"].searchsorted(cutoffs, side="left")
    eligible[cutoffs.isna().to_numpy()] = 0
    successes = np.r_[0.0, known[LABEL].to_numpy(dtype=float).cumsum()]
    prior = np.divide(successes[eligible], eligible, out=np.full(len(data), 0.5), where=eligible > 0)
    # For each customer: label dates in order, and the running number of repeats up to each one
    by_customer = {c: (g["purchase_date"].to_numpy(), np.cumsum(g[LABEL].to_numpy()))
                   for c, g in known.groupby("customer_id")}

    n = np.zeros(len(data))
    repeats = np.zeros(len(data))
    for i, (customer, cutoff) in enumerate(zip(data["customer_id"], cutoffs)):
        if customer in by_customer and pd.notna(cutoff):
            dates, cumulative = by_customer[customer]
            used = np.searchsorted(dates, cutoff.to_datetime64(), side="left")   # labels dated < cutoff
            n[i] = used
            repeats[i] = cumulative[used - 1] if used else 0
    with np.errstate(invalid="ignore", divide="ignore"):
        rate = (repeats + prior * smoothing) / (n + smoothing)
    rate = np.where(n + smoothing == 0, prior, rate)    # only with m = 0 and no known label
    return pd.DataFrame({"past_labels_known": n.astype(int), "past_repeat_rate": rate}, index=data.index)


def _cycle_angle(dates):
    """Three sales cycles per year, with the first peak on day 22."""
    return 6 * np.pi * (dates.dt.dayofyear.to_numpy() - 22) / 365.25


def purchase_alignment(data, history, label_horizon_days=90):
    """Mean cosine similarity to the customer's earlier purchase dates, shrunk toward zero.

    Only training dates strictly before the cutoff count. One extra neutral observation
    in the denominator gives a first purchase zero alignment and limits sparse histories.
    """
    result = np.zeros(len(data))
    if history is None or history.empty:
        return result
    past = history.loc[history["customer_id"].isin(data["customer_id"]),
                       ["customer_id", "purchase_date"]].dropna().copy()
    past["purchase_date"] = pd.to_datetime(past["purchase_date"])
    past = past.sort_values("purchase_date")
    dates = pd.to_datetime(data["purchase_date"])
    cutoffs = (dates - pd.Timedelta(days=label_horizon_days)).to_numpy()
    angle = _cycle_angle(dates)
    positions = data.groupby("customer_id").indices
    for customer, group in past.groupby("customer_id"):
        idx = positions[customer]
        previous = group["purchase_date"]
        n = np.searchsorted(previous.to_numpy(), cutoffs[idx], side="left")
        # cos(a - b) = cos(a) cos(b) + sin(a) sin(b). Prefix sums avoid a row per pair.
        phi = _cycle_angle(previous)
        c = np.r_[0.0, np.cumsum(np.cos(phi))][n] / (n + 1)
        s = np.r_[0.0, np.cumsum(np.sin(phi))][n] / (n + 1)
        result[idx] = c * np.cos(angle[idx]) + s * np.sin(angle[idx])
    return result


def add_candidate_features(data, clientes, labelled=None, label_horizon_days=90, past_repeat_smoothing=5,
                           *, requested_features=None):
    """Build the engineered features. config.yaml determines which are model inputs.

    The training history (`labelled`) supplies purchase dates for alignment and completed
    outcomes for past_repeat_rate and past_labels_known. Training rows default to their
    own history. All other features use the current row and the customer table only.
    It works the same on train, test and one new purchase. Rows are never added, removed or reordered."""
    out = data.copy()

    # gap_ratio: days since the last purchase / the customer's usual gap (needs 2+ past purchases)
    recency = data["days_since_previous_purchase"]
    mean_gap = data["prior_mean_gap_days"]
    valid_gap = data["prior_purchase_count"].ge(2) & mean_gap.gt(0)

    out["gap_ratio"] = recency.where(recency.ge(0)).div(
        mean_gap.where(valid_gap)
    )

    # tax_rate: tax / net value of the purchase (only when the net value is positive)
    net_value = data["Total Liquido"]
    net = net_value.where(net_value.gt(0))
    out["tax_rate"] = data["Total Imp_"].div(net)

    # Keep the purchase index and order. Unknown customers have missing geography.
    requested = clientes.columns if requested_features is None else requested_features
    fields = [name for name in PROFILE_FEATURES if name in requested]
    profiles = data[["customer_id"]].join(
        clientes.set_index("customer_id")[["island", *fields]], on="customer_id", validate="many_to_one"
    )
    out["island_missing"] = profiles["island"].isna().astype("int8")
    for name in fields:
        out[name] = profiles[name]

    # Trends: the last 90 days minus the 90 days before them (> 0: buying more lately). NaN if an input is NaN
    out["spend_trend"] = data["spend_90d"] - (data["spend_180d"] - data["spend_90d"])
    out["count_trend"] = data["purchase_count_90d"] - (data["purchase_count_180d"] - data["purchase_count_90d"])

    # spend_pace_ratio: spend of the last 90 days / a quarter of the last 365 days' spend (1 = the customer's
    # usual pace, > 1 = spending faster lately).
    # Tried for the spend model and NOT used in the final one
    out["spend_pace_ratio"] = (data["spend_90d"] + 1) / (data["spend_365d"] / 4 + 1)

    # purchase_month: month of the purchase, 1-12 (notebook 03 found a month effect)
    dates = pd.to_datetime(data["purchase_date"])
    out["purchase_month"] = dates.dt.month

    # past_repeat_rate / past_labels_known: the customer's own repeat rate, from labels already known
    if labelled is None and LABEL in data.columns:
        labelled = data                                        # training rows: their own labels
    if labelled is None:
        out["past_labels_known"] = np.nan
        out["past_repeat_rate"] = np.nan
    else:
        past = past_repeat_features(data, labelled, label_horizon_days, past_repeat_smoothing)
        out["past_labels_known"] = past["past_labels_known"]
        out["past_repeat_rate"] = past["past_repeat_rate"]

    # The classifier treats weekdays (Monday = 0) and months as categories. The cosine is
    # 1 at the seasonal peak and -1 halfway between successive peaks.
    out["purchase_weekday"] = dates.dt.dayofweek.astype("Int8").astype("string")
    out["purchase_month_category"] = dates.dt.month.astype("Int8").astype("string")
    out["alignment"] = purchase_alignment(data, labelled, label_horizon_days)
    out["peak_distance"] = np.cos(_cycle_angle(dates))
    out["cost_fraction"] = data["Custo"].div(net).fillna(0)

    # Notebooks can request all candidates. The classifier skips these regression inputs entirely.
    if requested_features is not None and set(SPENDING_FEATURES).isdisjoint(requested_features):
        return out

    # One annual cycle, scaled by the customer's previous 365 days of spending.
    # Keep both components so the model can learn the timing of the peak.
    phase = 2 * np.pi * (dates.dt.dayofyear - 1) / 365.25
    annual = data["spend_365d"]
    out["annual_sin"] = annual * np.sin(phase)
    out["annual_cos"] = annual * np.cos(phase)

    # Compare recent spending with the amount expected at the usual basket size.
    expected = annual * data["purchase_count_90d"] / data["purchase_count_365d"].clip(lower=1)
    out["recent_excess"] = data["spend_90d"] - expected
    # An extra quarter of exposure tempers very short customer histories.
    out["historical_pace"] = data["prior_total_spend"] * 90 / (data["customer_tenure_days"] + 90)

    return out

def load_customers(path, fields):
    """Cleaned customer table (from notebook 02_customer_data_cleaning) with the requested fields."""
    customers = pd.read_csv(path, dtype={"customer_id": "Int64", "customer_since_year": "Int64"})
    return customers[["customer_id"] + list(fields)]


def attach_customers(purchases, customers):
    """Adds the customer fields to every purchase. Every purchase must have a customer,
    and each customer must appear once, so no purchase is lost or duplicated."""
    if not purchases["customer_id"].isin(customers["customer_id"]).all():
        raise ValueError("Some purchases have no matching customer.")
    return purchases.merge(customers, on="customer_id", how="left", validate="many_to_one")
