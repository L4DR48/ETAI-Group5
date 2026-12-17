"""Checks for the client interface (src/client.py and app.py). Run from the repo root:
python tests/check_client.py      (needs models/best/model.joblib; never runs main.py)

a) history_features rebuilds the history columns of every train.csv purchase from the earlier ones
   (compared with train.csv and with train.csv after the repairs of notebook 01).
b) predict_one gives predict.py's probability for 50 test.csv rows. "Exactly" means up to 1e-12: the random
   forest (n_jobs=-1) adds its trees' probabilities in parallel, in a different order each call, so even two
   calls of predict.py differ in the last digit of a float (about 2e-16). The decisions must be identical.
c) a returning and a new customer (an ID not in train.csv) get a result without errors.
d) predict_batch: two rows of the same customer give what each gives alone (rows never use each other),
   and the whole of test.csv in one call equals predicting each row in its own call. The detail of a row
   (predict_one, in the Batch file page) has the probability of the table.
e) explain_purchase groups SHAP contributions by original variable (with a stand-in src/explain.py).
f) Single purchases show only conditional spend. Batch summaries count purchases and customers separately.
g) the short category names ("Payment 7") are only shown: the form sends the original train.csv label, whose
   number is the one clean_transactions keeps, so the model gets exactly the same input.
h) the editable history, left as it is (or typed back to its own values), changes nothing: predict.py's
   probability, in src/client.py and in the app.
i) the relative position ("more likely to return than X%") rises with the probability and uses only
   models/best/oof_predictions.csv.
j) editing the history moves the prediction the expected way (more recent purchases -> higher probability),
   and a history that doesn't fit together is rejected (client and app).
k) the campaign uses each customer's latest purchase, a single contact per customer and
   the non-return frequencies of comparable validation scores.
l) the Customers page: the short codes never mix two places, no purchase is lost in the join (a customer who is
   not in clientes.csv keeps a group), the groups add up to the totals, and the filters change the numbers.
"""
import io
import math
import sys
import types
from datetime import date
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

ROOT = Path(__file__).resolve().parents[1]
TOLERANCE = 1e-12                                     # see b): parallel sums differ by ~2e-16 between calls
sys.path.insert(0, str(ROOT))                         # so "src" and predict.py can be imported
from predict import predict
from src.cleaning import clean_transactions, predictors
from src.validation import prepare_raw, spend_targets
from src.data import CATEGORICALS
from src.client import (EDITABLE_HISTORY, HISTORY_COLUMNS, NOT_IN_CUSTOMERS, NOT_RECORDED, add_profiles, at_risk_customers,
                        campaign, campaign_list, check_history, customer_profiles, group_outcomes, purchase_outcomes,
                        history_values, relative_position, category_levels, category_name, category_number, complete_purchase,
                        explain_purchase, history_features, load_artifacts, predict_batch,
                        predict_one)

config = yaml.safe_load(open(ROOT / "config.yaml", encoding="utf-8"))
artifacts = load_artifacts(config)
train, customers, bundle = artifacts["history"], artifacts["customers"], artifacts["bundle"]
test = pd.read_csv(ROOT / config["data"]["test_path"])
horizon, smoothing = artifacts["horizon"], artifacts["smoothing"]

# Two returning customers typed in the app's form: one likely to return, one unlikely
LIKELY, UNLIKELY = 258332, 702026
FORM_DATE = date(2025, 6, 1)


def fill_form(app, customer_id):
    """Pick a returning customer in the app's form and set the purchase date, as a user does."""
    app.selectbox(key="f_customer").set_value(customer_id).run()
    app.date_input(key="f_date").set_value(FORM_DATE).run()


def open_page(app, title):
    """Open a page of the app's menu. AppTest.switch_page only opens pages that are files; these are
    functions of app.py, so the page is chosen by the ID that st.navigation gave it."""
    app._page_hash = next(page_id for page_id, page in app._registered_pages.items() if page["page_name"] == title)
    app.run()


def form_reference(app, customer_id):
    """predict.py's row for the purchase in the app's form (its history rebuilt from train.csv)."""
    purchase = {"customer_id": customer_id, "purchase_date": FORM_DATE.isoformat(),
                "Total a Pagar": app.number_input(key="f_total").value,
                "Total Desc_ Linha": app.number_input(key="f_discount").value,
                "Custo": app.number_input(key="f_cost").value,
                "Total Liquido": app.number_input(key="f_net").value,
                **{col: app.selectbox(key=f"f_{col}").value for col in CATEGORICALS}}
    purchase = {key: value for key, value in purchase.items() if value is not None}
    row = complete_purchase(purchase, artifacts)
    return predict(pd.DataFrame([row]), train, customers, bundle, horizon, smoothing).iloc[0], purchase


print("a) history_features for every dated train.csv purchase (only its earlier purchases), vs the file")
dated = train.dropna(subset=["purchase_date"])
rebuilt = pd.DataFrame([history_features(c, d, train) for c, d in zip(dated["customer_id"], dated["purchase_date"])],
                       index=dated.index)
undated_customers = set(train.loc[train["purchase_date"].isna(), "customer_id"])   # the empty rows of train.csv
clean_customers = ~dated["customer_id"].isin(undated_customers)
# The notebook's exported CSV is optional. Rebuild the reference from the raw training file.
clean = clean_transactions(train, history=train, is_train=True).set_index("ID")
rows = []
for col in HISTORY_COLUMNS:
    file, ours = dated[col].astype(float), rebuilt[col].astype(float)
    same = np.isclose(file, ours, atol=0.01) | (file.isna() & ours.isna())
    cleaned = clean.loc[dated["ID"], col].astype(float).to_numpy()   # after notebook 01's repairs
    same_clean = np.isclose(cleaned, ours, atol=0.01) | (np.isnan(cleaned) & ours.isna())
    rows.append({"feature": col, "same as train.csv": f"{same.mean():.1%}",
                 "same, customers without empty rows": f"{same[clean_customers].mean():.1%}",
                 "same as cleaned train, those customers": f"{same_clean[clean_customers.to_numpy()].mean():.1%}",
                 "file higher": int((file > ours + 0.01).sum()), "file lower": int((file < ours - 0.01).sum())})
print(pd.DataFrame(rows).to_string(index=False))
print(f"   rows: {len(dated)} ({clean_customers.sum()} of customers without empty rows) | the {len(train) - len(dated)} "
      f"empty rows of train.csv (no date) belong to {len(undated_customers)} customers")

print("\nb) predict_one vs predict.py, 50 test.csv rows (each row a dict, as the app sends it)")
sample = test.sample(50, random_state=0)
ours = np.array([predict_one(record, artifacts)["probability"] for record in sample.to_dict("records")])
theirs = predict(sample, train, customers, bundle, horizon, smoothing)["probability"].to_numpy()
again = predict(sample, train, customers, bundle, horizon, smoothing)["probability"].to_numpy()
np.testing.assert_allclose(ours, theirs, atol=TOLERANCE, rtol=0)
assert np.array_equal(ours >= bundle["threshold"], theirs >= bundle["threshold"])
print(f"   equal on all 50 (within {TOLERANCE:g}): {np.abs(ours - theirs).max() < TOLERANCE} | largest difference: "
      f"{np.abs(ours - theirs).max():.1e} | same decisions: {np.array_equal(ours >= bundle['threshold'], theirs >= bundle['threshold'])}"
      f" | for scale, predict.py vs predict.py again: {np.abs(again - theirs).max():.1e}")

print("\nc) a returning customer and a new one, typed as in the app (no history columns)")
returning = {"customer_id": 258332, "purchase_date": "2025-06-01", "Total a Pagar": 400.0}
new = {"customer_id": int(train["customer_id"].max()) + 1, "purchase_date": "2025-06-01", "Total a Pagar": 400.0}
for name, purchase in [("returning", returning), ("new", new)]:
    result = predict_one(purchase, artifacts)
    print(f"   {name:9s}: probability {result['probability']:.3f} | decision {result['decision']} | spend {result['spend']} | "
          f"segment {result['segment']} | new customer: {result['is_new_customer']} | history: {result['history_summary']}")

def same(a, b):
    """Same rows, decisions and segments; probabilities within TOLERANCE (see b)."""
    return (len(a) == len(b) and a["ID"].equals(b["ID"]) and a["decision"].equals(b["decision"])
            and a["segment"].equals(b["segment"]) and np.abs(a["probability"] - b["probability"]).max() < TOLERANCE)


print("\nd) predict_batch: rows never use each other")
pair = test[test["customer_id"].duplicated(keep=False)].groupby("customer_id").head(2).head(2)
together = predict_batch(pair, artifacts)
alone = pd.concat([predict_batch(pair.iloc[[i]], artifacts) for i in range(2)], ignore_index=True)
print(f"   2 rows of customer {pair['customer_id'].iloc[0]} ({', '.join(pair['purchase_date'])}): "
      f"probabilities together {together['probability'].round(4).tolist()} | alone {alone['probability'].round(4).tolist()} "
      f"| equal: {same(together, alone)}")
first50 = test.head(50)
print(f"   50 test rows, one call vs one call per row: equal: "
      f"{same(predict_batch(first50, artifacts), predict_batch(first50, artifacts, one_by_one=True))}")
full = predict_batch(test, artifacts)
reference = predict(test, train, customers, bundle, horizon, smoothing)
np.testing.assert_allclose(full["probability"], reference["probability"], atol=TOLERANCE, rtol=0)
assert np.array_equal(full["decision"].astype(int), reference["repeat_purchase_90d"])
print(f"   all of test.csv in one call: {len(full)} rows | same as predict.py: probabilities within {TOLERANCE:g}: "
      f"{np.abs(full['probability'] - reference['probability']).max() < TOLERANCE} | decisions: "
      f"{np.array_equal(full['decision'].astype(int), reference['repeat_purchase_90d'])}")
print(full.head(3).to_string(index=False))
records = test.to_dict("records")                                        # as the app opens a row of the table
for i in [0, 1, len(test) // 2, len(test) - 1]:
    detail, line = predict_one(records[i], artifacts), full.iloc[i]
    assert detail["row"]["ID"] == line["ID"] and detail["decision"] == line["decision"]
    assert abs(detail["probability"] - line["probability"]) < TOLERANCE
    assert detail["spend"] is None or np.isclose(detail["spend"], line["spend"], atol=1e-6)
    print(f"   detail of purchase {line['ID']}: {detail['probability']:.4f} = the batch table")

print("\ne) explain_purchase with src/explain.py; with a stand-in, contributions summed per variable")
row = predict_one(returning, artifacts)["row"]
real = explain_purchase(row, artifacts)
print(f"   src/explain.py: base {real['base_value']:.3f} + contributions = {real['prediction']:.3f} "
      f"(model: {predict_one(returning, artifacts)['probability']:.3f}) | top: {real['contributions']['sentence'].iloc[0]}")
saved = sys.modules.pop("src.explain", None)
fake = types.ModuleType("src.explain")                                  # stand-in: 0.01 per preprocessor column
fake.shap_contributions = lambda pipeline, X, background=None: pd.Series(0.01, index=pipeline[:-1].get_feature_names_out())
sys.modules["src.explain"] = fake
import src
src.explain = fake
explanation = explain_purchase(row, artifacts)["contributions"]
n_columns = len(bundle["pipeline"][:-1].get_feature_names_out())
print(f"   {n_columns} preprocessor columns -> {len(explanation)} variables (model inputs: {len(bundle['features'])}) | "
      f"one-hot levels grouped, e.g. payment_type = "
      f"{explanation.set_index('feature').loc['payment_type', 'contribution']:.2f} | "
      f"sentence: {explanation['sentence'].iloc[0]}")
del sys.modules["src.explain"], src.explain
if saved is not None:
    sys.modules["src.explain"] = src.explain = saved

print("\nf) app.py with streamlit's AppTest: start, fill the form, predict, open the other pages")
from streamlit.testing.v1 import AppTest
app = AppTest.from_file(str(ROOT / "app.py"), default_timeout=300)
app.run()
print(f"   start: exceptions {len(app.exception)} | title: {app.title[0].value}")
assert not any(b.key.startswith("example") for b in app.button if b.key)
fill_form(app, LIKELY)
app.button(key="predict").click().run()
values = {m.label: m.value for m in app.metric}
assert not app.exception, app.exception
expected = form_reference(app, LIKELY)[0]["probability"]
assert values["Probability"] == f"{expected:.2%}"
if artifacts["regression"] is not None:                                  # the segment map marks their test.csv purchases
    own = test["customer_id"].eq(LIKELY).sum()
    assert own > 1 and any(f"this customer's {own} other purchases" in c.value for c in app.caption)
print(f"   customer {LIKELY} matches predict.py at {values['Probability']}")
assert app.number_input(key="f_cost").value is None and app.number_input(key="f_net").value is None
app.number_input(key="f_cost").set_value(70.0)
app.number_input(key="f_net").set_value(100.0)
app.button(key="predict").click().run()
assert not app.exception, app.exception
result = app.session_state["result"]
assert result["row"]["Custo"] == 70.0 and result["row"]["Total Liquido"] == 100.0
assert abs(result["probability"] - form_reference(app, LIKELY)[0]["probability"]) < TOLERANCE
app.number_input(key="f_cost").set_value(None)
app.number_input(key="f_net").set_value(None)
app.button(key="predict").click().run()
assert not app.exception and abs(app.session_state["result"]["probability"] - expected) < TOLERANCE
if artifacts["regression"] is not None:
    fill_form(app, UNLIKELY)
    app.button(key="predict").click().run()
    assert not app.exception, app.exception
    values = {m.label: m.value for m in app.metric}
    low = predict_one(form_reference(app, UNLIKELY)[1], artifacts)
    assert values["Spend if they return"] == f"{low['spend']:,.2f} EUR"
    assert "Expected spend" not in values
    assert not any("Expected spend multiplies" in caption.value for caption in app.caption)
    print(f"   spend if they return {values['Spend if they return']}")
app.radio(key="customer_kind").set_value("New").run()
assert not app.exception and not app.metric, "Customer change left a stale prediction"
app.button(key="predict").click().run()
if artifacts["regression"] is not None:
    assert any("no other purchases in test.csv" in c.value for c in app.caption)
print(f"   new customer + Predict: exceptions {len(app.exception)} | probability {[m.value for m in app.metric][0]} | "
      f"info: {[i.value for i in app.info][:1]}")
open_page(app, "Batch file")
app.file_uploader[0].upload("test.csv", (ROOT / config["data"]["test_path"]).read_bytes(), "text/csv").run()
assert not app.exception, app.exception
values = {m.label: m.value for m in app.metric}
assert values["Purchases"] == str(len(test))
assert values["Distinct customers"] == str(test["customer_id"].nunique())
customers_total = test["customer_id"].nunique()
assert values["Customers selected"] == f"{math.ceil(0.20 * customers_total)} of {customers_total}"
assert "Spend at risk" not in values
summary = app.dataframe[0].value
assert summary["purchases"].sum() == len(test)
if artifacts["regression"] is not None:
    assert values["Mean expected spend"] == f"{full['expected_value'].mean():,.2f} EUR"
    grouped = test.assign(segment=full["segment"], weighted=full["expected_value"]).groupby("segment")
    np.testing.assert_array_equal(summary["distinct_customers"], grouped["customer_id"].nunique())
    np.testing.assert_allclose(summary["mean_expected_spend"], grouped["weighted"].mean())
print("   batch", values)
app.button(key="use_test").click().run()                                 # test.csv without uploading it
assert not app.exception, app.exception
assert {m.label: m.value for m in app.metric} == values
assert any("Click a purchase in the table" in i.value for i in app.info)
open_page(app, "About the model")
assert not app.exception, app.exception
assert any(str(bundle["run"]) in c.value for c in app.caption)
assert any(m.label == "F1, validation" for m in app.metric)

print("\ng) short category names: shown in the app, but the model still gets the original label")
levels = category_levels(train)
examples = []
for col in CATEGORICALS:
    for label in levels[col][:3]:
        examples.append({"column": col, "name in the app": category_name(col, label),
                         "value sent to the model": label, "kept by the cleaning": str(category_number(label))})
print(pd.DataFrame(examples).to_string(index=False))
# every label of train.csv and test.csv: the number in the short name = the number clean_transactions keeps
raw = pd.concat([train, test], ignore_index=True)
plain_history = train.drop(columns=["repeat_purchase_90d", "spend_next_90d"], errors="ignore")
cleaned = clean_transactions(raw, history=plain_history, is_train=False)
assert len(cleaned) == len(raw), "is_train=False drops no rows"
raw, cleaned = raw[CATEGORICALS].reset_index(drop=True), cleaned[CATEGORICALS].reset_index(drop=True)
for col in CATEGORICALS:
    shown = raw[col].map(lambda v, c=col: category_name(c, v))
    kept = cleaned[col].map(lambda v, c=col: category_name(c, v))     # the cleaned value, named the same way
    print(f"   {col:17s} {raw[col].nunique():3d} labels | short name = name of the cleaned value: "
          f"{bool((shown.to_numpy() == kept.to_numpy()).all())} | order: "
          f"{', '.join(category_name(col, l) for l in levels[col][:5])}{', ...' if len(levels[col]) > 5 else ''}")
app = AppTest.from_file(str(ROOT / "app.py"), default_timeout=300)
app.run()
box = app.selectbox(key="f_payment_type")
print(f"   form: payment type options {box.options[:4]} ... | shown '{category_name('payment_type', box.value)}', "
      f"sent '{box.value}'")

print("\nh) editable history left as it is: exactly predict.py")
rows = test.sample(10, random_state=1)
plain = predict(rows, train, customers, bundle, horizon, smoothing).set_index("ID")["probability"]
worst, worst_typed = 0.0, 0.0
for record in rows.to_dict("records"):
    base = history_values(record, artifacts)
    untouched = predict_one(record, artifacts)["probability"]
    typed_back = predict_one(record, artifacts, {col: base[col] for col in EDITABLE_HISTORY})["probability"]
    worst = max(worst, abs(untouched - plain[record["ID"]]))
    worst_typed = max(worst_typed, abs(typed_back - plain[record["ID"]]))
assert max(worst, worst_typed) <= TOLERANCE
print(f"   10 test rows: not edited vs predict.py, largest difference {worst:.1e} (same: {worst <= TOLERANCE}) | "
      f"edited to their own values: {worst_typed:.1e} (same: {worst_typed <= TOLERANCE})")
app = AppTest.from_file(str(ROOT / "app.py"), default_timeout=300)
app.run()
fill_form(app, UNLIKELY)
app.button(key="predict").click().run()
expected = form_reference(app, UNLIKELY)[0]["probability"]
shown = [m.value for m in app.metric if m.label == "Probability"][0]
source = [c.value for c in app.caption if c.value.startswith("Line")][0]
assert shown == f"{expected:.2%}"
print(f"   app, customer {UNLIKELY} not edited: {shown} matches predict.py | "
      f"{source.split('. ', 1)[1]}")

print("\ni) relative position: from the out-of-fold predictions only")
oof = artifacts["oof"]
assert oof is not None, "Restore the matching official validation predictions"
assert oof["model_run"].eq(str(bundle["run"])).all()
grid = np.linspace(0, 1, 201)
positions = [relative_position(p, oof) for p in grid]
own = pd.read_csv(ROOT / config["output"]["best_dir"] / "oof_predictions.csv")
assert np.all(np.diff(positions) >= 0)
print(f"   {len(oof)} out-of-fold rows (folds {', '.join(str(f) for f in sorted(oof['fold'].unique()))}) | rises with the probability over 201 "
      f"values from 0 to 1: {bool(np.all(np.diff(positions) >= 0))} | 0 -> {positions[0]:.0f}%, 1 -> {positions[-1]:.0f}%")
# For contrast only: the final model's own predictions on train.csv (it has seen those rows)
raw_train = prepare_raw(train)
X_train = predictors(raw_train, is_train=True, history=raw_train, lookup=customers, features=bundle["features"],
                     label_horizon_days=horizon, past_repeat_smoothing=smoothing)
on_train = bundle["pipeline"].predict_proba(X_train)[:, 1]
for p in [0.4, 0.6, 0.8]:
    print(f"   p = {p}: {relative_position(p, oof):5.1f}% = share of oof_predictions.csv below it "
          f"{(own['probability'] < p).mean() * 100:5.1f}% | with the final model on train.csv it would be "
          f"{(on_train < p).mean() * 100:5.1f}% (not used: the model has seen those rows)")

print("\nj) editing the history")
purchase = {"customer_id": 258332, "purchase_date": "2026-06-01", "Total a Pagar": 400.0}
base = history_values(purchase, artifacts)
start = predict_one(purchase, artifacts)["probability"]
recent = {"days_since_previous_purchase": 20, "purchase_count_365d": base["purchase_count_365d"] + 10,
          "spend_365d": base["spend_365d"] + 8000, "prior_purchase_count": base["prior_purchase_count"] + 10}
# Recency of 20 days with zero purchases in the past 30 days must be rejected.
bad_recent = recent.copy()
recent.update(purchase_count_30d=1, spend_30d=800, purchase_count_90d=3, spend_90d=2400,
              purchase_count_180d=6, spend_180d=4800)
edited = predict_one(purchase, artifacts, recent)
assert str(edited["history_summary"]["last_purchase"]) == "2026-05-12"
after = edited["probability"]
print(f"   customer 258332 on 2026-06-01, from train.csv: {base['days_since_previous_purchase']:.0f} days since the last "
      f"purchase, {base['purchase_count_365d']:.0f} purchases in 365 days -> probability {start:.3f}")
print(f"   edited to 20 days, +10 purchases in 365 days (and in total), +8,000 EUR -> {after:.3f} | higher: {after > start}")
bad = [(bad_recent, "20 days ago but no purchases in the past 30 days"),
       ({"purchase_count_365d": base["prior_purchase_count"] + 5}, "more purchases in 365 days than in total"),
       ({"days_since_previous_purchase": -3}, "negative recency"),
       ({"past_repeat_rate": 1.4}, "rate above 1"),
       ({"days_since_previous_purchase": 20}, "bought 20 days ago but 0 purchases in 365 days")]
for edit, what in bad:
    problems = check_history(history_values(purchase, artifacts, edit))
    try:
        predict_one(purchase, artifacts, edit)
        refused = False
    except ValueError:
        refused = True
    assert refused and problems, what
    print(f"   {what:48s}: rejected {refused} | {problems[0] if problems else '-'}")
app = AppTest.from_file(str(ROOT / "app.py"), default_timeout=300)
app.run()
fill_form(app, LIKELY)
app.number_input(key="h_past_repeat_rate").set_value(1.5)     # inside the form: sent when Predict is pressed
app.button(key="predict").click().run()
assert not app.exception and app.warning and not app.metric
print(f"   app, repeat rate 1.5: warning shown: {bool(app.warning)} | metrics shown: {bool(app.metric)} | "
      f"source caption: {[c.value.split('.')[0] for c in app.caption if c.value.startswith('History')]}")
app.button(key="reset_history").click().run()
app.button(key="predict").click().run()
assert not app.exception and app.metric
app.number_input(key="h_days_since_previous_purchase").set_value(50.0)
app.button(key="predict").click().run()
assert not app.exception and app.warning
assert not app.metric, "A history that doesn't fit together left the old result visible"
app.button(key="reset_history").click().run()
app.button(key="predict").click().run()
assert not app.exception and app.metric
print(f"   after Reset history: probability {[m.value for m in app.metric if m.label == 'Probability']} | "
      f"exceptions {len(app.exception)}")

print("\nk) campaign planner")
batch = full.assign(customer_id=test["customer_id"].to_numpy(), purchase_date=test["purchase_date"].to_numpy())
batch["percentile"] = relative_position(batch["probability"].to_numpy(), oof)
latest = batch.sort_values(["purchase_date", "ID"]).drop_duplicates("customer_id", keep="last")
for share in [0.05, 0.2, 0.5, 1.0]:
    selected, rate, expected = campaign(batch, oof, share)
    download = pd.read_csv(io.StringIO(campaign_list(selected).to_csv(index=False)))
    assert download["customer_id"].is_unique
    assert len(download) == math.ceil(share * customers_total)
    assert download["ID"].tolist() == latest.sort_values(["probability", "ID"]).head(len(download))["ID"].tolist()
    assert 0 <= expected <= len(download) and np.isclose(rate * len(download), expected)
    print(f"   {share:4.0%}: {len(selected):3d} of {customers_total} customers selected, "
          f"estimated non-returns {expected:.1f} ({rate:.1%})")

print("\nl) customers page")
profiles = customer_profiles(customers)
assert len(profiles) == len(customers) and profiles["customer_id"].is_unique
for short, full_name in [("country", "country_or_region"), ("region", "commercial_region"), ("island", "island")]:
    assert profiles[short].nunique() == customers[full_name].nunique(dropna=False), f"{short}: two places share a code"
    assert profiles[short].eq(NOT_RECORDED).sum() == customers[full_name].isna().sum()
outcomes = purchase_outcomes(train)
past = add_profiles(outcomes, profiles)
assert past["ID"].tolist() == outcomes["ID"].tolist()
for column in ["country", "region", "since"]:
    table = group_outcomes(past, column)
    assert table["purchases"].sum() == len(outcomes) and table["spend_known"].sum() == spend_targets(train).notna().sum()
    assert np.isclose(np.average(table["repeat_rate"], weights=table["purchases"]), outcomes["returned"].mean())
gone = outcomes["customer_id"].iloc[0]                                   # as if this customer were not in clientes.csv
without = add_profiles(outcomes, profiles[profiles["customer_id"] != gone])
assert len(without) == len(outcomes)
assert without["country"].eq(NOT_IN_CUSTOMERS).equals(without["customer_id"].eq(gone))
in_test = add_profiles(batch.drop(columns="percentile"), profiles)
if artifacts["regression"] is not None:
    risky = at_risk_customers(in_test)
    expected = latest[~latest["decision"] & latest["spend"].ge(artifacts["cuts"]["spend"])]
    assert risky["customer_id"].is_unique and set(risky["ID"]) == set(expected["ID"])
app = AppTest.from_file(str(ROOT / "app.py"), default_timeout=300)
app.run()
open_page(app, "Customers")
for country in [None, "CT5", "CT11"]:                                    # all, a small country, one without purchases
    if country:
        app.multiselect(key="c_country").set_value([country]).run()
    assert not app.exception, app.exception
    chosen = profiles if country is None else profiles[profiles["country"] == country]
    values = {m.label: m.value for m in app.metric}
    assert values["Customers"] == f"{len(chosen):,}" and values["Countries"] == str(chosen["country"].nunique())
    assert values["Island recorded"] == f"{chosen['island'].ne(NOT_RECORDED).mean():.0%}"
    print(f"   {country or 'all':4s}: {values} | customers at risk listed: {len(app.dataframe[0].value) if app.dataframe else 0}")
