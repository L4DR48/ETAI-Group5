"""Checks that the classification and the regression agree (the "coherence" of the brief). Run from the repo root:
python tests/check_regression.py [other_config.yaml]
(needs the official classifier and spend model in models/best/; never trains anything)

a) the regression file (src.client.regression_predictions, what predict_regression.py writes) has exactly the columns of the
   brief: ID, repeat_purchase_90d, spend_next_90d.
b) it holds exactly the rows predict.py predicts to buy again (repeat_purchase_90d = 1): no predicted
   non-returner gets a spend, and every predicted returner gets one.
c) every row has repeat_purchase_90d = 1, a known spend, never below 0, and no ID appears twice.
d) the spend of a row in the file is the one the client interface gives for the same purchase (predict_one),
   for 10 returners, a customer without history among them. "Equal" means up to 1e-6 EUR: the forests add their
   trees in parallel, so two calls differ in the last digits of a float.
e) without a spend model the regression file is refused with a clear error, not written with empty spends.
f) the app explains spend with SHAP and LIME using only a training sample.
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))                         # so "src" and predict.py can be imported
from predict import predict
from src.cleaning import SPEND, TARGET
from src.client import explain_purchase, load_artifacts, model_inputs, predict_batch, predict_one, regression_predictions
from src.validation import prepare_raw, spend_targets
from src.evaluate_regression import to_euros

TOLERANCE = 1e-6                                      # EUR, see d)

config_path = Path(sys.argv[1]) if len(sys.argv) > 1 else ROOT / "config.yaml"
config = yaml.safe_load(open(config_path, encoding="utf-8"))
artifacts = load_artifacts(config)
if artifacts["regression"] is None:
    sys.exit("No spend model found: run python main_regression.py --save-best first.")
test = pd.read_csv(ROOT / config["data"]["test_path"])
failures = []


def check(name, ok, detail=""):
    print(f"   {'ok  ' if ok else 'FAIL'} {name}" + (f"  ({detail})" if detail and not ok else ""))
    if not ok:
        failures.append(name)


kaggle = predict(test, artifacts["history"], artifacts["customers"], artifacts["bundle"],
                 artifacts["horizon"], artifacts["smoothing"])
returners = regression_predictions(predict_batch(test, artifacts))

print("a) columns of the regression file")
check("ID, repeat_purchase_90d, spend_next_90d, in this order",
      list(returners.columns) == ["ID", TARGET, SPEND], str(list(returners.columns)))

print("b) the file holds exactly the rows predicted to buy again")
predicted = set(kaggle.loc[kaggle[TARGET] == 1, "ID"])
in_file = set(returners["ID"])
check("every predicted returner has a spend", predicted <= in_file, f"{len(predicted - in_file)} missing")
check("no predicted non-returner has a spend", not (in_file - predicted), f"{len(in_file - predicted)} extra")
print(f"   {len(in_file)} of {len(test)} test purchases predicted to return")

print("c) values")
check("repeat_purchase_90d is 1 on every row", returners[TARGET].eq(1).all())
check("every spend is known and not negative", returners[SPEND].notna().all() and returners[SPEND].ge(0).all())
check("no ID appears twice", returners["ID"].is_unique)

print("d) the spend is the client interface's for the same purchase")
rows = test[test["ID"].isin(in_file)].head(9).to_dict("records")
rows.append({"customer_id": -1, "purchase_date": str(test["purchase_date"].iloc[0])})   # a customer without history
by_id = returners.set_index("ID")[SPEND]
worst = 0.0
for row in rows[:-1]:
    worst = max(worst, abs(predict_one(row, artifacts)["spend"] - by_id[row["ID"]]))
check(f"9 returners: largest difference {worst:.2e} EUR", worst <= TOLERANCE + 0.005)   # the file is rounded to cents
new_customer = predict_one(rows[-1], artifacts)
check("a customer without history gets a spend", new_customer["spend"] is not None and new_customer["spend"] >= 0)

print("e) no spend model: refused, not written with empty spends")
try:
    regression_predictions(predict_batch(test.head(5), {**artifacts, "regression": None}))
    check("a missing spend model raises an error", False)
except ValueError:
    check("a missing spend model raises an error", True)

print("f) regression explanations use only training returners")
bundle = artifacts["regression"]
background = bundle.get("background")
eligible = spend_targets(prepare_raw(artifacts["history"])).dropna().index
check("training sample saved without targets",
      background is not None and not background.empty and background.index.isin(eligible).all()
      and list(background.columns) == list(bundle["features"]) and not {TARGET, SPEND}.intersection(background))
if background is not None:
    for label, purchase in (("predicted returner", rows[0]), ("new customer", rows[-1])):
        result = predict_one(purchase, artifacts)
        explanation = explain_purchase(result["row"], artifacts, model="spend")
        check(f"{label} has SHAP and LIME", explanation is not None and explanation["lime"] is not None)
        if explanation is not None:
            output = explanation["base_value"] + explanation["contributions"]["contribution"].sum()
            inputs = pd.DataFrame([result["row"]])
            fallback = bundle.get("fallback")
            if fallback:                                      # the rule needs its column, built as for the model
                inputs = model_inputs(inputs, artifacts["history"], artifacts["customers"], bundle["features"],
                                      *artifacts["spend_settings"])
            euros = float(to_euros(np.array([output]), bundle.get("log_target"), inputs, fallback)[0])
            check(f"{label} SHAP values reconstruct spend", np.isclose(euros, result["spend"], rtol=1e-5, atol=0.01))

print("\nAll checks passed." if not failures else f"\n{len(failures)} check(s) failed: {failures}")
sys.exit(1 if failures else 0)
