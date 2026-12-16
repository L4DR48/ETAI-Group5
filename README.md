# ETAI-Group5

## Environment setup

You only need to do this once per machine.

### macOS / Linux
```bash
python3 -m venv venv                 # creates an isolated Python environment in a folder called "venv"
source venv/bin/activate             # activates it -- packages install here, not system-wide, and stay out of your other projects
pip install -r requirements.txt      # installs the exact packages this project needs, into that environment
```

### Windows -- PowerShell
```powershell
python -m venv venv                  # creates an isolated Python environment in a folder called "venv"
venv\Scripts\activate                # activates it -- packages install here, not system-wide, and stay out of your other projects
pip install -r requirements.txt      # installs the exact packages this project needs, into that environment
```
If PowerShell blocks the activation script, run this once first:
```powershell
Set-ExecutionPolicy -Scope Process -ExecutionPolicy Bypass
```

### Windows -- cmd.exe
Same three steps as above, just with cmd's own activation command:
```cmd
python -m venv venv
venv\Scripts\activate.bat
pip install -r requirements.txt
```

Once the environment is active you'll see `(venv)` at the start of your prompt. To leave it later, run `deactivate` (same command on every OS).

### Every time after the first

Creating the environment and installing packages only needs to happen once, ever. Every other time you sit down to work -- a new terminal window, the next practical class, tomorrow -- you don't repeat any of the steps above. From the project's root folder, you just need to:

**macOS / Linux**
```bash
source venv/bin/activate
python main.py
```

**Windows**
```powershell
venv\Scripts\activate
python main.py
```

That's it -- activate, then run. If you don't see `(venv)` at the start of your prompt, the environment isn't active and `python main.py` may use the wrong Python (or fail to find a package) entirely.

## Reproducing the V13 repurchase classifier

With the environment active, run both commands from the project root.

```bash
python main.py
python predict.py
```

`main.py` reads `config.yaml`, evaluates the classifier, then fits it on all 6,469
training purchases. It writes the model and its threshold to `models/model.joblib`,
records the run in `results/runs.csv` and saves a detailed report in `results/`.
It also writes the validation probabilities and run ID to `client.oof_path`
(default `models/oof_predictions.csv`) using the existing time folds.
`predict.py` loads that model and writes `submissions/ATI_Group_05_Version13.csv`.
Change `output.submission_path` before exporting a different version.

V13 fixes the balanced Random Forest at 200 trees, depth 19, at least 10 samples per
leaf, square-root feature sampling and seed 42. Optuna and feature selection are off.
The calendar features encode weekday and month as categories. The seasonal cosine
has three peaks per year, starting on day 22. Customer alignment averages the cosine
of the phase difference from earlier purchases, including one neutral observation.
Cost divided by positive net sales gives the cost fraction, with zero for missing or
undefined ratios.

For each of three chronological validation periods, the classifier uses only training
purchases more than 90 days before that period. Three earlier folds within that
training window select the F1 threshold. On the supplied data these thresholds are
0.32, 0.36 and 0.40, giving mean validation F1 **0.76481**. Pooling the out-of-fold
training probabilities selects **0.42** for the final model. Each test purchase uses
its own row, training history and the customer table. V13 predicts 720 positives
among 986 purchases.

## Predicting spend over the next 90 days

Run these commands from the project root after fitting the classifier.

```bash
python main_regression.py
python predict.py
python predict_regression.py
python tests/check_regression.py
```

The first command fits the configured regressor and saves `models/regression.joblib`.
`predict.py` writes the classification file. `predict_regression.py` reads that file
and writes `submissions/regression_predictions.csv`, with a row for each predicted
returner only. The `spend_next_90d` column estimates spend if the customer returns.
Validation measures errors on actual returners with a known amount.

To get the spend for a different submission of `test.csv`, name it:
`python predict_regression.py submissions/ATI_Group_05_Version09.csv`.

For other purchases, run `python predict.py orders.csv forecast.csv`, then
`python predict_regression.py forecast.csv --input orders.csv`, which writes
`forecast_regression.csv`. Add `--output spend.csv` to choose another spend filename.
Custom exports cannot overwrite either official file.

Both models exclude the 90-day gap from validation history. Missing spend amounts
are verified separately within each training window. An invoice or label that
arrives later cannot confirm a training amount. Inner validation uses the labels
available to its outer training window. The final model can use all verified
training amounts. With `regression.feature_selection.method` set to `multi_vote`
and selection enabled, RFE builds its chronological splits after filtering to
known spend and rechecks label availability at each split. It rebuilds history
and fits preprocessing on the training rows of each split. Different time periods
can have different numbers of encoded columns, so RFE compares the fraction of
columns to keep. It then refits on the full training window with that fraction.

The regression scoreboard ranks higher R² scores first and lower RMSE or MAE
scores first. The report lists Optuna trials only when tuning ran. An empty
search space is reported as skipped.

Look in `results/regression/` for the report and `explain_<run>/` for the
permutation importance, SHAP and LIME plots. As for the classifier, SHAP and LIME
explain `test.csv` purchases, which the final model never trained on; the training
returners are only the reference ("an average purchase"). The default local examples
are the purchases near the 10th and 90th percentiles of predicted spend. Set
`regression.explain.ids` to choose other `test.csv` IDs. The explanations run after
the model and the report are saved, so a problem there never costs the run. Setting
`regression.explain.enabled` to `false` skips the plots. The model still saves
a sample of training returners for the app's **Explanation → Spend model** view.

## Client interface

Run `python main.py` at least once to create `models/model.joblib`. The Streamlit
app (`app.py`) shows the probability of buying again within 90 days, the decision
and a short explanation. As in `predict.py`, each prediction uses only that
purchase, `train.csv` and `clientes.csv`.

For a single purchase, **Spend if they return** shows the regression model's
estimate for the next 90 days. Batch summaries show the mean probability-weighted spend
per purchase and the number of distinct customers. Adding predictions for the
same customer could count the same spending twice when 90-day windows overlap.

### macOS / Linux
```bash
venv/bin/python -m streamlit run app.py
```

### Windows -- PowerShell
```powershell
.\venv\Scripts\python.exe -m streamlit run app.py
```

The app opens in your browser at `http://localhost:8501`. Stop it with `Ctrl+C` in the terminal.
`tests/check_client.py` checks that the app's predictions equal `predict.py`'s.

### Pages

**New purchase** shows the decision and the share of validation purchases with
a lower score. One customer can contribute several purchases to that comparison.
The customer and the date fill in the customer history. The purchase and the
history can then be edited, and nothing is predicted until you press **Predict**.
Changing the customer or the date clears the previous result.
The history editor checks the 30, 90, 180 and 365-day windows together. For
example, a purchase 20 days ago must appear in all four windows.

**Batch file** scores every purchase independently. The campaign planner then
keeps one row per customer, using the latest date and the highest purchase ID
on that date. It ranks these customers by their return probability, lowest first,
and rounds the requested number up. For the supplied test file, 20% selects
42 of 206 distinct customers from 986 purchases. **Use test.csv** loads that file
without an upload. Selecting a row of the table opens that purchase with the same
cards and tabs as New purchase, and the same probability as the table.

For each selected customer, the planner uses the non-return rate in the
corresponding validation score group. Adding these rates estimates the number
of non-returns over the 90 days following each selected purchase. With V13 the
20% example gives about 35 estimated non-returns. This assumes similar outcomes
for similar scores over time. The data cannot tell us how an incentive would
change those outcomes. The spend metric averages probability-weighted spend
across selected customers.

**Customers** describes the customers of `clientes.csv` by country, region, island
and first year, with filters. It compares them with what happened after their
`train.csv` purchases and with the predictions for `test.csv`, and lists the
customers at risk. Groups with fewer than 30 purchases are greyed out. The model
uses only `island_missing` from this table, so the page does not explain predictions.

**About the model** shows the saved run's validation scores and calibration.
The chart compares predicted and observed return rates for groups of validation
purchases. The app hides the chart, percentiles and planner if the validation
file is missing or belongs to a different classifier run. To restore it for a
fixed V13 classifier, run `python scripts/make_oof.py`. For tuned models or
feature selection, `python main.py` saves the original validation predictions
with each new run.

## Explaining the model (class 14)

[To be changed to newer final model, as well as content from docs\explain]

`src/explain.py` explains the final model; `main.py` runs it after the final refit when
`explain.enabled` is true in `config.yaml`. Every plot goes to `results/explain_<run>/`. The
summary images below are copied to `docs/explain/` by hand, because `results/` is not shared.

- **Permutation importance**: the drop in ROC-AUC when one column is shuffled. It is measured
  on the validation rows of each time-based fold, by a copy of the pipeline fitted on that
  fold's training rows. It needs labels and rows the model didn't train on, which the final
  model no longer has. We use ROC-AUC, not F1, because F1 depends on the decision threshold.
  Correlated columns are also shuffled together, as groups (`explain.groups`).
- **SHAP** (TreeExplainer, in probability units): how much each variable moves one purchase's
  probability away from the average purchase. The one-hot levels of a categorical column are
  added up into their variable.
- **LIME**: a small linear model fitted around one purchase. Its fidelity R² says how far to
  trust it.

SHAP and LIME explain the final model on `test.csv` purchases, which it never trained on (a
model is often more confident on its own training rows). The training rows are only the
background: what "an average purchase" looks like.

The app (`app.py`) uses `shap_contributions` and `lime_rules` from the same file. Both measure
against `bundle["background"]`: 200 cleaned training rows that `main.py` saves with the model.

Results below are from run `20261214_035050`: tuned random forest, F1 0.762 ± 0.025 (nested CV),
threshold 0.36.

![Both global rankings](docs/explain/rankings.png)

**Top 3 features**

| | Permutation importance (drop in ROC-AUC) | mean \|SHAP\| on test.csv (probability) |
|---|---|---|
| 1 | `purchase_count_365d` (0.011) | `purchase_count_365d` (0.041) |
| 2 | `prior_mean_gap_days` (0.007) | `prior_mean_gap_days` (0.039) |
| 3 | `past_repeat_rate` (0.007) | `spend_365d` (0.036) |

The first two features are the same in both rankings: how often the customer bought in the
last year, and their usual gap between purchases. The third differs, but in the permutation
importance `past_repeat_rate` (0.0071) and `spend_365d` (0.0070) are tied well within their
standard deviations. In SHAP, `past_repeat_rate` comes 4th (0.033). So both methods point to the
same four variables, and the order among them isn't meaningful. The two methods also measure
different things:
- SHAP measures how much a variable *moves* the probability.
- Permutation importance measures how much the model *needs* it to rank customers correctly.

When many columns carry the same information, permutation importance makes each of them look
less important, because the model falls back on the others. All five `purchase_count_*`
columns shuffled together cost 0.048 ROC-AUC, four times more than the best single one (0.011).
The same happens with the spend columns (0.030 as a group vs 0.007 for `spend_365d` alone).

![SHAP beeswarm](docs/explain/shap_beeswarm.png)

The beeswarm shows that the directions make business sense:
- Many purchases, high spend and a high past repeat rate raise the probability.
- A long usual gap between purchases and a long time since the last purchase lower it.

The line discount (`Total Desc_ Linha`) ranks 5th in both methods, which is worth checking with
the business.

**Two test.csv purchases explained**

![High probability](docs/explain/example_high.png)

*Purchase 10001654: probability 0.87 (the average purchase is 0.51).* The customer bought 10
times in the last year (+0.077), usually buys every 40 days (+0.048), spent about 7,900 EUR in
that year (+0.044) and came back after 77% of their past purchases (+0.038). LIME picks the same
variables in the same direction (`purchase_count_365d > 7`: +0.092, `past_repeat_rate > 0.74`:
+0.063, ...). Its fidelity R² is 0.42, so its linear model is a reasonable description of the
forest around this purchase.

![Low probability](docs/explain/example_low.png)

*Purchase 10002191: probability 0.25.* The customer spent only about 640 EUR in the last year
(−0.049), usually waits about 111 days between purchases (−0.035), bought only twice in the last
year (−0.033) and not at all in the last 90 days (−0.021). LIME agrees on the variables and
directions (`prior_mean_gap_days > 104`: −0.070, `1 < purchase_count_365d <= 3`: −0.043). But its
fidelity R² is 0.23, below the 0.3 rule of thumb, so here LIME is only a rough sketch: we rely on
SHAP, whose contributions add up exactly to the probability.

## Dataset

See `data/README.md`.
