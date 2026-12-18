# ETAI-Group5

**Current classification output** — [ATI_Group_05_Version44.csv](submissions/ATI_Group_05_Version44.csv). V44 was selected by mean temporal validation F1.

## Repository structure

- `data/`: the supplied `train.csv`, `test.csv`, `clientes.csv` and `sample_submission.csv`.
- Run the notebooks in order, starting with [01 Data cleaning](notebooks/01_data_cleaning.ipynb) and [02 Customer data cleaning](notebooks/02_customer_data_cleaning.ipynb), followed by [03 EDA](notebooks/03_eda.ipynb), [04 Feature engineering](notebooks/04_feature_engineering.ipynb) and [05 Preprocessing](notebooks/05_preprocessing.ipynb).
- `src/`: the shared code for cleaning, features, preprocessing, validation, tuning, evaluation and explanations.
- `main.py` / `main_regression.py`: train the classifier and the spend model.
- `predict.py` / `predict_regression.py`: write the classification and spend predictions.
- `app.py`: the Streamlit client interface (theme in `.streamlit/`).
- `config.yaml`: the settings for training, validation and prediction.
- `models/best/`: the shared official models, their metadata and validation probabilities.
- `results/`: the scoreboard `runs.csv`, the V12 report and the official spend model report and plots in `regression/`.
- `submissions/`: the final classification file and its spend predictions.
- `scripts/`: optional helpers (`make_oof.py`, `lime_stability.py`).
- `tests/`: pytest tests and `check_*.py` consistency checks.
- `docs/`: screenshots of the app and the explanation figures used below.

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

## Using the shared models

Use Python 3.12 and activate the environment above from the project root. With the
four files in `models/best/`, a fresh checkout can predict without training.

```bash
python predict.py
python predict_regression.py
python -m streamlit run app.py
```

The first command writes the configured Kaggle submission. The second uses its
positive rows to write spend predictions. The app reads both official models.
Only load trusted joblib files from the team. If files are missing, mixed between
runs or incompatible with the installed scikit-learn, restore the complete folder
from one reviewed commit and use the recorded environment. If the team has never
published a model, initialise it with the promotion commands below.

## Training and reviewing a candidate

| Command | Effect |
| --- | --- |
| `python main.py` | Train the local classifier and save its validation probabilities. |
| `python main_regression.py` | Train the local spend model. |
| `python predict.py --local` | Score the test purchases with the local classifier into `submissions/local_predictions.csv`. |
| `python predict_regression.py --local` | Use that file and the local models to write `submissions/local_predictions_regression.csv`. |
| `python main.py --save-best` | Train and offer the classifier for official use. Higher mean temporal F1 wins. |
| `python main_regression.py --save-best` | Train and offer the regressor. Lower mean temporal RMSE wins. |

Both training commands still accept a positional YAML path, for example
`python main.py config.yaml --save-best`. The first accepted run establishes the
baseline for its task. Later runs must strictly improve it. Equal or worse scores
leave the official files unchanged. Compare scores before rounding. Experiments
without the flag never update the shared models. A local leaderboard win alone
does not publish a model.

For each task we compare the training and customer file hashes, the date ranges,
IDs and labels of each training and validation window, the label horizon and the
history policy. CSV hashes ignore Windows versus Unix line endings. A change
blocks promotion. After reviewing it with the team, use both `--save-best` and
`--replace-incompatible` on the training command to establish a new baseline.
This cannot force a worse score through on comparable folds. If the input data
change, rebuild both official models with the same files before using them.

Review these files together before merging. The commands only change files on
the current machine. They do not commit, push or approve a release.

- `models/best/model.joblib` and `models/best/regression.joblib` contain the fitted
  pipelines, training samples for explanations and run metadata.
- `models/best/oof_predictions.csv` comes from the same validation run as the
  classifier. Promoting a regressor leaves it unchanged.
- `models/best/metadata.json` lists both runs, configurations, selected parameters,
  features, classification threshold, fold details, mean scores and standard
  deviations, data and file hashes, library versions and Git provenance. The
  commit identifies the base when code changes are uncommitted. A zip without
  Git history records a null commit. Training also records source hashes.

The model files are compressed and checked against a 100 MiB limit before
promotion. Keep local experiments out of Git. Before replacing V44 with a
different official classifier, update `output.submission_path` to a new version
and regenerate both prediction files. Check that the selected Kaggle file
matches the output from a fresh checkout.

## V44 classification and the official Ridge forecast

The training defaults in `config.yaml` reproduce the V44 Random Forest.
Only Ridge adds `annual_sin`, `annual_cos`, `recent_excess` and `historical_pace`
to its existing inputs. The fifth experimental term, `typical_quarter`, is excluded.
See
[notebook 04, Section 10](notebooks/04_feature_engineering.ipynb) for the formulas,
the feature comparisons and the limitations of reusing the three time periods.

For the saved V44 and Ridge models, use the commands in [Using the shared models](#using-the-shared-models).
To reproduce the fits locally and check them separately, run the commands below.

```bash
python main.py
python main_regression.py
python predict.py --local
python predict_regression.py --local
python -m streamlit run app.py -- --local
```

| Model | Validation over three periods | Output on the supplied data |
|---|---|---|
| V44, seed 42 | F1 **0.77085 ± 0.02430**, ROC AUC 0.81898 | Threshold 0.44, 683 of 986 purchases predicted to return |
| Ridge with the annual rule | RMSE **€1,982.09 ± €127.61**, MAE €1,166.18, R² 0.57106 | A conditional spend estimate for each of those 683 purchases |

The new Ridge uses 50 Optuna trials to choose alpha on earlier data within each
training window. The outer folds and the saved model then apply the same spending
policy. A nonpositive estimate first falls back to a positive `spend_365d / 4`,
or to the training median when the rule is unavailable. For positive annual
spending, average this corrected estimate with `spend_365d / 4`. For a zero or
missing history, keep the corrected estimate. Set `regression.rule.weight` to
`0` to reproduce the four-feature Ridge without the average (RMSE €2,047.75).
The saved model retains its own rule settings. SHAP and LIME explain the
estimator before these adjustments.

The local CSVs are `submissions/local_predictions.csv` and
`submissions/local_predictions_regression.csv`. By default, prediction and
the app load V44 and the four-feature Ridge with the annual rule from `models/best/`.
Use `--local` only to try models from a separate training run.

## Repurchase classifier

### How V12 informed V13

The [original V12 training report](results/run_20261214_102650.txt) records
run `20261214_102650` on 14 December 2026. Its references to `config.yaml`
describe the configuration at the time.

**V12 model selection.** We fixed the forest at 200 trees with balanced class
weights and seed 42. We used Optuna to maximise F1 with 100 trials per study,
three chronological folds and a 90-day label gap. In nested validation, each
outer fold used parameters and a threshold selected on earlier data. The mean
outer F1 was **0.768 ± 0.022** (report lines 42–59).

We then ran a final search across the development data. [Trial 44](results/run_20261214_102650.txt#L61-L83)
selected `max_depth=19`, `min_samples_leaf=10` and `max_features="sqrt"`,
with a threshold of **0.39**. Its mean F1 of **0.775** was the highest score
among the 100 trials on the same folds used for selection. It is an optimistic
estimate of future performance.

**V13 changes.** We kept those forest settings fixed to evaluate the revised
inputs without another hyperparameter search. Both versions use
`purchase_weekday` and `purchase_month_category`. V13 added `alignment`,
`peak_distance` and `cost_fraction`. V12 allowed purchases in the 90-day gap
to supply history during validation. V13 excludes them from both training
and history to match the information available at prediction time.

V13 re-estimated the decision threshold on training data. The
[official model metadata](models/best/metadata.json) records the final threshold
of **0.42** and mean validation F1 of **0.76481 ± 0.02562**. The two versions
differ in features, history policy and tuning procedure, so the score difference
cannot be attributed to any one change.

**Checks on the fixed V13 settings.** Re-tuning on the V13 inputs (run
`20261218_100129`, 50 Optuna trials, nested CV) gave F1 **0.766 ± 0.025**, the
same as the fixed settings. We also tried the four new spending features in the
classifier (V42, F1 **0.770 ± 0.026**). The gain is within one standard deviation,
so V13 keeps its inputs.

### From V13 to V44

V44 (run `20261218_151340`) adds `country_or_region` and `commercial_region`
to the 35 V13 inputs, including `island_missing`. The pipeline looks up these
two categories in `clientes.csv` by `customer_id`. An unmatched customer has
missing location values. Each training fold fits its own encoders. In the
full training set, the country uses one-hot encoding and the commercial
region uses cross-fitted target encoding.

On identical time splits, mean F1 rose from **0.76481** to **0.77085**.
The gain was positive in all three periods. We compared several variants
on these periods, so the improvement may be optimistic. See
[notebook 04, Section 8.2](notebooks/04_feature_engineering.ipynb).
The four new spending features remain exclusive to Ridge.

### Reproducing the V44 submission

To reproduce the shared submission from the saved classifier, run

```bash
python predict.py
```

This writes `submissions/ATI_Group_05_Version44.csv`. The saved V13 CSV stays
available for comparison. V44 changes 45 of its decisions, with 41 fewer
returns and four new ones. Running `python main.py` followed by
`python predict.py --local` reproduces the same V44 decisions in a separate file.

V44 keeps the balanced Random Forest at 200 trees, depth 19, at least 10 samples per
leaf, square-root feature sampling and seed 42. Optuna and feature selection are off.
The calendar features encode weekday and month as categories. The seasonal cosine
has three peaks per year, starting on day 22. Customer alignment averages the cosine
of the phase difference from earlier purchases, including one neutral observation.
Cost divided by positive net sales gives the cost fraction, with zero for missing or
undefined ratios.

For each of three chronological validation periods, the classifier uses only training
purchases more than 90 days before that period. Three earlier folds within that
training window select the F1 threshold. On the supplied data these thresholds are
0.37, 0.44 and 0.39, giving mean validation F1 **0.77085**. Pooling the out-of-fold
training probabilities selects **0.44** for the final model. Each test purchase uses
its own row, training history and the customer table. V44 predicts 683 positives
among 986 purchases.

## Predicting spend over the next 90 days

**How the two models fit together.** The spend model trains only on returners with a
known amount (3,560 of 6,469 training purchases). `predict_regression.py` takes its rows
from the classification file, so the spend file has a row for exactly the purchases marked
as returning (for V44, 683 of the 986 test purchases). A predicted returner never gets
0 EUR (`regression.zero_fallback`): a prediction of 0 or less is replaced by
`spend_365d / 4`, or by the training median if that is missing or 0.
`tests/check_regression.py` checks that the two models agree. The app combines the
probability and the spend into the four segments, so it shows "spend if they return" for
every purchase. The regression scores are measured on customers who actually returned, so
they do not include the classifier's errors.

**Official Ridge run `20261217_212515`** achieved validation RMSE **€1,982.09 ± €127.61**,
MAE **€1,166.18** and R² **0.57106** across the three periods. The rule `spend_365d / 4`
alone had RMSE €2,155 and predicting the training mean had RMSE €3,069.
See [the saved metrics and settings](models/best/metadata.json).

From the project root, run these commands to evaluate the official models.

```bash
python predict.py
python predict_regression.py
python tests/check_regression.py
```

Training with `python main_regression.py` separately saves the experimental `models/regression.joblib`.
`predict.py` writes the classification file. `predict_regression.py` reads that file
and writes `submissions/regression_predictions.csv`, with a row for each predicted
returner only. The `spend_next_90d` column estimates spend if the customer returns.
Validation measures errors on actual returners with a known amount.

To compare V13 spend estimates while keeping the V44 spend file, run
`python predict_regression.py submissions/ATI_Group_05_Version13.csv --output submissions/Version13_spend.csv`.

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

### How the spend models were assessed

- **Folds:** 3 expanding time-based folds with a 90-day label gap, on returners only.
- **Metric:** RMSE in EUR selects the model. MAE and R² are reported next to it.
- **Tuning:** nested cross-validation. Each outer fold tunes on 3 inner folds of its own
  training rows (Optuna, 50 trials), so the validation rows never choose a setting.
- **Floors:** the mean training spend (RMSE 3,069 EUR) and the rule `spend_365d / 4`
  (2,155 EUR).

### Initial model comparison and train/validation gap

| Model | Train RMSE | Validation RMSE (± fold std) | Gap | MAE | R² |
|---|---|---|---|---|---|
| Linear regression | 1,749 | 2,127 ± 110 | 378 | 1,249 | 0.507 |
| XGBoost | 1,546 | 2,131 ± 121 | 585 | 1,259 | 0.509 |
| **Ridge (chosen)** | 1,755 | 2,132 ± 64 | 377 | 1,243 | 0.505 |
| Random forest | 1,498 | 2,250 ± 140 | 752 | 1,269 | 0.450 |
| Histogram gradient boosting | 1,607 | 2,259 ± 69 | 651 | 1,290 | 0.447 |
| Rule `spend_365d / 4` | 1,917 | 2,155 ± 51 | 238 | 1,279 | 0.495 |

The table compares the original models before the fallback for nonpositive forecasts.
With that fallback, the earlier Ridge had validation RMSE €2,125.76 and a train–validation
gap of €371.05. Adding the four spending inputs and the 50% annual rule reduced RMSE
to €1,982.09 and the gap to €242.15. The standard deviation across periods rose from
€59.69 to €127.61.

- **Why ridge.** Linear regression, XGBoost and ridge are tied: 4 EUR apart, far less than
  the variation between folds. Ridge varies least between folds, overfits less than
  XGBoost and is easier to explain. Linear regression has a marginally lower RMSE.
- **Overfitting.** Part of every gap comes from the validation periods being harder to
  predict, since the rule fits nothing and still has a gap of 238 EUR. Ridge and linear
  regression overfit little. The tree models fit the training rows much more closely.

### Target and preprocessing

Validation RMSE in EUR:

| Target and money columns | Ridge | Linear | XGBoost |
|---|---|---|---|
| **EUR target, money columns in EUR** | **2,132** | **2,127** | **2,131** |
| EUR target, classifier's `log1p` and capping | 2,625 | 2,708 | 2,237 |
| Log target, money columns in EUR | 3,980 | 2,961 | 2,574 |
| Log target, classifier's `log1p` and capping | 2,823 | 3,043 | 2,526 |

- **The target is not log-transformed** (`regression.log_target: false`). `log1p` makes
  `spend_next_90d` almost symmetric, but it gave worse RMSE for all three models.
- **Money columns stay in EUR**, without the `log1p` and capping the classifier uses.
  Counts and gaps keep `log1p`. The other steps are median imputation, robust scaling,
  one-hot and target encoding of the categories, and removal of `spend_30d`.

### Feature engineering and selection

The table below compares validation RMSE in EUR for the original feature set.

| Model | Original setup | Adding `spend_pace_ratio` | With `vote` feature selection |
|---|---|---|---|
| Ridge | 2,132 | 2,127 | 2,143 |
| Linear | 2,127 | 2,128 | 2,129 |
| XGBoost | 2,131 | 2,221 | 2,176 |

- The official Ridge uses `gap_ratio`, `tax_rate`, `island_missing` and
  `past_repeat_rate` plus `annual_sin`, `annual_cos`, `recent_excess` and `historical_pace`.
- **`spend_pace_ratio`** (spend in the last 90 days against a quarter of the last 365)
  gave no real gain and hurt XGBoost, so it is not used.
- **Feature selection** (a vote of random forest, gradient boosting and lasso, 2 of 3)
  did not improve any model, so it is off.

Every run is a row in `results/runs_regression.csv`, with its report in
`results/regression/`.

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

The Streamlit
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
of non-returns over the 90 days following each selected purchase. With V44 the
20% example gives about 35 estimated non-returns. This assumes similar outcomes
for similar scores over time. The data cannot tell us how an incentive would
change those outcomes. The spend metric averages probability-weighted spend
across selected customers.

**Customers** describes the customers of `clientes.csv` by country, region, island
and first year, with filters. It compares them with what happened after their
`train.csv` purchases and with the predictions for `test.csv`, and lists the
customers at risk. Groups with fewer than 30 purchases are greyed out. The classifier
uses country, commercial region and the missing-island flag. Only the flag
enters the spend model.

**About the model** shows the saved run's validation scores and calibration.
The chart compares predicted and observed return rates for groups of validation
purchases. The app checks both the run ID and file integrity. Restore the official folder
from one commit if they disagree. The optional `scripts/make_oof.py` helper
rebuilds only a local fixed-model CSV.

## Explaining the model (class 14)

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
  trust it. LIME samples at random, so `python scripts/lime_stability.py` (after `main.py`)
  explains the same purchases with several seeds and reports how often the top features stay
  the same.

SHAP and LIME explain the final model on `test.csv` purchases, which it never trained on (a
model is often more confident on its own training rows). The training rows are only the
background: what "an average purchase" looks like.

The app (`app.py`) uses `shap_contributions` and `lime_rules` from the same file. Both measure
against `bundle["background"]`: 200 cleaned training rows that `main.py` saves with the model.

The results below explain the official V13 classifier in `models/best/model.joblib` (run
`20261217_141607`: random forest, F1 0.765 ± 0.026, threshold 0.42). The plots come from
rerunning `python main.py` with the V13 configuration and `explain.enabled: true` (run
`20261218_084808`). That refit gives the same probabilities as the official model on all 986
test purchases (largest difference 3 × 10⁻¹⁶), so it explains the submitted predictions.

### What drives the model overall

![Both global rankings](docs/explain/rankings.png)

**Top 3 features**

| | Permutation importance (drop in ROC-AUC, mean ± std) | mean \|SHAP\| on 300 test.csv purchases (probability) |
|---|---|---|
| 1 | `peak_distance` (0.0084 ± 0.0017) | `purchase_count_365d` (0.039) |
| 2 | `purchase_count_365d` (0.0074 ± 0.0020) | `spend_365d` (0.032) |
| 3 | `alignment` (0.0063 ± 0.0055) | `prior_mean_gap_days` (0.032) |

The two rankings share a core: `purchase_count_365d`, `spend_365d` and `prior_mean_gap_days`
are in the top 5 of both. In the permutation importance, `spend_365d` and `prior_mean_gap_days`
(both 0.0059) are 4th and 5th, within one standard deviation of 2nd and 3rd. The order differs
for three reasons:

- **Redundant history columns share their importance.** Shuffling one purchase count barely
  hurts the model, because it falls back on the other counts. Shuffled together, the five
  `purchase_count_*` columns cost 0.039 ROC-AUC, the four spend columns 0.026 and the four
  recency columns 0.013: each group more than any single column. The two seasonal features
  have almost no substitute. The only other calendar input, `purchase_month_category`, costs
  0.0010. So shuffling them removes information the model cannot recover elsewhere.
- **`alignment` is unstable across folds.** Its standard deviation (0.0055) is almost as large
  as its mean, so its 3rd place is less reliable than the others.
- **`past_repeat_rate` moves predictions without improving the ranking much.** It is 4th by
  SHAP (0.029) but its permutation importance (0.0028 ± 0.0030) is not clearly above zero. A
  customer's past repeat rate describes the same habit as their purchase counts and usual gap,
  so the model loses little when it is shuffled.

![SHAP beeswarm](docs/explain/shap_beeswarm.png)

**Directions.** The beeswarm shows the directions, and all but one are what the business would
expect:

- Many purchases in the last year (and the last 180 and 90 days), high spend in the last year
  and a high past repeat rate raise the probability.
- A long usual gap between purchases and a long time since the previous purchase lower it.
- `peak_distance` measures how close the purchase is to one of three yearly sales peaks (around
  22 January, 24 May and 23 September). Purchases near a peak are more likely to be followed by
  another one. This matches notebook 02's monthly repeat rates (January 69%, May 72%,
  September 69%; March 44%, November 47%). In train, 69% of the 1,315 purchases closest to a
  peak (`peak_distance` > 0.5) repeat, against 48% of the 3,307 closest to a trough (< −0.5).
- **High `alignment` lowers the probability**, which looks surprising at first. `alignment`
  measures how close this purchase falls to the customer's earlier purchases in the same
  four-month cycle. In train, purchases with alignment above 0.4 repeat 34% of the time (1,473
  purchases), against 58–71% in every other band. Our reading: a customer whose purchases
  always fall at the same point of the cycle tends to buy about once per cycle, so the next
  purchase is due roughly four months (about 122 days) later, beyond the 90-day window.
- Higher line discounts (`Total Desc_ Linha`) slightly raise the probability. This is worth
  checking with the business: discounts may go to regular customers rather than cause returns.

No input describes a protected characteristic of a person. The operational categories
(salesperson, zone, warehouse, transport, payment, document series) each move the probability
by about 0.006 or less on average.

### Two test.csv purchases explained

![High probability](docs/explain/example_high.png)

*Purchase 10003351: probability 0.88 (the average purchase is 0.52).* The customer bought 15
times in the last year (+0.065), usually buys every 34 days (+0.043), spent about 43,000 EUR in
that year (+0.040) and came back after 86% of their past purchases (+0.039). LIME picks the same
variables in the same direction (`purchase_count_365d > 7`: +0.085, `past_repeat_rate > 0.74`:
+0.056, `spend_365d > 6,843`: +0.050, `prior_mean_gap_days <= 47.7`: +0.046). Its fidelity R² is
0.36, above the 0.3 rule of thumb, so it is a reasonable second opinion. Its local model gives
0.77, lower than the forest's 0.88, so its exact weights are approximate.

![Low probability](docs/explain/example_low.png)

*Purchase 10001550: probability 0.26.* This purchase falls where the customer usually buys in
the cycle (alignment 0.5: −0.039). The customer usually waits 185 days between purchases
(−0.031), came back after only 47% of past purchases (−0.031), bought once in the last year
(−0.030), last bought 246 days ago (−0.028) and spent about 625 EUR in that year (−0.025). LIME
agrees on the variables and directions (`prior_mean_gap_days > 103.9`: −0.060,
`spend_365d <= 637.7`: −0.047, `purchase_count_365d <= 1`: −0.046, `alignment > 0.37`: −0.046).
But its fidelity R² is 0.25, below the 0.3 rule of thumb, and its local model gives 0.38, not
0.26. So here we rely on SHAP, whose contributions add up exactly to the probability.

### What it means for the commercial team

- **The model mainly reads the customer's buying rhythm.** It asks whether this customer usually
  buys more often than every 90 days: purchases in the last year, the usual gap and the past
  repeat rate. Regular customers with short gaps, like purchase 10003351, are very likely to
  return without help. They are candidates for retention and account management, not
  incentives.
- **Incentives should go to infrequent customers.** Customers with long usual gaps, few
  purchases in the last year and a long time since their previous purchase, like purchase
  10001550, are the ones unlikely to return within 90 days.
- **Timing matters.** Purchases near the late-January, late-May and late-September peaks are
  followed by another purchase more often. A purchase made in a trough (March, July, November)
  is a stronger signal that the customer needs a reason to come back. Customers who buy once
  per cycle at the same time (high `alignment`) predictably fall outside the 90-day window. A
  reminder timed before their usual date could test whether their next purchase can be brought
  forward.
- **These are associations, not causes.** The explanations describe what the model learned
  from past purchases. For example, the positive effect of line discounts does not show that
  discounts make customers return. Testing that needs an experiment.

## Dataset

- `data/train.csv`: one row per past purchase, with order totals, customer history features and the two targets, `repeat_purchase_90d` and `spend_next_90d`.
- `data/test.csv`: the 986 purchases to score, with the same inputs and no targets. `data/sample_submission.csv` shows the Kaggle format (`ID,repeat_purchase_90d`).
- `data/clientes.csv`: the 1,143 customers, with location, customer type and first year. Notebook 02 cleans it.
