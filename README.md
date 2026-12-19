# ETAI Group 5 · Customer repurchase and spending

For each purchase, the **V44 Random Forest** predicts whether the customer will buy again within 90 days. For customers predicted to buy again, **Ridge** estimates how much the customer will spend over those 90 days, excluding the current purchase.

| Official model | Run | Temporal validation | Output on the supplied test data |
|---|---|---|---|
| V44 Random Forest | `20261218_151340` | F1 **0.77085 ± 0.02430** · ROC AUC 0.81898 | [Kaggle submission](submissions/ATI_Group_05_Version44.csv) · 683 positives out of 986 purchases (69.27%) |
| Ridge with the annual spending rule | `20261217_212515` | RMSE **€1,982.09 ± €127.61** · MAE €1,166.18 · R² 0.57106 | [Spend predictions](submissions/regression_predictions.csv) · 683 rows |

Scores are means across three chronological validation periods. The ± values show the sample standard deviation across periods. The [official metadata](models/best/metadata.json) records both runs, including their fold scores, inputs, settings and library versions. It also holds the per-period Ridge scores.

[Setup](#environment-setup) · [Run predictions](#using-the-shared-models) · [Train locally](#training-and-reviewing-a-candidate) · [Classifier](#repurchase-classifier-v44-random-forest) · [Spend model](#spend-model-ridge) · [App](#client-interface) · [Tests](#tests-and-consistency-checks)

## Environment setup

Run all commands from the repository root. Both saved models were trained with **Python 3.12.14** and **scikit-learn 1.9.1**. Use Python 3.12 and install [requirements.txt](requirements.txt) in the project environment. The model loader checks the exact scikit-learn version.

If Python 3.12 is not installed, install it first. On macOS, run `brew install python@3.12` (with [Homebrew](https://brew.sh)). On Windows, run `winget install Python.Python.3.12`. Both systems can also use the installer from [python.org](https://www.python.org/downloads/). On Windows it includes the `py` launcher used below. Open a new terminal afterwards.

### macOS and Linux

```bash
python3.12 -m venv venv
source venv/bin/activate
python -m pip install -r requirements.txt
```

### Windows PowerShell

```powershell
py -3.12 -m venv venv
.\venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
```

In Command Prompt, activate the environment with `venv\Scripts\activate.bat`. If PowerShell blocks activation, use `.\venv\Scripts\python.exe` in place of `python` for installation and all commands below. This also works when VS Code has activated another project's environment.

To check the active interpreter and installed version, run

```bash
python -c "import sys, sklearn; print(sys.executable, sklearn.__version__)"
```

## Using the shared models

A fresh checkout includes the four files in [models/best/](models/best/). The prediction scripts and app load those models directly. Training and notebook execution are optional.

```bash
python predict.py
python predict_regression.py
python -m streamlit run app.py
```

1. `predict.py` writes [ATI_Group_05_Version44.csv](submissions/ATI_Group_05_Version44.csv) with `ID` and `repeat_purchase_90d`. **Upload this two-column file to Kaggle.**
2. `predict_regression.py` reads the classification CSV, selects rows with `repeat_purchase_90d = 1` and writes [regression_predictions.csv](submissions/regression_predictions.csv) with the additional `spend_next_90d` column in euros.
3. Streamlit opens the [client interface](#client-interface). It also works without first generating the CSV files.

The first two commands regenerate the configured submission files. To keep them untouched while checking the saved models, use separate output paths.

```bash
python predict.py data/test.csv check.csv
python predict_regression.py check.csv --input data/test.csv --output check_spend.csv
```

To score other purchases, replace `data/test.csv` in **both** commands with a CSV using the same input columns and unique purchase IDs. The classification and spending scripts must use the same purchases. Each purchase uses its own row, earlier training history and the customer lookup. No other test row supplies history.

Load only trusted model files. If the official files are missing, mixed across runs or incompatible, check the active interpreter and restore the complete `models/best/` folder from a single reviewed commit.

## Repository structure

| Location | Purpose |
|---|---|
| [data/](data/) | Supplied transaction files, customer profiles and sample submission |
| [config.yaml](config.yaml) | Paths, model settings, feature lists, validation, thresholds and explanations |
| [src/](src/) | Shared cleaning, feature engineering, training, validation, prediction and explanation functions |
| [main.py](main.py) and [main_regression.py](main_regression.py) | Train the classifier and the spend model from raw data |
| [predict.py](predict.py) and [predict_regression.py](predict_regression.py) | Generate the two CSV files from saved models |
| [app.py](app.py) | Streamlit interface for individual purchases, batches and customer analysis |
| [models/best/](models/best/) | Official models, run metadata and matching out-of-fold probabilities |
| [results/](results/) | Run logs, final reports and explanation plots for both tasks |
| [scripts/](scripts/) | Optional helpers for validation probabilities and LIME stability |
| [tests/](tests/) | Unit tests and separate consistency checks |
| [docs/](docs/) | Streamlit screenshots |

### Notebooks

To reproduce the analysis, run the notebooks in order with the project environment as the kernel. The training scripts handle their own cleaning.

1. [Data cleaning](notebooks/01_data_cleaning.ipynb) checks purchases, repairs history and verifies missing spend targets.
2. [Customer data cleaning](notebooks/02_customer_data_cleaning.ipynb) validates customer IDs, geographic codes and lookup coverage.
3. [Exploratory analysis](notebooks/03_eda.ipynb) examines the targets, seasonal patterns and differences between train and test.
4. [Feature engineering](notebooks/04_feature_engineering.ipynb) compares the classifier inputs in §§8.1–8.2 and separates the Ridge feature and annual-rule effects in §10.
5. [Preprocessing](notebooks/05_preprocessing.ipynb) compares preprocessing options with XGBoost, then tests them on V44 in §7.

## Tests and consistency checks

Run the unit tests from the project root.

```bash
python -m unittest discover -s tests -p "test_*.py"
```

The suite includes [test_classification.py](tests/test_classification.py) for feature selection by task, time-safe threshold selection, customer lookup and export paths, [test_history.py](tests/test_history.py) for purchase history and [test_artifacts.py](tests/test_artifacts.py) for model promotion and integrity.

Run the additional checks individually. These scripts are separate from unit test discovery.

| Command | What it checks |
|---|---|
| `python tests/check_client.py` | Agreement between the client interface and batch predictions using the official models. Takes about 5 minutes. |
| `python tests/check_regression.py` | Returner IDs, spending amounts and agreement with single-purchase predictions |
| `python tests/check_cleaning.py` | Agreement with the cleaned CSVs from notebook 01 (run notebook 01 first, otherwise that part is skipped). Takes about 10 minutes. |
| `python tests/check_preprocessor.py` | Preprocessing behaviour |
| `python tests/check_selection.py` | Feature selectors |

## Training and reviewing a candidate

To reproduce both fits locally from the raw CSVs, run the following from the project root. The regression search takes longer because it tunes Ridge separately in each validation window. The commands below keep the official models and submission files unchanged.

```bash
python main.py
python main_regression.py
python predict.py --local
python predict_regression.py --local
```

| Command | Effect |
| --- | --- |
| `python main.py` | Save the local classifier to `models/model.joblib` and validation probabilities to `models/local_oof_predictions.csv`. |
| `python main_regression.py` | Save the local spend model to `models/regression.joblib`. |
| `python predict.py --local` | Score the test purchases with the local classifier into `submissions/local_predictions.csv`. |
| `python predict_regression.py --local` | Use that file and the local models to write `submissions/local_predictions_regression.csv`. |
| `python main.py --save-best` | Train and offer the classifier for official use. Higher mean temporal F1 wins. |
| `python main_regression.py --save-best` | Train and offer the regressor. Lower mean temporal RMSE wins. |
| `python -m streamlit run app.py -- --local` | Open the app with the locally trained models. |

Both training commands accept a positional YAML path, for example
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

### Finding the results

| Task | Reviewed runs | Final report | Final figures |
|---|---|---|---|
| Classification | [runs_classification.csv](results/classification/runs_classification.csv) | [V44 Random Forest](results/classification/final/run_20261218_151340.txt) | [V44 explanations](results/classification/final/explain_20261218_151340/) |
| Regression | [runs_regression.csv](results/regression/runs_regression.csv) | [Ridge with the annual rule](results/regression/final/run_20261217_212515.txt) | [Ridge explanations](results/regression/final/explain_20261217_212515/) |

The [V12 tuning report](results/classification/tuning/run_20261214_102650.txt) records the Optuna search that chose V44's forest settings.

Each task has a Git-ignored `local/` folder for new reports, plots and scores. The terminal scoreboard includes both local and reviewed runs. The shared CSVs and the `final/`, `ablation/` and `tuning/` folders are reviewed snapshots. When promoting a new official model, update its shared results and check the run ID against [metadata.json](models/best/metadata.json).

## Data cleaning

[Notebook 01](notebooks/01_data_cleaning.ipynb) checks every purchase column against the purchase history, and [notebook 02](notebooks/02_customer_data_cleaning.ipynb) checks `clientes.csv`. The training and prediction scripts apply the same cleaning through `src/cleaning.py`.

- **Empty rows and duplicates.** 65 training rows contain only `ID`, `customer_id` and the target. We remove them, and no prediction is lost because `test.csv` has none. The only 10 duplicates are among these rows, so every remaining row is a distinct purchase.
- **History values.** We repair a value only when the customer's purchase history confirms it. The remaining gaps go to the imputer inside the pipeline.

| Column | Problem (train / test) | Treatment |
|---|---|---|
| `prior_mean_purchase_value` | `1e9` placeholders, sign flips and inflated values (78 / 11); missing (194 / 30) | Recomputed as total prior spend / prior purchase count |
| `prior_max_purchase_value` | Impossible given the total, minimum or standard deviation (48 / 7) | Restored from the history: all 48 in train, 2 of 7 in test |
| `spend_365d` | Invalid (70 / 11); missing (195 / 30) | Recovered: all 265 in train, 30 of 41 in test |
| `days_since_previous_purchase` | `-4` (16 / 2); missing despite a previous purchase (193 / 30) | Rebuilt from the tenure or the purchase dates |
| `prior_mean_gap_days` | `-4` (16 / 2); missing despite 2+ previous purchases (195 / 30) | Rebuilt the same way |

- **Invoice totals.** Gross − discounts = net and net + tax = amount payable hold on every row within €0.02, so no monetary column needed correcting.
- **Missing spend targets.** Of 196 purchases followed by a return but without `spend_next_90d`, 135 are recovered from later purchases whose full 90 days fall inside the training data. The other 61 still count for classification and are left out of the spend model.
- **Categories.** The anonymised labels keep only their number, as text, and are encoded as categories, never as numbers.
- **`random_noise`.** It shows no association with either target: Spearman ρ = −0.008 (p = 0.51) with a return and 0.014 (p = 0.40) with spend among returners ([notebook 04 §7](notebooks/04_feature_engineering.ipynb)). Both final models leave it out. The optional probe selector uses it only as a reference for discarding weaker columns.

## Repurchase classifier: V44 Random Forest

V44 predicts, for every purchase, whether the customer will buy again within 90 days. It trains on all **6,469** cleaned training purchases, first purchases included, and has **37 inputs**: 27 numeric (the purchase's own values, the purchase history, the rolling counts and spend, and the engineered `gap_ratio`, `past_repeat_rate` and seasonal features) and 10 categories, including `country_or_region` and `commercial_region` from `clientes.csv`. Inside the pipeline, `spend_30d` is dropped as a near-duplicate of another column (|Spearman| > 0.95), so the forest uses 36. `random_noise` and the invoice totals that follow from other columns are left out. A probability of at least **0.44** counts as a return. On `test.csv` this selects 683 of 986 purchases, and only those receive a spend estimate from Ridge.

### How the classifier models were assessed

We select models by **F1 on the positive class** (`repeat_purchase_90d = 1`), because the Kaggle competition scores submissions with it. F1 ignores correctly predicted non-returns, and 56% of purchases are followed by a return, so always predicting a return already scores 0.715 on our validation periods (the floor column of the run log). V44's 0.771 should be read against that floor. F1 depends on the decision threshold, so we choose the threshold rather than fixing it at 0.5: within each validation period it is selected on three earlier splits, which keeps the reported F1 free of threshold tuning on its own labels. The selected thresholds (0.37–0.44) are close to half the F1 achieved, where the F1-maximising threshold lies for calibrated probabilities (Lipton, Elkan and Narayanaswamy, 2014). We also report **ROC AUC**, which does not depend on the threshold and measures how well the model ranks returners above non-returners. When two models differ in F1 but not in ROC AUC, the difference comes from where the threshold falls, not from better predictions.

### Initial model comparison

We first compared six classifiers on the same three chronological validation periods. Each was tuned, with robust scaling, median imputation and no feature selection. The table shows mean F1 across the periods. This early comparison used the inputs and validation setup available then, before the 13 December fixes to temporal leakage, so its scores are not directly comparable with V44's. The [run log](results/classification/runs_classification.csv) records every run.

| Model | Mean F1 ± SD | Period 1 | Period 2 | Period 3 |
|---|---:|---:|---:|---:|
| **Random forest** | **0.7624 ± 0.0241** | 0.750 | 0.747 | 0.790 |
| Histogram gradient boosting | 0.7581 ± 0.0285 | 0.730 | 0.757 | 0.787 |
| Naive Bayes | 0.7559 ± 0.0246 | 0.734 | 0.751 | 0.782 |
| XGBoost | 0.7532 ± 0.0312 | 0.735 | 0.736 | 0.789 |
| AdaBoost | 0.7472 ± 0.0328 | 0.743 | 0.717 | 0.782 |
| Logistic regression | 0.7353 ± 0.0350 | 0.710 | 0.720 | 0.775 |

The random forest had the highest mean F1. We chose it for its score and then kept refining it. The log also holds single runs of other families, on later dates and settings that may differ from this comparison. These were a voting ensemble of random forest and histogram gradient boosting (0.7654), CatBoost (0.7628), an oblique random forest (0.7616), extra trees (0.7577) and an MLP (0.7407). None of those beat the random forest's best score at the time (0.768, run `20261205_185450`).

### How V12 informed V13

The [original V12 training report](results/classification/tuning/run_20261214_102650.txt) records
run `20261214_102650` on 14 December 2026. Its references to `config.yaml`
describe the configuration at the time.

**V12 model selection.** We fixed the forest at 200 trees with balanced class
weights and seed 42. We used Optuna to maximise F1 with 100 trials per study,
three chronological folds and a 90-day label gap. In nested validation, each
outer fold used parameters and a threshold selected on earlier data. The mean
outer F1 was **0.768 ± 0.022** (report lines 42–59).

We then ran a final search across the development data. [Trial 44](results/classification/tuning/run_20261214_102650.txt#L61-L83)
selected `max_depth=19`, `min_samples_leaf=10` and `max_features="sqrt"`,
with a threshold of **0.39**. Its mean F1 of **0.775** was the highest score
among the 100 trials on the same folds used for selection. It is an optimistic
estimate of future performance.

**V13 changes.** We kept those forest settings fixed to evaluate the revised
inputs without another hyperparameter search. Both versions use
`purchase_weekday` and `purchase_month_category`. V13 added `alignment`,
`peak_distance` and `cost_fraction`. V12 allowed purchases in the 90-day gap
to supply history during validation. V13 excludes them from both training
and history to mirror `test.csv`: its first purchase comes 98 days after the
last training purchase, and the purchases in between appear in neither file
(only the given history columns count them).

The historical V13 model used a threshold of **0.42**. [Notebook 04 §8.1](notebooks/04_feature_engineering.ipynb) reproduces its mean validation F1 of **0.76481 ± 0.02562** using independently selected thresholds for each period. V12 and V13 differ in features, history policy and tuning procedure, so the score difference cannot be attributed to a single change.

### From V13 to V44

V44 (run `20261218_151340`) adds `country_or_region` and `commercial_region`
to V13’s 35 inputs, which already include `island_missing`. The pipeline looks up these
two categories in `clientes.csv` by `customer_id`. An unmatched customer has
missing location values. Each training fold fits its own encoders. In the
full training set, the country uses one-hot encoding and the commercial
region uses cross-fitted target encoding.

On identical time splits, mean F1 rose from **0.76481** to **0.77085**.
The gain was positive in all three periods. We compared several variants
on these periods, so the improvement may be optimistic. See
[notebook 04 §8.2](notebooks/04_feature_engineering.ipynb).
The four new spending features remain exclusive to Ridge.

V44 keeps the balanced Random Forest at 200 trees, depth 19, at least 10 samples per
leaf, square-root feature sampling and seed 42. Optuna and feature selection are off.
The calendar features encode weekday and month as categories. The seasonal cosine
has three peaks per year, starting on day 22. Customer alignment averages the cosine
of the phase difference from earlier purchases, including one neutral observation.
Cost divided by positive net sales gives the cost fraction, with zero for missing or
undefined ratios.

### Final V44 results: validation and the saved threshold

For each period, the training window ends more than 90 days before validation. We exclude purchases in the gap from both fitting and history repairs. We fit preprocessing within the training window and use three earlier splits to select a threshold for that period.

| Period | Training rows | Validation rows | Threshold | F1 | ROC AUC |
|---|---:|---:|---:|---:|---:|
| Jul 2021 – Oct 2022 | 3,709 | 848 | 0.37 | 0.745 | 0.824 |
| Oct 2022 – Dec 2023 | 4,586 | 871 | 0.44 | 0.774 | 0.822 |
| Dec 2023 – Feb 2025 | 5,359 | 869 | 0.39 | 0.794 | 0.811 |
| **Mean** | | | | **0.77085** | **0.819** |

**Deployment threshold.** After validation, we pooled the 2,588 out-of-fold predictions to choose **0.44** and refitted V44 on all 6,469 cleaned training purchases. The [validation F1 of 0.77085](notebooks/05_preprocessing.ipynb) uses the three thresholds chosen on earlier splits.

**Why feature selection stays off.** In [notebook 05 §7](notebooks/05_preprocessing.ipynb), requiring one vote gave the highest mean F1 (0.77162), a gain of 0.00077. It helped in the first period and lost ground in both later periods. The probe scored 0.77113. We kept the fixed inputs because no alternative improved F1 in all three periods. V44 uses median imputation, mixed encoding and no anomaly score.

**Invoice columns left out.** `Total Bruto` and `Total Liquido` follow from `Total a Pagar`, discounts and tax through the invoice equations ([notebook 01 §4](notebooks/01_data_cleaning.ipynb)), and they rank almost exactly like `Total a Pagar` ([notebook 04 §9](notebooks/04_feature_engineering.ipynb)). Tax and cost enter V44 as the ratios `tax_rate` and `cost_fraction`. To test the other six raw columns (`Total Imp_`, `Total Portes`, `Total Desc_ Global`, `Custo`, `N_ Detalhes` and `invoice_count_current_purchase`), we added them back to V44 with their earlier log1p and capping and changed nothing else ([run `20261219_133424`](results/classification/ablation/run_20261219_133424.txt)). Mean F1 fell from 0.77085 to 0.77038: it rose in the first period (0.750 vs 0.745) and fell in the other two (0.770 vs 0.774 and 0.791 vs 0.794). Mean ROC AUC was 0.818, against 0.819 for V44. The six columns improved F1 in only one period, so they stay out.

Compared with the [historical V13 file](submissions/ATI_Group_05_Version13.csv), V44 changes 45 of 986 decisions. It switches 41 purchases from 1 to 0 and four from 0 to 1. This reduces the number of purchases selected for a spend forecast from **720 to 683**. The two classifiers agree on 679 positive purchases.

### Where classification errors occur

Across the three validation periods, using each period's threshold, V44 missed 216 returns and predicted 511 returns that did not occur. These are purchase counts. One customer can contribute multiple purchases.

| Prior purchases | Validation purchases | Errors | Error rate |
|---|---:|---:|---:|
| 0–1 | 228 | 79 | 34.6% |
| 2–19 | 1,069 | 379 | 35.5% |
| 20–49 | 781 | 223 | 28.6% |
| 50 or more | 510 | 46 | 9.0% |

The error rate was lowest among purchases with extensive history. These groups describe the observed validation periods. They do not measure how an individual customer's behaviour would change after an intervention.

## Spend model: Ridge

Ridge trains on the **3,560 purchases** followed by a return with a known or verified spending amount. Its validation metrics describe this group, so they exclude errors from the classifier. At prediction time, the classification CSV decides which purchases receive spend estimates. The two geographic inputs added to V44, `country_or_region` and `commercial_region`, are excluded from Ridge. Both models use `island_missing`.

### How the spend models were assessed

We select models by RMSE in euros and also report MAE and R². Each of the three outer periods uses only returners with verified spend. For Ridge, Optuna runs 50 trials on three earlier splits within each outer training window.

Ridge and the classifier both exclude the 90-day gap from validation history. Missing spend amounts
are verified separately within each training window. An invoice or label that
arrives later cannot confirm a training amount. Inner validation uses the labels
available to its outer training window. The final model can use all verified
training amounts.

The annual rule alone had mean validation RMSE €2,155.48. Predicting the training mean gave €3,068.59.

### Historical regression experiments

The next three tables document the original model, preprocessing and feature-selection decisions. These experiments used the earlier inputs before the nonpositive fallback, the four additional spending features and the 50/50 rule. The [regression log](results/regression/runs_regression.csv) records their validation results. The [archived reports](https://github.com/L4DR48/ETAI-Group5/tree/6d1195e18d206224640b6e09b239f217e21fc225/results/regression) also report training scores and gaps. Monetary values are rounded to whole euros.

#### Initial spend model comparison

| Model | Train RMSE | Validation RMSE (± fold std) | Gap | MAE | R² |
|---|---|---|---|---|---|
| Linear regression | 1,749 | 2,127 ± 110 | 378 | 1,249 | 0.507 |
| XGBoost | 1,546 | 2,131 ± 121 | 585 | 1,259 | 0.509 |
| Ridge (initial fit) | 1,755 | 2,132 ± 64 | 377 | 1,243 | 0.505 |
| Random forest | 1,498 | 2,250 ± 140 | 752 | 1,269 | 0.450 |
| Histogram gradient boosting | 1,607 | 2,259 ± 69 | 651 | 1,290 | 0.447 |
| Rule `spend_365d / 4` | 1,917 | 2,155 ± 51 | 238 | 1,279 | 0.495 |

Linear regression had the lowest mean RMSE in this initial comparison. Ridge varied less across periods than linear regression and XGBoost, with a much smaller train–validation gap than XGBoost. Even the annual rule, which fits no parameters, has a €238 gap. Changes in purchase mix across periods can contribute to the gap.

#### Target and preprocessing

The historical target and preprocessing experiments gave the following validation RMSE in euros. Ridge and XGBoost were tuned separately for each configuration, so the fitted hyperparameters can also differ.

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

#### Feature engineering and selection

Each alternative changes one aspect of the original setup. The table shows mean validation RMSE in euros.

| Model | Original setup | Adding `spend_pace_ratio` | With `vote` feature selection |
|---|---|---|---|
| Ridge | 2,132 | 2,127 | 2,143 |
| Linear | 2,127 | 2,128 | 2,129 |
| XGBoost | 2,131 | 2,221 | 2,176 |

Adding `spend_pace_ratio` lowered the original Ridge RMSE by about €4 and increased XGBoost RMSE by about €90. The final model excludes it. Vote selection increased RMSE for all three models in this comparison.

The experiments above used `vote`. With `regression.feature_selection.method` set to `multi_vote`
and selection enabled, RFE builds its chronological splits after filtering to
known spend and rechecks label availability at each split. It rebuilds history
and fits preprocessing on the training rows of each split. Different time periods
can have different numbers of encoded columns, so RFE compares the fraction of
columns to keep. It then refits on the full training window with that fraction.

### Adding four spending features

After the initial comparison, we changed how Ridge handles zero or negative estimates. It uses a positive `spend_365d / 4` when available and the training median otherwise. With the original inputs, this brought mean validation RMSE to €2,125.76. We kept this fallback in all four comparisons below.

The official Ridge run `20261217_212515` has 34 inputs. `spend_30d` is dropped inside the pipeline as for the classifier, so Ridge uses 33. Four are specific to spending. `annual_sin` and `annual_cos` allow the effect of annual spend to vary through the year. `recent_excess` compares recent spending with the amount implied by the customer's usual basket. `historical_pace` converts prior lifetime spending to a 90-day rate. [Notebook 04 §10](notebooks/04_feature_engineering.ipynb) gives the formulas and comparisons.

With the four extra features alone, mean validation RMSE fell to €2,047.75, a reduction of €78.01.

### Testing the annual spending rule

We then tested a 50/50 average of the Ridge estimate and `spend_365d / 4` for purchases with positive annual spend. We kept the corrected Ridge estimate for all other purchases.

| Ridge configuration | Mean RMSE | Mean MAE | Mean R² |
|---|---:|---:|---:|
| Original inputs with nonpositive fallback | €2,125.76 | €1,235.65 | 0.508 |
| Original inputs plus the 50/50 annual rule | €2,073.75 | €1,214.18 | 0.532 |
| Four extra features without averaging | €2,047.75 | €1,196.42 | 0.542 |
| **Four extra features with the 50/50 rule** | **€1,982.09** | **€1,166.18** | **0.571** |

[Notebook 04 §10](notebooks/04_feature_engineering.ipynb) also tested vote selection with the **final four spending features and annual rule**. It raised mean RMSE from **€1,982.09 to €2,014.17**, so the official Ridge keeps feature selection off.

### Final Ridge results

Both runs use the same three validation periods and the same fallback for nonpositive estimates. The final run adds the four spending inputs and the 50/50 annual rule, with the Ridge penalty tuned for each setup. The gap is mean validation RMSE minus mean training RMSE. All monetary values are in euros.

| Ridge run | Train RMSE | Validation RMSE ± SD | Gap | Validation MAE | Validation R² |
|---|---:|---:|---:|---:|---:|
| [Earlier Ridge 20261217_160642](results/regression/ablation/run_20261217_160642.txt) | 1,754.71 | 2,125.76 ± 59.69 | 371.05 | 1,235.65 | 0.50786 |
| [Official Ridge 20261217_212515](models/best/metadata.json) | 1,739.94 | 1,982.09 ± 127.61 | 242.15 | 1,166.18 | 0.57106 |

Adding the four features and the annual rule lowered mean RMSE by €143.68 before rounding and narrowed the train–validation gap by €128.91. The standard deviation of validation RMSE rose from €59.69 to €127.61. These comparisons reuse the same three periods, so the improvement may be optimistic.

A final search on the development data selected `alpha = 182.572` for the saved fit.

### How the final amount is calculated

1. Predict spending in euros with Ridge. If the estimate is zero or negative, use a positive `spend_365d / 4` when available, otherwise use the training median.
2. When annual spend is positive, average the corrected estimate and `spend_365d / 4` with equal weights. Otherwise keep the corrected estimate.
3. Write the amount as `spend_next_90d` for each predicted returner. SHAP and LIME explain the underlying Ridge estimate before these adjustments.

Set `regression.rule.weight` to `0` for a local training run without averaging. The official model retains the policy saved with it.

To apply the same Ridge model to the historical V13 return decisions and keep the V44 spend file, run
`python predict_regression.py submissions/ATI_Group_05_Version13.csv --output submissions/Version13_spend.csv`.

Training writes its report and explanation figures under `results/regression/local/`. Set `regression.explain.ids` to select test purchases, or set `regression.explain.enabled` to `false` to skip the plots. The saved training sample also supports the app’s spend explanations.

## Client interface

The Streamlit app (`app.py`) shows the probability of buying again within 90 days, the decision
and a short explanation. As in `predict.py`, each prediction uses only that
purchase, `train.csv` and `clientes.csv`.

For a single purchase, **Spend if they return** shows the regression model's
estimate for the next 90 days. Batch summaries show the mean probability-weighted spend
per purchase (return probability × spend if the customer returns) and the number of distinct customers. Adding predictions for the
same customer could count the same spending twice when 90-day windows overlap.

### Run the app on macOS and Linux
```bash
venv/bin/python -m streamlit run app.py
```

### Run the app on Windows PowerShell
```powershell
.\venv\Scripts\python.exe -m streamlit run app.py
```

The default app address is `http://localhost:8501`. Stop it with `Ctrl+C` in the terminal.
`tests/check_client.py` checks that the app's predictions equal `predict.py`'s.

### Pages

**New purchase** shows the probability, the decision and the share of validation purchases with
a lower score. One customer can contribute several purchases to that comparison.
The customer and the date fill in the customer history. You can edit the purchase and history before pressing **Predict**.
Changing the customer or the date clears the previous result. Under **More details**, you can enter purchase cost, net sales and tax. With positive net sales, the app can calculate the tax rate from the tax amount.
The history editor checks the 30, 90, 180 and 365-day windows together. For
example, a purchase 20 days ago must appear in all four windows.

![New purchase page with a prediction and the segment map](docs/app_new_purchase.png)

**Batch file** scores every purchase independently. The campaign planner then
keeps one row per customer, using the latest date and the highest purchase ID
on that date. It ranks these customers by their return probability, lowest first,
and rounds the requested number up. For the supplied test file, 20% selects
42 of 206 distinct customers from 986 purchases. **Use test.csv** loads that file
without an upload. Selecting a row of the table opens that purchase with the same
cards and tabs as New purchase, and the same probability as the table.

![Batch file page scoring test.csv, with a selected purchase](docs/app_batch_file.png)

For each selected customer, the planner uses the non-return rate in the
corresponding validation score group. Adding these rates estimates the number
of non-returns over the 90 days following each selected purchase. With V44 the
20% example gives about 35 estimated non-returns. This assumes similar outcomes
for similar scores over time. The data cannot tell us how an incentive would
change those outcomes. The spend metric averages probability-weighted spend
across selected customers.

![Campaign planner at 20% of customers](docs/app_campaign_planner.png)

**Customers** describes the customers of `clientes.csv` by country, region, island
and first year, with filters. It compares them with what happened after their
`train.csv` purchases and with the predictions for `test.csv`, and lists the
customers at risk. Groups with fewer than 30 purchases are greyed out. The classifier
uses country, commercial region and the missing-island flag. Only the flag
enters the spend model.

![Customers page by country, region, island and first year](docs/app_customers.png)

**About the model** shows the saved run's validation scores and calibration. It also identifies inputs removed because they closely track another feature.
The chart compares predicted and observed return rates for groups of validation
purchases. The app checks both the run ID and file integrity. Restore the official folder
from one commit if they disagree. The optional `scripts/make_oof.py` helper
rebuilds only a local fixed-model CSV.

![About the model page with the validation scores](docs/app_about_model.png)

![Calibration chart of the validation probabilities](docs/app_calibration.png)

## Explaining the V44 classifier

These figures come from the official Random Forest run `20261218_151340`. With `explain.enabled` set to `true`, `python main.py` writes new figures to `results/classification/local/explain_<run>/`. The [final figures](results/classification/final/explain_20261218_151340/) are saved alongside the V44 report.

### What drives the model overall

**Permutation importance** is the drop in validation ROC AUC, with a model fitted on each period's earlier training rows and five shuffles per feature. **SHAP** is the mean absolute contribution over 300 test purchases, in probability units, with one-hot levels combined into their original feature.

![V44 permutation importance on validation periods and mean absolute SHAP on 300 test purchases](results/classification/final/explain_20261218_151340/rankings.png)

| Rank | Largest validation AUC drop | Mean drop ± SD | Largest mean absolute SHAP | Probability units |
|---|---|---:|---|---:|
| 1 | `peak_distance` | 0.0074 ± 0.0016 | `purchase_count_365d` | 0.0390 |
| 2 | `spend_365d` | 0.0073 ± 0.0031 | `prior_mean_gap_days` | 0.0345 |
| 3 | `purchase_count_365d` | 0.0056 ± 0.0015 | `spend_365d` | 0.0298 |

**Purchase history matters as a group.** Shuffling all five purchase counts together reduced ROC AUC by 0.0410, compared with 0.0056 for annual purchase count alone. Shuffling spending history together cost 0.0293 and shuffling recency features cost 0.0114. Related inputs can substitute for each other, so individual importance can understate how much the model relies on a group.

**Customer geography in V44.** Both new fields were in the model when these rankings were computed, and neither reaches the top three: `commercial_region` is 8th of the 36 inputs by permutation importance and `country_or_region` is 25th. The table below shows their individual importance alongside the existing island flag.

| Input | Mean validation AUC drop ± SD | Mean absolute SHAP |
|---|---:|---:|
| `commercial_region` | 0.0027 ± 0.0022 | 0.0116 |
| `country_or_region` | 0.0004 ± 0.0006 | 0.0009 |
| `island_missing` | 0.0010 ± 0.0007 | 0.0028 |

The joint feature comparison in notebook 04 §8.2 found a **0.00604** mean F1 gain when adding country and region to V13. It cannot attribute that gain to either field alone, so we also tested the country on its own.

**Removing the country.** We reran V44 without `country_or_region` and changed nothing else ([run `20261218_213144`](results/classification/ablation/run_20261218_213144.txt), same periods, seed and threshold rule). To reproduce it, delete `country_or_region` from `preprocessing.categorical_features` in `config.yaml` and run `python main.py` (without `--save-best`, so the official model is untouched). We decided beforehand that this run documents the feature and does not replace V44.

| Model | F1 per period | Mean F1 | Mean ROC AUC |
|---|---|---:|---:|
| V13 (no geography) | 0.740 · 0.763 · 0.791 | 0.76481 | 0.818 |
| V44 without `country_or_region` | 0.736 · 0.772 · 0.789 | 0.76553 | 0.820 |
| V44 | 0.745 · 0.774 · 0.794 | 0.77085 | 0.819 |

Without the country, F1 fell in all three periods, back to about the V13 level on average, yet ROC AUC rose slightly. ROC AUC does not depend on the threshold, and it shows that the three models rank purchases almost equally well (within 0.0016). Most of the F1 differences come from the threshold each period selects on its earlier splits: 0.37, 0.44 and 0.39 for V44, against 0.34, 0.35 and 0.41 without the country. So we read the geography gain as small and uncertain: F1 differences of about 0.005 are within what threshold selection alone can produce. V44 stays the submitted model, but its advantage over V13 should not be overstated.

![V44 SHAP contributions for individual test purchases, coloured by feature value](results/classification/final/explain_20261218_151340/shap_beeswarm.png)

Higher annual purchase counts, higher annual spending and shorter usual gaps generally push the score upward. The seasonal inputs capture different patterns. [Notebook 03](notebooks/03_eda.ipynb) explores monthly repeat rates. `peak_distance` measures proximity to one of three reference peaks. `alignment` measures how closely a purchase matches the timing of the customer's earlier purchases within that cycle. A customer who buys at roughly four-month intervals may have high alignment but still return outside the 90-day window.

### Two classifier test purchases

Both examples use the **0.44** deployment threshold. SHAP contributions are in probability units. LIME's R² is its local fit to the forest around each purchase, not Ridge's spending R².

![V44 explanation for purchase 10000418, classified as a return](results/classification/final/explain_20261218_151340/row_10000418.png)

**Purchase 10000418 · 88.9% probability · predicted return.** The customer’s usual gap of about 31 days contributed +0.057, ten purchases in the previous year contributed +0.055 and the past repeat rate contributed +0.048. LIME also identified those three inputs. Its local estimate was 0.757 with R² 0.34.

![V44 explanation for purchase 10002918, classified as no return](results/classification/final/explain_20261218_151340/row_10002918.png)

**Purchase 10002918 · 26.5% probability · predicted no return.** Cycle alignment contributed −0.046, a past repeat rate of 35% contributed −0.041 and a usual gap of about 139 days contributed −0.032. LIME estimated 0.379 with R² 0.27. For both examples, use the forest’s probability for the decision and treat LIME’s weights as approximate.

The app uses the training sample saved with the model for individual explanations. After training a local classifier, run `python scripts/lime_stability.py` to check how often the same features appear across random seeds.

### What the classifier means for the commercial team

Use the score to identify purchases worth reviewing. For example, a long usual gap may suggest testing a reminder before the next expected purchase. A low score alone cannot tell us whether a discount or reminder will bring the customer back. A controlled campaign with an untreated comparison group could measure that effect.

## Explaining the Ridge spend model

These figures explain the official Ridge (run `20261217_212515`). We rebuilt it with `python main_regression.py` and `regression.explain.enabled: true` ([run `20261218_203837`](results/regression/final/run_20261218_203837.txt)). The rebuild selected the same penalty (`alpha = 182.57`) and gives the same spend for all 683 predicted returners (largest difference €0.00), so it explains the submitted spend file. The [final figures](results/regression/final/explain_20261217_212515/) are saved alongside the Ridge report.

**What is explained.** SHAP and LIME explain the Ridge estimate, before the nonpositive fallback and the 50/50 annual rule. The rule half needs no explanation: when annual spend is positive, the delivered amount is the average of the Ridge estimate and `spend_365d / 4`. SHAP uses LinearExplainer, so the contributions add up exactly to each Ridge estimate. The reference, the average Ridge estimate over the training returners, is **€1,399.05**.

### What drives the spend estimate

**Permutation importance** is the increase in validation RMSE in euros, with a model fitted on each period's earlier returners and five shuffles per feature. **SHAP** is the mean absolute contribution over 300 test purchases.

![Ridge permutation importance on validation periods and mean absolute SHAP on 300 test purchases](results/regression/final/explain_20261217_212515/rankings.png)

| Rank | Largest validation RMSE increase | Mean increase ± SD | Largest mean absolute SHAP | EUR |
|---|---|---:|---|---:|
| 1 | `historical_pace` | €224.5 ± 87.8 | `spend_365d` | 399.4 |
| 2 | `spend_90d` | €186.0 ± 165.5 | `prior_total_spend` | 340.6 |
| 3 | `spend_365d` | €135.4 ± 89.0 | `historical_pace` | 330.4 |

**Past spending drives the amount.** Shuffling the four spending columns together (`prior_total_spend`, `spend_90d`, `spend_180d`, `spend_365d`) raised RMSE by **€753 ± 237**, far more than any single column. Purchase counts and recency barely matter here: shuffling them as groups changed RMSE by €2.6 ± 13.3 and €1.1 ± 2.1. They decide *whether* a customer returns, which is the classifier's job, not *how much* a returner spends.

**Shuffling and removing the spending features tell different stories.** Shuffling `historical_pace` raised validation RMSE the most (€224.5 ± 87.8), while `annual_sin` (€115.8 ± 142.2), `recent_excess` (€32.8 ± 75.7) and `annual_cos` (€9.1 ± 66.8) varied more across periods than their means. Refitting without each feature points the other way ([notebook 04 §10.3](notebooks/04_feature_engineering.ipynb)): removing the seasonal pair (+€50.66) or `recent_excess` (+€16.56) raised RMSE in all three periods, while removing `historical_pace` (+€19.76) raised it only in the first. Shuffling shows how much the fitted Ridge uses a column. Refitting shows what the other inputs cannot replace: `historical_pace` is built from `prior_total_spend` and the tenure, so the other spending columns can take over part of its role.

![Ridge SHAP contributions for individual test purchases, coloured by feature value](results/regression/final/explain_20261217_212515/shap_beeswarm.png)

**Directions.**

- Higher spending in the last year, last 90 days and over the customer's lifetime, a faster historical pace and a larger maximum purchase all raise the estimate.
- **Season.** `annual_sin` is annual spend times the sine of the purchase date, which is positive from January to June. Its contribution is negative for large positive values: after a January–June purchase, the estimate is lower for the same annual spend. In the cleaned training data, the next 90 days of a returner with positive annual spend came to a median 0.75 × a quarter of their annual spend after January–June purchases (1,317 purchases), against 1.07 × after July–December purchases (1,973) and 1.31 × after August–October purchases (950) ([notebook 04 §10.4](notebooks/04_feature_engineering.ipynb)).
- **Recent bursts fade.** A high `recent_excess` (spending more lately than the customer's usual basket implies) lowers the estimate: a strong quarter tends to be followed by a quieter one.
- **Holding past spend fixed**, more past purchases, a longer tenure and a larger current invoice (`Total a Pagar`) lower the estimate, while larger line discounts raise it. These inputs are strongly correlated with the spending columns, so each sign describes the effect with the others held fixed. Read them together, not one at a time.

### Two Ridge test purchases

Both purchases are predicted returners in the V44 file. The delivered amount averages the Ridge estimate with `spend_365d / 4`.

![Ridge explanation for purchase 10006588, a high spend estimate](results/regression/final/explain_20261217_212515/row_10006588.png)

**Purchase 10006588 · Ridge €5,405 · delivered €7,034.53.** The customer spent €34,656 in the previous year (+€1,747), has a historical pace of €5,421 per 90 days (+€1,027), received €1,663 of line discounts on this purchase (+€950) and spent €7,071 in the last 90 days (+€920). The purchase was made on 6 June, in the half of the year after which spending slows, so the seasonal term lowers the estimate (−€816). LIME picks the same spending inputs in the same directions (R² 0.49), but its local estimate (€3,150) is far from Ridge's, so its weights are approximate. The delivered amount is the average of €5,405.08 and €8,663.98 (a quarter of annual spend).

![Ridge explanation for purchase 10000035, a low spend estimate](results/regression/final/explain_20261217_212515/row_10000035.png)

**Purchase 10000035 · Ridge €248 · delivered €176.18.** The customer has 92 earlier purchases (−€287) but spent only €417 in the last year (−€280) and €58 in the last 90 days (−€190), with a historical pace of €330 per 90 days (−€255). Transport method 33 lowers it further (−€264). LIME's R² is 0.12, too low to use, so we rely on SHAP. The delivered amount is the average of €248.12 and €104.24.

### What Ridge means for the commercial team

- **The forecast follows the customer's spending rate.** Large recent and long-run spenders are the accounts to prioritise for retention and account management. The customer's location does not enter the spend model.
- **Plan for the season.** For the same annual spend, the 90 days after a January–June purchase are usually quieter, and the 90 days after an August–October purchase busier.
- **Don't extrapolate a strong quarter.** Spending above the usual basket tends to fall back.
- **Combine both models.** Probability of returning × spend if the customer returns gives the expected value of a customer, which the app's batch summaries use. As with the classifier, these are associations: they do not show what a campaign would change.

## Dataset

| File | Contents |
|---|---|
| [train.csv](data/train.csv) | 6,534 raw purchases. Removing 65 empty transaction rows leaves 6,469 for classification. Of these, 3,560 have a positive return label and known or verified spending. |
| [test.csv](data/test.csv) | 986 later purchases from 206 distinct customers. Neither target is supplied. |
| [clientes.csv](data/clientes.csv) | 1,143 customer profiles joined by `customer_id`. |
| [sample_submission.csv](data/sample_submission.csv) | Example Kaggle format with `ID` and `repeat_purchase_90d`. |
