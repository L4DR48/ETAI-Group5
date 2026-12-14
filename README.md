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

## Running the pipeline

With the environment active (see above), from the project's root
folder, on any OS:
```bash
python main.py
```

This loads `config.yaml`, loads and preprocesses the data, trains the model, and prints:
- **train accuracy and test accuracy, side by side.** Comparing the two is how you catch overfitting: if the model looks much better on the data it was trained on than on data it's never seen, it has memorised rather than learned something that generalises. 
- a classification report on the test set
- a false-positive-rate-by-race comparison between our model and
  COMPAS's own score

All of this is also saved to a timestamped file in `results/` (e.g.`results/run_20260916_143012.txt`), so it doesn't just scroll past in your terminal -- open it later, or change something in `config.yaml` (like the model type) and compare the new file to the last one.
`results/` is created automatically the first time you run the
pipeline, and isn't tracked in git (see `.gitignore`) since it's
generated output, not source.

You're free to improve on this structure or restructure it entirely -- what matters is that your project stays runnable end-to-end with a single command, and that each piece (data, preprocessing, model, evaluation) stays easy to find and change independently.

## Client interface

A small web app (`app.py`, built with Streamlit) for scoring a new purchase: it shows the
probability that the customer buys again in the next 90 days, the decision, the expected spend
(once the spend model is saved) and a short explanation. It needs `models/model.joblib`, so run
`python main.py` at least once first. Each purchase is scored using only that row, `train.csv`
and `clientes.csv`, the same way as `predict.py`.

### macOS / Linux
```bash
source venv/bin/activate
streamlit run app.py
```

### Windows -- PowerShell
```powershell
venv\Scripts\activate
streamlit run app.py
```

The app opens in your browser at `http://localhost:8501`. Stop it with `Ctrl+C` in the terminal.
`tests/check_client.py` checks that the app's predictions equal `predict.py`'s.

## Explaining the model (class 14)

[To be changed to newer final model, as well as content from docs\explain]

`src/explain.py` explains the final model; `main.py` runs it after the final refit when
`explain.enabled` is true in `config.yaml`. Every plot goes to `results/explain_<run>/`. The
summary images below are copied to `docs/explain/`, because `results/` is not shared.

- **Permutation importance**: the drop in ROC-AUC when one column is shuffled. It is measured
  on the validation rows of each time-based fold, by a copy of the pipeline fitted on that
  fold's training rows. We use ROC-AUC, not F1, because F1 depends on the decision threshold.
  Correlated columns are also shuffled together, as groups (`explain.groups`).
- **SHAP** (TreeExplainer, in probability units): how much each variable moves one purchase's
  probability away from the average purchase. The one-hot levels of a categorical column are
  added up into their variable.
- **LIME**: a small linear model fitted around one purchase. Its fidelity R² says how far to
  trust it.

The app (`app.py`) uses `shap_contributions` and `lime_rules` from the same file. Both measure
against `bundle["background"]`: 200 cleaned training rows that `main.py` saves with the model.

Results below are from run `20261213_213743`: tuned random forest, F1 0.762 ± 0.025 (nested CV),
threshold 0.36.

![Both global rankings](docs/explain/rankings.png)

**Top 3 features**

| | Permutation importance (drop in ROC-AUC) | mean \|SHAP\| (probability) |
|---|---|---|
| 1 | `purchase_count_365d` (0.011) | `prior_mean_gap_days` (0.038) |
| 2 | `prior_mean_gap_days` (0.007) | `purchase_count_365d` (0.036) |
| 3 | `past_repeat_rate` (0.007) | `spend_365d` (0.035) |

Two of the three features are the same: how often the customer bought in the last year, and
their usual gap between purchases. The third differs, but in the permutation importance
`past_repeat_rate` (0.0071) and `spend_365d` (0.0070) are tied well within their standard
deviations. So both methods point to the same four variables, and the order among them isn't
meaningful. The two methods also measure different things:
- SHAP measures how much a variable *moves* the probability.
- Permutation importance measures how much the model *needs* it to rank customers correctly.

When many columns carry the same information, permutation importance makes each of them look
less important, because the model falls back on the others. All five `purchase_count_*`
columns shuffled together cost 0.048 ROC-AUC, four times more than the best single one (0.011).
The same happens with the spend columns (0.030 as a group vs 0.007 for `spend_365d` alone).

The beeswarm (`results/explain_<run>/shap_beeswarm.png`) shows that the directions make
business sense:
- Many purchases, high spend and a high past repeat rate raise the probability.
- A long usual gap between purchases and a long time since the last purchase lower it.

A line discount (`Total Desc_ Linha` > 0) also raises it, which is worth checking with the
business.

**Two purchases explained**

![High probability](docs/explain/row_10002840.png)

*Purchase 10002840: probability 0.90 (the average purchase is 0.51).* The customer bought 14
times in the last year (+0.085), spent about 41,700 EUR in that year (+0.050), usually buys
every 41 days (+0.050) and came back after 84% of their past purchases (+0.046). LIME picks the
same variables in the same direction (`purchase_count_365d > 7`: +0.092,
`past_repeat_rate > 0.74`: +0.064, ...). Its fidelity R² is 0.42, so its linear model is a
reasonable description of the forest around this purchase.

![Low probability](docs/explain/row_10006256.png)

*Purchase 10006256: probability 0.21.* The customer came back after only 34% of their past
purchases (−0.054), usually waits about 126 days between purchases (−0.049), got no line
discount (−0.037) and bought only 3 times in the last year (−0.022). LIME agrees on the variables
and directions (`prior_mean_gap_days > 104`: −0.070, `past_repeat_rate <= 0.46`: −0.058). But its
fidelity R² is 0.28, below the 0.3 rule of thumb, so here LIME is only a rough sketch: we rely on
SHAP, whose contributions add up exactly to the probability.

## Dataset

See `data/README.md`.