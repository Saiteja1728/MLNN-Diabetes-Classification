# Diabetes prediction: cleaning, EDA and Random Forest vs XGBoost

One script, `claude_version.py`, takes the raw messy diabetes workbook and does everything:

1. **Cleans** the data (units inside numbers, decimal commas, `?` / `N/A` / `-999` missing markers, impossible zeros and outliers turned into missing values, 12 spellings of the target mapped to 0/1, duplicate rows removed).
2. **Explores** it with six labelled plots (class balance, missing values, distributions by class, boxplots, correlation heatmap, pairplot). Each plot is followed by a one-line explanation printed in the console.
3. **Trains** a Random Forest and an XGBoost classifier in leak-free pipelines and compares a stratified **70/30** split with a stratified **80/20** split.
4. **Evaluates** both models: confusion matrices, ROC curves, log-loss per boosting round / per number of trees (training vs validation), feature importance, and a repeated-split robustness check.

## Why F2 is the tuning metric

Missing a diabetic patient (false negative) is worse than a false alarm (false positive). Both models are tuned with 5-fold stratified cross-validation on **F2**, which weights recall twice as much as precision. Plain recall is not used alone because a model that predicts "diabetes" for everyone would score a perfect 1.0.

## How data leakage is prevented

- Cleaning works row by row and learns no statistics. Duplicates are removed **before** the split, so no copy of a test row can sit in the training set.
- The data is split first; the test set is used once, for the final scores.
- Median imputation and SMOTE (the class-imbalance fix) sit **inside** an `imblearn` Pipeline, so they are fitted on training data only. SMOTE is skipped at prediction time and, inside cross-validation, touches only the training folds.
- Hyper-parameters are tuned with cross-validation on the training set only.
- The log-loss curves use a validation set held out from the *training* data, never the test set.
- Missing values are deliberately **left as NaN** by the cleaning step and imputed inside the pipeline.

## Project layout

```
claude_version.py                 <- the whole pipeline
requirements.txt                  <- pinned library versions
README.md
MLNN_assignment_data_2026A.xlsx   <- put the raw data file here (or pass its path)

figures/                          <- created when you run it
    01_class_balance.png ... 06_pairplot_top_features.png      (EDA)
    07_metric_comparison.png, 08_confusion_matrices.png,
    09_roc_curves.png, 10_loss_curves.png,
    11_feature_importance.png, 12_repeated_splits.png          (models)
results/                          <- created when you run it
    diabetes_clean.csv, results_table.csv,
    repeated_splits_results.csv, repeated_splits_summary.csv
```

## 1. Set up (once, for every route below)

You need **Python 3.10 or newer** (tested with 3.13). Open a terminal in the project folder.

**macOS / Linux**

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

**Windows (PowerShell)**

```powershell
py -m venv .venv
.venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

> If PowerShell blocks the activate script, run
> `Set-ExecutionPolicy -Scope Process -ExecutionPolicy Bypass` once in that window, then activate again.
> On Windows Command Prompt use `.venv\Scripts\activate.bat` instead.

## 2. Run it in the terminal

With the virtual environment active and the `.xlsx` file in the same folder:

```bash
python claude_version.py MLNN_assignment_data_2026A.xlsx
```

(Use `python3` instead of `python` on macOS/Linux if `python` is not found.)

Options:

| Option | Meaning | Default |
|---|---|---|
| first argument | path to the raw `.xlsx` file | `MLNN_assignment_data_2026A.xlsx` |
| `--figures DIR` | folder for the PNG plots | `figures` |
| `--results DIR` | folder for the CSV tables | `results` |
| `--repeats N` | extra random splits for the robustness check (`0` = skip) | `5` |

**Run time:** about 1.5 minutes with `--repeats 0`, and about 8 minutes with the default `--repeats 5` (on 2 CPU cores). For a quick first run:

```bash
python claude_version.py MLNN_assignment_data_2026A.xlsx --repeats 0
```

## 3. Run it in VS Code

1. Install [VS Code](https://code.visualstudio.com/) and its **Python** extension (publisher: Microsoft).
2. **File > Open Folder...** and choose the project folder.
3. Create the environment from VS Code's built-in terminal (**Terminal > New Terminal**) using the commands in step 1. Accept the prompt "We noticed a new environment..." if it appears.
4. Press `Ctrl+Shift+P` (`Cmd+Shift+P` on macOS), run **Python: Select Interpreter**, and pick the one inside `.venv`.
5. Run it, either way:
   - In the integrated terminal: `python claude_version.py MLNN_assignment_data_2026A.xlsx`
   - Or open `claude_version.py` and click the **Run** (triangle) button. This runs it with the default data file name, so keep the `.xlsx` in the project folder with that exact name. To pass options, use the terminal.
6. Open the `figures/` folder in the Explorer sidebar and click any PNG to view it.

## 4. Run it in Jupyter Notebook / JupyterLab

`requirements.txt` already includes `jupyterlab` and `ipykernel`.

1. With the virtual environment active, register it as a kernel and start Jupyter from the project folder:

   ```bash
   python -m ipykernel install --user --name diabetes-env --display-name "Python (diabetes)"
   jupyter lab
   ```

   (Prefer VS Code? Open a new `.ipynb` there and choose the `.venv` kernel instead.)
2. Create a notebook, select the **Python (diabetes)** kernel, and put this in the first cell:

   ```python
   %run claude_version.py MLNN_assignment_data_2026A.xlsx --repeats 0
   ```

   Or call it as a function, which lets you change settings in Python:

   ```python
   import claude_version
   claude_version.main(["MLNN_assignment_data_2026A.xlsx", "--repeats", "0"])
   ```
3. Show the saved plots inside the notebook:

   ```python
   from IPython.display import Image, display
   import glob
   for path in sorted(glob.glob("figures/*.png")):
       print(path)
       display(Image(path))
   ```
4. Look at the results table:

   ```python
   import pandas as pd
   pd.read_csv("results/results_table.csv")
   ```

The notebook's working directory must be the project folder, otherwise give the full path to the `.xlsx` file.

## Adjusting the analysis

Everything you might want to change is near the top of each section in `claude_version.py`:

- `PLAUSIBLE_RANGE`: the limits beyond which a value becomes missing (for example age outside 18-100, blood pressure outside 40-130).
- `ZERO_MEANS_MISSING`: the columns where `0` is treated as "not measured".
- `SPLITS`: the train/test splits to compare.
- `MODELS`: the hyper-parameter grids that cross-validation searches.
- `F2_SCORER`: the tuning metric (change `beta` to weight recall more or less).

## Troubleshooting

- **`FileNotFoundError` for the .xlsx file:** run the command from the folder that contains it, or pass the full path.
- **`ModuleNotFoundError`:** the virtual environment is not active, or `pip install -r requirements.txt` did not finish.
- **XGBoost error mentioning `libomp` on macOS:** run `brew install libomp`, then try again.
- **Results differ slightly from someone else's:** check the library versions with `pip list`. The random seed is fixed (`SEED = 42`), so the same versions give the same numbers.
