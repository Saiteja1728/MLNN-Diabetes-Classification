"""
claude_version.py
=================
End-to-end pipeline for the MLNN diabetes dataset, in ONE file:

  1. CLEAN   - fix units inside numbers, decimal commas, quotes, '?'/'N/A'/-999
               style missing markers, impossible zeros and outliers (-> NaN),
               the 12 spellings of the target (-> 0/1) and duplicate rows.
  2. EDA     - six labelled plots, each followed by a one-line explanation.
  3. MODEL   - Random Forest and XGBoost inside leak-free pipelines
               (median imputation -> SMOTE -> classifier), compared on a
               stratified 70/30 and a stratified 80/20 split.
  4. EVALUATE- confusion matrices, ROC curves, log-loss curves (per boosting
               round / per number of trees, training vs validation), feature
               importance, and a repeated-split robustness check.

TUNING METRIC: F2 (F-beta, beta = 2). Missing a diabetic patient is worse than
a false alarm, so recall counts twice as much as precision. Plain recall is not
used alone because predicting "diabetes" for everyone would score a perfect 1.0.

LEAKAGE PREVENTION
  * Cleaning is row-by-row (it learns no statistics) and duplicates are removed
    BEFORE the split, so no copy of a test row can be in the training set.
  * The data is split first; the test set is used once, for the final scores.
  * Imputation and SMOTE live inside an imblearn Pipeline, so they are fitted on
    training data only (SMOTE is skipped at prediction time and, inside
    cross-validation, only touches the training folds).
  * Hyper-parameters are tuned with stratified 5-fold CV on the training set.
  * The loss curves use a validation set carved out of the TRAINING data.

Usage (terminal):
    python claude_version.py MLNN_assignment_data_2026A.xlsx
    python claude_version.py MLNN_assignment_data_2026A.xlsx --repeats 0   # quick run
Jupyter:
    %run claude_version.py MLNN_assignment_data_2026A.xlsx --repeats 0
Outputs: figures/*.png, results/*.csv, results/diabetes_clean.csv
"""

import argparse
import os
import re
import sys
import warnings

import matplotlib
matplotlib.use("Agg")              # draw straight to files; no display window needed
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from imblearn.over_sampling import SMOTE
from imblearn.pipeline import Pipeline          # imblearn's Pipeline allows resampling steps
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.metrics import (accuracy_score, balanced_accuracy_score,
                             confusion_matrix, f1_score, fbeta_score, log_loss,
                             make_scorer, precision_score, recall_score,
                             roc_auc_score, roc_curve)
from sklearn.model_selection import GridSearchCV, StratifiedKFold, train_test_split
from xgboost import XGBClassifier

warnings.filterwarnings("ignore")

SEED = 42                                   # makes every result reproducible
SPLITS = {"70/30": 0.30, "80/20": 0.20}     # name -> test-set fraction
CLASS_NAMES = ["No diabetes (0)", "Diabetes (1)"]
MODEL_COLOURS = {"Random Forest": "#2A9D8F", "XGBoost": "#E76F51"}
F2_SCORER = make_scorer(fbeta_score, beta=2)    # tuning metric: F2 on the diabetes class


# --------------------------------------------------------------------------
# SETTINGS - edit these if you disagree with a threshold
# --------------------------------------------------------------------------

# Step 2: old (messy) header  ->  new (clean) header.
# Keys are compared after stripping spaces, so ' Age ' matches 'Age'.
COLUMN_NAMES = {
    "Pregnancies": "pregnancies",
    "glucose_level (mg/dL)": "glucose",
    "Blood Pressure": "blood_pressure",
    "SKIN_THICKNESS": "skin_thickness",
    "Insulin (mu U/ml)": "insulin",
    "BMI": "bmi",
    "Diabetes_Pedigree_Func": "diabetes_pedigree",
    "Age": "age",
    "Outcome / Target": "outcome",
}

# Step 4: text that really means "no value" (compared in lower case).
# 'zero' (found in the insulin column) is a word standing in for "not measured".
MISSING_TEXT = {"?", "n/a", "na", "none", "null", "missing", "zero", ""}

# Step 4: numeric codes that mean "no value".
MISSING_NUMBERS = {-999}

# Step 5a: for these columns a value of 0 is physically impossible
# (a living person cannot have 0 glucose, 0 blood pressure, 0 BMI ...).
# 'pregnancies' is NOT listed because 0 pregnancies is perfectly valid.
ZERO_MEANS_MISSING = ["glucose", "blood_pressure", "skin_thickness", "insulin", "bmi"]

# Step 5b: plausible (min, max) for each column, inclusive.
# Anything outside becomes NaN. These are deliberately generous so only
# clearly wrong values are removed.
PLAUSIBLE_RANGE = {
    "pregnancies": (0, 20),
    "glucose": (40, 300),           # mg/dL
    "blood_pressure": (40, 130),    # diastolic, mmHg (removes 24, 30, 30, 38)
    "skin_thickness": (5, 70),      # mm (removes the 99 outlier)
    "insulin": (1, 800),            # mu U/ml (removes 846)
    "bmi": (10, 70),                # kg/m2
    "diabetes_pedigree": (0.0, 3.0),
    "age": (18, 100),               # removes 500 and -25
}

# Step 6: every spelling of the target, in lower case, mapped to 0 or 1.
TARGET_MAP = {
    "0": 0, "false": 0, "negative": 0, "neg": 0, "no": 0,
    "1": 1, "true": 1, "positive": 1, "pos": 1, "yes": 1,
}

# Regex used in step 3: an optional minus sign, digits, and an optional decimal
# part that uses either '.' or ','. Anything after the number (a unit such as
# 'mg/dL', 'mmHg' or 'kg/m2') is ignored.
NUMBER_PATTERN = re.compile(r"^\s*(-?\d+(?:[.,]\d+)?)\s*[A-Za-z/%0-9]*\s*$")


# --------------------------------------------------------------------------
# HELPER FUNCTIONS
# --------------------------------------------------------------------------

def to_number(value):
    """Convert one messy cell to a float, or NaN if it is a missing marker.

    Examples:
        72            -> 72.0
        '115 mg/dL'   -> 115.0   (unit removed)
        '24,2'        -> 24.2    (decimal comma fixed)
        '"0.627"'     -> 0.627   (quotes removed)
        '? '          -> NaN     (missing marker)
        '-999'        -> NaN     (missing code)
    """
    # Already a real number: keep it (but catch the -999 code).
    if isinstance(value, (int, float, np.integer, np.floating)):
        if pd.isna(value) or value in MISSING_NUMBERS:
            return np.nan
        return float(value)

    # Empty cell.
    if value is None:
        return np.nan

    # Text: remove spaces and any surrounding quote marks.
    text = str(value).strip().strip('"').strip("'").strip()

    # Text that means "missing".
    if text.lower() in MISSING_TEXT:
        return np.nan

    # Text that looks like a number, optionally followed by a unit.
    match = NUMBER_PATTERN.match(text)
    if match:
        number = float(match.group(1).replace(",", "."))  # ',' -> '.'
        return np.nan if number in MISSING_NUMBERS else number

    # Anything we cannot understand becomes NaN (reported later).
    return np.nan


def to_target(value):
    """Map any spelling of the outcome to 0 or 1 (NaN if unknown)."""
    text = str(value).strip().lower()
    return TARGET_MAP.get(text, np.nan)


# --------------------------------------------------------------------------
# MAIN CLEANING PIPELINE
# --------------------------------------------------------------------------

def clean(path):
    report = []  # lines of text printed at the end

    # ---- Step 1: load the sheet -----------------------------------------
    # The header is on row 2 (row 1 is empty), so read without a header,
    # drop completely empty rows, then use the first remaining row as header.
    # keep_default_na=False stops pandas from silently turning 'N/A', 'null',
    # 'None' ... into NaN, so that OUR code (MISSING_TEXT) handles them and
    # the report below counts them correctly.
    raw = pd.read_excel(path, header=None, keep_default_na=False)
    raw = raw.replace("", np.nan)      # genuinely empty cells -> NaN
    raw = raw.dropna(how="all").reset_index(drop=True)
    raw.columns = raw.iloc[0]          # first non-empty row = header
    df = raw.iloc[1:].reset_index(drop=True)
    report.append(f"Rows loaded: {len(df)}")

    # ---- Step 2: clean the column names ---------------------------------
    # Strip stray spaces first, then rename to short consistent names.
    df.columns = [str(c).strip() for c in df.columns]
    df = df.rename(columns=COLUMN_NAMES)
    feature_cols = [c for c in df.columns if c != "outcome"]

    # ---- Step 3 + 4: convert text to numbers, missing markers -> NaN -----
    for col in feature_cols:
        before_missing = df[col].isna().sum()
        # Count cells that were text (not already numbers) to report fixes.
        was_text = df[col].map(lambda v: isinstance(v, str)).sum()
        df[col] = df[col].map(to_number)
        report.append(
            f"[{col}] text cells converted/handled: {was_text}; "
            f"NaN before: {before_missing}, after: {df[col].isna().sum()}"
        )

    # ---- Step 5a: impossible zeros -> NaN --------------------------------
    for col in ZERO_MEANS_MISSING:
        zeros = (df[col] == 0)
        report.append(f"[{col}] impossible zeros set to NaN: {int(zeros.sum())}")
        df.loc[zeros, col] = np.nan

    # ---- Step 5b: out-of-range values (outliers) -> NaN ------------------
    for col, (low, high) in PLAUSIBLE_RANGE.items():
        bad = df[col].notna() & ((df[col] < low) | (df[col] > high))
        if bad.any():
            # Show the offending values so you can check them.
            report.append(
                f"[{col}] outside {low}-{high} set to NaN: {int(bad.sum())} "
                f"(values: {sorted(df.loc[bad, col].tolist())})"
            )
        df.loc[bad, col] = np.nan

    # ---- Step 6: standardise the target ----------------------------------
    unmapped = df["outcome"].map(to_target).isna()
    if unmapped.any():
        report.append(f"[outcome] unrecognised labels: "
                      f"{df.loc[unmapped, 'outcome'].unique().tolist()}")
    df["outcome"] = df["outcome"].map(to_target).astype("Int64")  # nullable int
    report.append(f"[outcome] class counts (before de-dup): "
                  f"{df['outcome'].value_counts().to_dict()}")

    # ---- Step 7: remove duplicate rows -----------------------------------
    # Done AFTER cleaning, so rows that only differed by formatting
    # (e.g. '0,37' vs 0.37) are correctly recognised as the same record.
    n_before = len(df)
    df = df.drop_duplicates(keep="first").reset_index(drop=True)
    report.append(f"Duplicate rows removed: {n_before - len(df)} "
                  f"(rows left: {len(df)})")

    # ---- Final summary ---------------------------------------------------
    report.append("\nMissing values per column (to be imputed in the pipeline):")
    report.append(df.isna().sum().to_string())
    report.append(f"\nFinal class counts: {df['outcome'].value_counts().to_dict()}")

    return df, report



# --------------------------------------------------------------------------
# EXPLORATORY DATA ANALYSIS (EDA)
# --------------------------------------------------------------------------

# One colour per class, used in every plot so the legend is consistent.
CLASS_COLOURS = {"No diabetes (0)": "#4C78A8", "Diabetes (1)": "#E45756"}


def caption(text):
    """Print the one-line explanation that follows each plot."""
    print(f"   -> {text}\n")


def save(fig, out_dir, name, rect=(0, 0, 1, 1)):
    """Tidy the layout, save the figure as a PNG and close it.
    'rect' reserves space (left, bottom, right, top) for a figure-level legend/title."""
    fig.tight_layout(rect=rect)
    fig.savefig(os.path.join(out_dir, name), dpi=150)
    plt.close(fig)
    print(f"[plot] {name}")


def run_eda(df, out_dir):
    """Create all EDA plots from the CLEANED dataframe."""
    os.makedirs(out_dir, exist_ok=True)
    sns.set_theme(style="whitegrid")

    features = [c for c in df.columns if c != "outcome"]

    # Add a readable text label for the target, used for legends/hue.
    plot_df = df.copy()
    plot_df["Class"] = plot_df["outcome"].map({0: "No diabetes (0)", 1: "Diabetes (1)"})

    # ---- Plot 1: class balance -----------------------------------------
    fig, ax = plt.subplots(figsize=(5.5, 4))
    counts = plot_df["Class"].value_counts().reindex(list(CLASS_COLOURS))
    bars = ax.bar(counts.index, counts.values,
                  color=[CLASS_COLOURS[c] for c in counts.index])
    for bar, n in zip(bars, counts.values):          # label bars: count (%)
        ax.text(bar.get_x() + bar.get_width() / 2, n + 5,
                f"{n} ({n / counts.sum():.1%})", ha="center")
    ax.set_title("Class balance of the target (Outcome)")
    ax.set_xlabel("Outcome class")
    ax.set_ylabel("Number of patients")
    ax.set_ylim(0, counts.max() * 1.15)
    save(fig, out_dir, "01_class_balance.png")
    ratio = counts.iloc[0] / counts.iloc[1]
    caption(f"Shows how many patients are in each class: {ratio:.1f} negatives per "
            f"positive, so the data is imbalanced (use stratified splits and "
            f"check recall/F1, not just accuracy).")

    # ---- Plot 2: missing values ----------------------------------------
    fig, ax = plt.subplots(figsize=(7, 4.5))
    miss_pct = (df[features].isna().mean() * 100).sort_values()
    ax.barh(miss_pct.index, miss_pct.values, color="#F58518")
    for i, v in enumerate(miss_pct.values):          # label each bar with %
        ax.text(v + 0.8, i, f"{v:.1f}%", va="center")
    ax.set_title("Missing values per feature (after cleaning)")
    ax.set_xlabel("Missing values (% of rows)")
    ax.set_ylabel("Feature")
    ax.set_xlim(0, max(miss_pct.max() * 1.15, 5))
    save(fig, out_dir, "02_missing_values.png")
    worst = miss_pct.index[-1]
    caption(f"Shows the share of NaNs in each feature; '{worst}' is worst at "
            f"{miss_pct.iloc[-1]:.0f}%, so the choice of imputer matters most there.")

    # ---- Plot 3: feature distributions split by class -------------------
    # One histogram + density curve per feature, coloured by class.
    # The legend appears once, in the figure, because every panel has the same classes.
    fig, axes = plt.subplots(2, 4, figsize=(16, 7))
    for ax, col in zip(axes.ravel(), features):
        sns.histplot(data=plot_df, x=col, hue="Class", hue_order=list(CLASS_COLOURS),
                     palette=CLASS_COLOURS, kde=True, stat="density",
                     common_norm=False, element="step", alpha=0.35, ax=ax,
                     legend=False)                   # NaNs are ignored automatically
        ax.set_title(col)
        ax.set_xlabel(col)
        ax.set_ylabel("Density")
    handles = [plt.Rectangle((0, 0), 1, 1, color=c, alpha=0.6) for c in CLASS_COLOURS.values()]
    fig.legend(handles, list(CLASS_COLOURS), title="Outcome", loc="lower center", ncol=2)
    fig.suptitle("Feature distributions by class (density, missing values excluded)",
                 fontsize=14)
    save(fig, out_dir, "03_distributions_by_class.png", rect=(0, 0.08, 1, 0.96))
    # Rank features by |correlation with outcome| to name the most separated ones.
    sep = df.corr(numeric_only=True)["outcome"].drop("outcome").abs().sort_values(ascending=False)
    caption(f"Shows each feature's distribution for the two classes; the more the blue "
            f"and red curves are shifted apart ({sep.index[0]} and {sep.index[1]} most), "
            f"the more useful that feature is for telling the classes apart.")

    # ---- Plot 4: boxplots by class ---------------------------------------
    fig, axes = plt.subplots(2, 4, figsize=(16, 7))
    for ax, col in zip(axes.ravel(), features):
        sns.boxplot(data=plot_df, x="Class", y=col, order=list(CLASS_COLOURS),
                    hue="Class", hue_order=list(CLASS_COLOURS),
                    palette=CLASS_COLOURS, legend=False, ax=ax,
                    flierprops={"marker": "o", "markersize": 3, "alpha": 0.5})
        ax.set_title(col)
        ax.set_xlabel("Outcome class")
        ax.set_ylabel(col)
        ax.tick_params(axis="x", labelrotation=15)
    handles = [plt.Rectangle((0, 0), 1, 1, color=c) for c in CLASS_COLOURS.values()]
    fig.legend(handles, list(CLASS_COLOURS), title="Outcome", loc="lower center", ncol=2)
    fig.suptitle("Boxplots of each feature by class (dots = outliers)",
                 fontsize=14)
    save(fig, out_dir, "04_boxplots_by_class.png", rect=(0, 0.08, 1, 0.96))
    caption("Shows each feature's median, spread (box = middle 50%) and outliers "
            "(dots) per class; higher medians for the diabetes class mean the feature "
            "rises with risk, and remaining dots flag values worth a second look.")

    # ---- Plot 5: correlation heatmap ------------------------------------
    # Correlation is computed on pairs of non-missing values, and the target
    # is included so you can see which features relate to it.
    corr = df.corr(numeric_only=True)
    fig, ax = plt.subplots(figsize=(8.5, 7))
    mask = np.triu(np.ones_like(corr, dtype=bool), k=1)   # hide the duplicate upper half
    sns.heatmap(corr, mask=mask, annot=True, fmt=".2f", cmap="coolwarm",
                vmin=-1, vmax=1, square=True, linewidths=0.5,
                cbar_kws={"label": "Pearson correlation"}, ax=ax)
    ax.set_title("Correlation heatmap (features and outcome)")
    ax.set_xlabel("Variable")
    ax.set_ylabel("Variable")
    save(fig, out_dir, "05_correlation_heatmap.png")
    target_corr = corr["outcome"].drop("outcome").sort_values(ascending=False)
    top = target_corr.index[0]
    # Strongest feature-feature pair (ignore the diagonal and the outcome row/column).
    fc = df[features].corr().where(~np.eye(len(features), dtype=bool)).abs()
    pair = fc.stack().idxmax()
    caption(f"Shows how strongly each pair of variables moves together (-1 to +1); "
            f"'{top}' has the strongest link to the outcome (r = {target_corr.iloc[0]:.2f}) "
            f"and the most correlated feature pair is {pair[0]}/{pair[1]} "
            f"(r = {fc.stack().max():.2f}).")

    # ---- Plot 6: pairwise scatter of the strongest features ---------------
    # (extra: only the 4 features most correlated with the outcome, to stay readable)
    top4 = target_corr.abs().sort_values(ascending=False).index[:4].tolist()
    grid = sns.pairplot(plot_df[top4 + ["Class"]], hue="Class",
                        hue_order=list(CLASS_COLOURS), palette=CLASS_COLOURS,
                        corner=True, plot_kws={"alpha": 0.5, "s": 18},
                        diag_kind="kde")
    grid.figure.suptitle("Pairwise relationships of the 4 features most linked to the outcome",
                         y=1.02)
    grid.legend.set_title("Outcome")
    grid.figure.savefig(os.path.join(out_dir, "06_pairplot_top_features.png"),
                        dpi=130, bbox_inches="tight")
    plt.close(grid.figure)
    print("[plot] 06_pairplot_top_features.png")
    caption(f"Shows scatter plots of {', '.join(top4)} against each other, coloured by "
            f"class; clusters of one colour indicate combinations that separate the classes.")


# --------------------------------------------------------------------------
# MODELLING: MODELS AND THEIR HYPER-PARAMETER GRIDS
# --------------------------------------------------------------------------

def build_pipeline(classifier):
    """imputer -> SMOTE -> classifier, all fitted on training data only."""
    return Pipeline([
        # Fill NaNs with the training-set median. add_indicator=True also adds
        # a 0/1 "was missing" column per feature, since insulin is missing in
        # ~54% of rows and being missing may itself carry information.
        ("impute", SimpleImputer(strategy="median", add_indicator=True)),
        # Balance the classes with synthetic minority (diabetes) rows.
        ("smote", SMOTE(random_state=SEED)),
        ("model", classifier),
    ])


# Fixed (not tuned) settings, kept separate so the diagnostics can re-create the models.
RF_FIXED = dict(random_state=SEED, n_jobs=2)
XGB_FIXED = dict(random_state=SEED, eval_metric="logloss", n_jobs=2,
                 subsample=0.8, colsample_bytree=0.8)

# 'model__' prefix = "this parameter belongs to the pipeline step named 'model'".
MODELS = {
    "Random Forest": (
        lambda: RandomForestClassifier(**RF_FIXED),
        {
            "model__n_estimators": [200, 400],
            "model__max_depth": [None, 6, 10],
            "model__min_samples_leaf": [1, 3],
        },
    ),
    "XGBoost": (
        lambda: XGBClassifier(**XGB_FIXED),
        {
            "model__n_estimators": [200, 400],
            "model__max_depth": [3, 5],
            "model__learning_rate": [0.05, 0.1],
        },
    ),
}


# --------------------------------------------------------------------------
# MODELLING: TUNE (CV on training data) + EVALUATE (once, on the test data)
# --------------------------------------------------------------------------

def run_one(model_name, split_name, X_train, X_test, y_train, y_test, seed=SEED):
    make_classifier, grid = MODELS[model_name]

    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=seed)
    # Two metrics are recorded in CV; refit="F2" means the best model is chosen
    # by F2 and then re-trained on the whole training set.
    search = GridSearchCV(build_pipeline(make_classifier()), grid,
                          scoring={"F2": F2_SCORER, "Recall": "recall"},
                          refit="F2", cv=cv, n_jobs=1)
    search.fit(X_train, y_train)            # tuning + refit: training data only
    best = search.best_estimator_

    # The test set is used here, once, to measure real performance.
    y_pred = best.predict(X_test)
    y_prob = best.predict_proba(X_test)[:, 1]
    i = search.best_index_

    row = {
        "Split": split_name, "Model": model_name,
        "Train rows": len(y_train), "Test rows": len(y_test),
        "CV F2 (train)": search.cv_results_["mean_test_F2"][i],
        "CV recall (train)": search.cv_results_["mean_test_Recall"][i],
        "Accuracy": accuracy_score(y_test, y_pred),
        "Balanced acc.": balanced_accuracy_score(y_test, y_pred),
        "Precision": precision_score(y_test, y_pred),
        "Recall": recall_score(y_test, y_pred),
        "F1": f1_score(y_test, y_pred),
        "F2": fbeta_score(y_test, y_pred, beta=2),
        "ROC-AUC": roc_auc_score(y_test, y_prob),
        "Missed patients (FN)": int(((y_test == 1) & (y_pred == 0)).sum()),
        "False alarms (FP)": int(((y_test == 0) & (y_pred == 1)).sum()),
        "Best params": {k.replace("model__", ""): v for k, v in search.best_params_.items()},
    }
    return row, (y_test, y_pred, y_prob), best


# --------------------------------------------------------------------------
# MODELLING: LOSS CURVES (log-loss per boosting round / per number of trees)
# --------------------------------------------------------------------------

def loss_curves(model_name, best_params, X_train, y_train):
    """Return (train_loss, validation_loss) arrays for the tuned model.

    A validation set is held out from the TRAINING data (never the test set):
      1. split training data into 'fit' (80%) and 'validation' (20%), stratified
      2. fit imputer + SMOTE on 'fit' only; apply the imputer to 'validation'
      3. train the model on the resampled 'fit' data using the tuned parameters
      4. record log-loss after every boosting round (XGBoost) or after every
         additional tree (Random Forest)
    The 'training' curve is computed on the ORIGINAL (un-resampled) fit data, so
    both curves are measured on real class proportions and can be compared.
    """
    X_fit, X_val, y_fit, y_val = train_test_split(
        X_train, y_train, test_size=0.20, stratify=y_train, random_state=SEED)

    imputer = SimpleImputer(strategy="median", add_indicator=True).fit(X_fit)
    Xf, Xv = imputer.transform(X_fit), imputer.transform(X_val)
    Xr, yr = SMOTE(random_state=SEED).fit_resample(Xf, y_fit)

    if model_name == "XGBoost":
        clf = XGBClassifier(**XGB_FIXED, **best_params)
        # eval_set lists the data on which log-loss is recorded after each round.
        clf.fit(Xr, yr, eval_set=[(Xf, y_fit), (Xv, y_val)], verbose=False)
        hist = clf.evals_result()
        return np.array(hist["validation_0"]["logloss"]), np.array(hist["validation_1"]["logloss"])

    # Random Forest: average the predictions of the first k trees, for k = 1..N.
    clf = RandomForestClassifier(**RF_FIXED, **best_params).fit(Xr, yr)

    def staged(X):
        X32 = X.astype(np.float32)
        total, out = np.zeros(len(X)), []
        for k, tree in enumerate(clf.estimators_, start=1):
            total += tree.predict_proba(X32)[:, 1]
            p = np.clip(total / k, 1e-15, 1 - 1e-15)       # avoid log(0)
            out.append(log_loss(y_fit if X is Xf else y_val, p, labels=[0, 1]))
        return np.array(out)

    return staged(Xf), staged(Xv)


# --------------------------------------------------------------------------
# MODELLING: PLOTS
# --------------------------------------------------------------------------

def savefig(fig, out_dir, name):
    fig.tight_layout()
    fig.savefig(os.path.join(out_dir, name), dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"[plot] {name}")


def plot_confusion(store, out_dir):
    """Confusion matrices: rows = splits, columns = models. Cells show the
    count and the % of that true class (so recall is the bottom-right %)."""
    fig, axes = plt.subplots(len(SPLITS), 2, figsize=(10, 8.5))
    for r, split in enumerate(SPLITS):
        for c, model in enumerate(MODELS):
            y_test, y_pred, _ = store[(model, split)]
            cm = confusion_matrix(y_test, y_pred)
            pct = cm / cm.sum(axis=1, keepdims=True)
            labels = np.array([[f"{cm[i, j]}\n({pct[i, j]:.0%})" for j in range(2)]
                               for i in range(2)])
            sns.heatmap(cm, annot=labels, fmt="", cmap="Blues", cbar=False,
                        ax=axes[r, c], xticklabels=CLASS_NAMES, yticklabels=CLASS_NAMES)
            axes[r, c].set_title(f"{model} - {split} split")
            axes[r, c].set_xlabel("Predicted class")
            axes[r, c].set_ylabel("True class")
    fig.suptitle("Confusion matrices on the test sets (count and % of true class)", fontsize=13)
    savefig(fig, out_dir, "08_confusion_matrices.png")


def plot_roc(store, results, out_dir):
    """ROC curves: one panel per split, both models in each."""
    fig, axes = plt.subplots(1, len(SPLITS), figsize=(12, 5.5), sharey=True)
    for ax, split in zip(axes, SPLITS):
        for model in MODELS:
            y_test, _, y_prob = store[(model, split)]
            fpr, tpr, _ = roc_curve(y_test, y_prob)
            auc = results[(results.Model == model) & (results.Split == split)]["ROC-AUC"].iloc[0]
            ax.plot(fpr, tpr, color=MODEL_COLOURS[model], lw=2,
                    label=f"{model} (AUC = {auc:.3f})")
        ax.plot([0, 1], [0, 1], "k--", label="Chance")
        ax.set_title(f"{split} split")
        ax.set_xlabel("False positive rate (false alarms)")
        ax.set_ylabel("True positive rate (recall)")
        ax.legend(title="Model", loc="lower right")
    fig.suptitle("ROC curves on the test sets", fontsize=13)
    savefig(fig, out_dir, "09_roc_curves.png")


def plot_loss_curves(curves, out_dir):
    """Log-loss for training vs validation: XGBoost per boosting round,
    Random Forest per number of trees; rows = splits."""
    fig, axes = plt.subplots(len(SPLITS), 2, figsize=(12, 8.5))
    for r, split in enumerate(SPLITS):
        for c, (model, xlabel) in enumerate([("XGBoost", "Boosting round"),
                                             ("Random Forest", "Number of trees")]):
            tr, va = curves[(model, split)]
            start = 4 if model == "Random Forest" else 0     # a 1-tree forest has a huge
            tr, va = tr[start:], va[start:]                  # loss that would squash the plot
            x = np.arange(start + 1, start + 1 + len(tr))
            ax = axes[r, c]
            ax.plot(x, tr, label="Training", color="#264653", lw=2)
            ax.plot(x, va, label="Validation", color="#E76F51", lw=2)
            best = int(np.argmin(va))
            ax.axvline(x[best], color="grey", ls=":", label=f"Lowest validation loss ({x[best]})")
            ax.set_title(f"{model} - {split} split" + (" (from tree 5)" if start else ""))
            ax.set_xlabel(xlabel)
            ax.set_ylabel("Log-loss")
            ax.legend()
    fig.suptitle("Log-loss curves (validation set held out from the training data)", fontsize=13)
    savefig(fig, out_dir, "10_loss_curves.png")


def plot_importance(best_models, columns, out_dir):
    """Top-10 feature importances: rows = splits, columns = models.
    XGBoost = gain-based importance; Random Forest = mean decrease in impurity."""
    fig, axes = plt.subplots(len(SPLITS), 2, figsize=(13, 9))
    for r, split in enumerate(SPLITS):
        for c, model in enumerate(MODELS):
            pipe = best_models[(model, split)]
            # Each pipeline has its OWN column names: the missing-indicator columns
            # depend on which features had NaNs in that training set.
            names = pipe.named_steps["impute"].get_feature_names_out(columns)
            imp = pd.Series(pipe.named_steps["model"].feature_importances_, index=names)
            imp = imp.sort_values().tail(10)
            axes[r, c].barh(imp.index, imp.values, color=MODEL_COLOURS[model])
            axes[r, c].set_title(f"{model} - {split} split")
            axes[r, c].set_xlabel("Importance")
            axes[r, c].set_ylabel("Feature")
    fig.suptitle("Top-10 feature importances", fontsize=13)
    savefig(fig, out_dir, "11_feature_importance.png")


def plot_metric_comparison(results, out_dir):
    """Grouped bars of every test metric for all four model/split runs."""
    metrics = ["Recall", "F2", "F1", "Precision", "Balanced acc.", "ROC-AUC"]
    long = results.melt(id_vars=["Model", "Split"], value_vars=metrics,
                        var_name="Metric", value_name="Score")
    long["Run"] = long["Model"] + " " + long["Split"]
    fig, ax = plt.subplots(figsize=(11, 5.2))
    sns.barplot(data=long, x="Metric", y="Score", hue="Run", ax=ax)
    ax.set_ylim(0, 1)
    ax.set_title("Test-set performance (tuned on F2)")
    ax.set_xlabel("Metric")
    ax.set_ylabel("Score (test set)")
    ax.legend(title="Model and split", loc="upper center", bbox_to_anchor=(0.5, -0.12), ncol=4)
    savefig(fig, out_dir, "07_metric_comparison.png")


def plot_repeats(rep, out_dir):
    """Spread of recall / F2 / ROC-AUC across repeated random splits."""
    fig, axes = plt.subplots(1, 3, figsize=(15, 4.8))
    for ax, metric in zip(axes, ["Recall", "F2", "ROC-AUC"]):
        sns.boxplot(data=rep, x="Split", y=metric, hue="Model", palette=MODEL_COLOURS,
                    ax=ax, showmeans=True,
                    meanprops={"marker": "D", "markerfacecolor": "white", "markeredgecolor": "black"})
        sns.stripplot(data=rep, x="Split", y=metric, hue="Model", dodge=True, color="black",
                      size=3, alpha=0.6, ax=ax, legend=False)
        ax.set_title(f"{metric} over repeated splits")
        ax.set_xlabel("Train/test split")
        ax.set_ylabel(f"{metric} (test set)")
        ax.get_legend().remove()                 # one shared legend is drawn below instead
    handles = [plt.Rectangle((0, 0), 1, 1, color=c) for c in MODEL_COLOURS.values()]
    fig.legend(handles, list(MODEL_COLOURS), title="Model (white diamond = mean)",
               loc="lower center", ncol=2, bbox_to_anchor=(0.5, -0.12))
    fig.suptitle("Robustness check: each point is a different random stratified split, re-tuned", fontsize=13)
    savefig(fig, out_dir, "12_repeated_splits.png")




# --------------------------------------------------------------------------
# MAIN
# --------------------------------------------------------------------------

def main(argv=None):
    """Run everything. Pass a list of arguments (e.g. in a notebook) or leave None."""
    ap = argparse.ArgumentParser(description="Clean, explore and model the diabetes data.")
    ap.add_argument("data", nargs="?", default="MLNN_assignment_data_2026A.xlsx",
                    help="path to the raw .xlsx file")
    ap.add_argument("--figures", default="figures", help="folder for all PNG plots")
    ap.add_argument("--results", default="results", help="folder for CSV outputs")
    ap.add_argument("--repeats", type=int, default=5,
                    help="extra random splits for the robustness check (0 = skip; ~6 min for 5)")
    args = ap.parse_args(argv)

    os.makedirs(args.figures, exist_ok=True)
    os.makedirs(args.results, exist_ok=True)
    sns.set_theme(style="whitegrid")

    # ---------------- 1. CLEAN ----------------
    print("=== 1. CLEANING ===")
    df, log = clean(args.data)
    print("\n".join(log))
    clean_path = os.path.join(args.results, "diabetes_clean.csv")
    df.to_csv(clean_path, index=False)            # NaN is saved as an empty cell
    print(f"\nSaved cleaned data to {clean_path}\n")

    # ---------------- 2. EDA ----------------
    print("=== 2. EDA ===")
    run_eda(df, args.figures)

    # ---------------- 3. MODELLING ----------------
    print("=== 3. MODELLING (tuned on F2) ===")
    X, y = df.drop(columns="outcome"), df["outcome"]    # NaNs deliberately still present
    print(f"Data: {X.shape[0]} rows, {X.shape[1]} features, class counts {y.value_counts().to_dict()}\n")

    rows, store, best_models, curves = [], {}, {}, {}
    for split_name, test_size in SPLITS.items():
        # stratify=y keeps the diabetes/no-diabetes ratio the same in train and test.
        X_train, X_test, y_train, y_test = train_test_split(
            X, y, test_size=test_size, stratify=y, random_state=SEED)
        print(f"--- {split_name}: train {len(y_train)} ({y_train.mean():.1%} positive), "
              f"test {len(y_test)} ({y_test.mean():.1%} positive) ---")
        for model_name in MODELS:
            row, preds, best = run_one(model_name, split_name, X_train, X_test, y_train, y_test)
            rows.append(row)
            store[(model_name, split_name)] = preds
            best_models[(model_name, split_name)] = best
            curves[(model_name, split_name)] = loss_curves(model_name, row["Best params"], X_train, y_train)
            print(f"  {model_name:<14} Recall {row['Recall']:.3f}  F2 {row['F2']:.3f}  "
                  f"AUC {row['ROC-AUC']:.3f}  missed {row['Missed patients (FN)']}  "
                  f"false alarms {row['False alarms (FP)']}  | {row['Best params']}")
        print()

    results = pd.DataFrame(rows)
    shown = results.drop(columns=["Best params", "Train rows", "Test rows"]).round(3)
    shown.to_csv(os.path.join(args.results, "results_table.csv"), index=False)
    print(shown.to_string(index=False), "\n")

    plot_metric_comparison(results, args.figures)
    plot_confusion(store, args.figures)
    plot_roc(store, results, args.figures)
    plot_loss_curves(curves, args.figures)
    plot_importance(best_models, X.columns, args.figures)

    # ---------------- 4. ROBUSTNESS CHECK ----------------
    # One test set of ~150-230 rows (only 54-81 positives) is a noisy judge, so
    # repeat split -> tune -> test with different seeds and compare the averages.
    if args.repeats > 0:
        print(f"=== 4. ROBUSTNESS: {args.repeats} extra random splits per split type ===")
        rep_rows = []
        for seed in range(1, args.repeats + 1):
            for split_name, test_size in SPLITS.items():
                Xtr, Xte, ytr, yte = train_test_split(X, y, test_size=test_size,
                                                      stratify=y, random_state=seed)
                for model_name in MODELS:
                    row, _, _ = run_one(model_name, split_name, Xtr, Xte, ytr, yte, seed=seed)
                    row["Seed"] = seed
                    rep_rows.append(row)
            print(f"  seed {seed} done")
        rep = pd.DataFrame(rep_rows)
        rep.drop(columns="Best params").round(3).to_csv(
            os.path.join(args.results, "repeated_splits_results.csv"), index=False)
        summary = (rep.groupby(["Split", "Model"])[["Recall", "F2", "F1", "Precision", "ROC-AUC"]]
                      .agg(["mean", "std"]).round(3))
        print(summary.to_string())
        summary.to_csv(os.path.join(args.results, "repeated_splits_summary.csv"))

        # Paired comparison: for each (seed, split), is Random Forest ahead of XGBoost?
        wide = rep.pivot_table(index=["Seed", "Split"], columns="Model",
                               values=["Recall", "F2", "ROC-AUC"])
        for metric in ["Recall", "F2", "ROC-AUC"]:
            diff = wide[metric]["Random Forest"] - wide[metric]["XGBoost"]
            print(f"  {metric}: RF - XGB mean diff {diff.mean():+.3f}, "
                  f"RF ahead in {(diff > 0).sum()}/{len(diff)} paired runs")
        plot_repeats(rep, args.figures)

    print(f"\nDone. Plots are in {args.figures}/ and tables in {args.results}/")


if __name__ == "__main__":
    main()
