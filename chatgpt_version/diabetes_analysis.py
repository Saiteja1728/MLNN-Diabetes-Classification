"""Clean the diabetes dataset, explore it, train models and save results."""

import argparse
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")  # Save figures even when no display is available.
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.base import clone
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.metrics import (
    accuracy_score, balanced_accuracy_score, precision_score,
    recall_score, f1_score, roc_auc_score, confusion_matrix,
    roc_curve, ConfusionMatrixDisplay, make_scorer
)
from sklearn.model_selection import (
    train_test_split, StratifiedKFold, RandomizedSearchCV, cross_validate
)
from sklearn.pipeline import Pipeline
from xgboost import XGBClassifier


SEED = 42
FEATURES = [
    "Pregnancies", "Glucose", "BloodPressure", "SkinThickness",
    "Insulin", "BMI", "DiabetesPedigreeFunction", "Age"
]
LABELS = {
    "Pregnancies": "Pregnancies (count)",
    "Glucose": "Glucose (mg/dL)",
    "BloodPressure": "Blood pressure (mmHg)",
    "SkinThickness": "Skin thickness (mm)",
    "Insulin": "Insulin (µU/mL)",
    "BMI": "BMI (kg/m²)",
    "DiabetesPedigreeFunction": "Diabetes pedigree function",
    "Age": "Age (years)"
}
CLASSES = ["Non-diabetic", "Diabetic"]
PALETTE = {"Non-diabetic": "steelblue", "Diabetic": "coral"}
SPLITS = {"70/30": 0.30, "80/20": 0.20}
CV = StratifiedKFold(n_splits=5, shuffle=True, random_state=SEED)
ESTIMATORS = [10, 25, 50, 75, 100, 150, 200, 250, 300, 400, 500]

RF_PARAMS = {
    "classifier__n_estimators": [50, 100, 150, 200, 300, 500],
    "classifier__max_depth": [3, 5, 8, 10, 15, None],
    "classifier__min_samples_split": [2, 5, 10, 15],
    "classifier__min_samples_leaf": [1, 2, 4, 6],
    "classifier__max_features": ["sqrt", "log2", None],
    "classifier__class_weight": ["balanced", "balanced_subsample"]
}
XGB_PARAMS = {
    "classifier__n_estimators": [50, 100, 150, 200, 300, 500],
    "classifier__max_depth": [2, 3, 4, 5, 6],
    "classifier__learning_rate": [0.01, 0.03, 0.05, 0.1, 0.2],
    "classifier__subsample": [0.7, 0.8, 0.9, 1.0],
    "classifier__colsample_bytree": [0.7, 0.8, 0.9, 1.0],
    "classifier__min_child_weight": [1, 3, 5, 7],
    "classifier__gamma": [0, 0.1, 0.2, 0.5],
    "classifier__reg_alpha": [0, 0.01, 0.1, 1],
    "classifier__reg_lambda": [1, 2, 5, 10],
    "classifier__scale_pos_weight": [1.5, 2.0, 2.5, 3.0]
}
SCORING = {
    "recall": make_scorer(recall_score, zero_division=0),
    "precision": make_scorer(precision_score, zero_division=0),
    "f1": make_scorer(f1_score, zero_division=0),
    "accuracy": "accuracy",
    "roc_auc": "roc_auc",
    "balanced_accuracy": "balanced_accuracy"
}


def save_figure(fig, folder, name):
    """Save a labelled PNG and close the figure."""
    fig.savefig(folder / name, dpi=200, bbox_inches="tight", facecolor="white")
    plt.close(fig)


def clean_data(input_path, results):
    # The real header is on the second row of the supplied workbook.
    df = pd.read_excel(input_path, sheet_name="Data", header=1)
    original_rows = len(df)
    raw_duplicate_count = int(df.duplicated().sum())
    expected_headers = [
        "Pregnancies", "glucose_level (mg/dL)", "Blood Pressure",
        "SKIN_THICKNESS", "Insulin (mu U/ml)", "BMI",
        "Diabetes_Pedigree_Func", "Age", "Outcome / Target"
    ]
    if list(df.columns.str.strip()) != expected_headers:
        raise ValueError("The Excel headers do not match the supplied dataset.")
    df.columns = FEATURES + ["Outcome"]

    # Keep an audit of missing markers and recoverable formatting issues.
    audit = []
    for col in FEATURES:
        raw = df[col]
        s = raw.astype("string").str.strip()
        missing_markers = s.str.lower().isin(["?", "missing", "nan", "none", "null", ""])
        audit.append({
            "Feature": col,
            "Empty cells": int(raw.isna().sum()),
            "Text missing markers": int(missing_markers.sum()),
            "Quoted numbers": int(s.str.contains(r"""["']""", na=False).sum()),
            "Decimal commas": int(s.str.contains(",", regex=False, na=False).sum()),
            "Units in values": int(s.str.contains(r"mg/dL|mmHg|kg/m2|kg/m²", case=False, na=False).sum()),
            "Text zero": int(s.str.lower().eq("zero").sum())
        })

        # Remove units and quotes, correct decimal commas and text zero.
        s = (s.str.replace('"', "", regex=False)
               .str.replace("'", "", regex=False)
               .str.replace(",", ".", regex=False)
               .str.replace(r"mg/dL|mmHg|kg/m2|kg/m²", "", regex=True, case=False)
               .str.strip().str.lower()
               .replace("zero", "0"))
        s = s.replace(["?", "missing", "nan", "none", "null", ""], pd.NA)
        numeric = pd.to_numeric(s, errors="coerce")

        # Stop if an unrecognised value would otherwise be lost silently.
        unexpected = s[numeric.isna() & s.notna()].unique()
        if len(unexpected):
            raise ValueError(f"Unrecognised values in {col}: {list(unexpected)}")
        df[col] = numeric.astype(float)

    # Convert all twelve target representations to the two binary classes.
    target_map = {
        "0": 0, "0.0": 0, "negative": 0, "neg": 0, "no": 0, "false": 0,
        "1": 1, "1.0": 1, "positive": 1, "pos": 1, "yes": 1, "true": 1
    }
    label_audit = df["Outcome"].map(repr).value_counts().rename_axis("Original label").reset_index(name="Count")
    label_audit.to_csv(results / "original_target_labels.csv", index=False)
    labels = df["Outcome"].astype("string").str.strip().str.lower()
    mapped = labels.map(target_map)
    if mapped.isna().any():
        raise ValueError("Missing or unrecognised target labels: " +
                         str(labels[mapped.isna()].unique().tolist()))
    df["Outcome"] = mapped.astype(int)

    # Remove duplicates only after equivalent formats have been standardised.
    duplicate_count = int(df.duplicated().sum())
    df = df.drop_duplicates().reset_index(drop=True)

    # Invalid ages and negative measurements cannot be recovered reliably.
    # Zero pregnancies is valid; zeros in these five measurements are
    # treated as likely unrecorded values rather than actual measurements.
    zero_invalid = ["Glucose", "BloodPressure", "SkinThickness", "Insulin", "BMI"]
    before = df[FEATURES].isna().sum()
    for col in FEATURES:
        df.loc[df[col] < 0, col] = np.nan
    df.loc[(df["Age"] <= 0) | (df["Age"] > 120), "Age"] = np.nan
    df[zero_invalid] = df[zero_invalid].replace(0, np.nan)

    # Retain possible genuine outliers and all remaining unique records.
    pd.DataFrame(audit).to_csv(results / "formatting_audit.csv", index=False)
    missing = pd.DataFrame({
        "Feature": FEATURES,
        "Missing before invalid-value checks": before.to_numpy(),
        "Invalid values replaced": (df[FEATURES].isna().sum() - before).to_numpy(),
        "Missing count": df[FEATURES].isna().sum().to_numpy(),
        "Missing percentage": (df[FEATURES].isna().mean() * 100).to_numpy()
    })
    missing.to_csv(results / "missing_values.csv", index=False)

    outliers = []
    for col in FEATURES:
        q1, q3 = df[col].quantile([0.25, 0.75])
        iqr = q3 - q1
        low, high = q1 - 1.5 * iqr, q3 + 1.5 * iqr
        count = int(((df[col] < low) | (df[col] > high)).sum())
        outliers.append({"Feature": col, "Lower bound": low, "Upper bound": high,
                         "Potential outliers": count})
    pd.DataFrame(outliers).to_csv(results / "potential_outliers.csv", index=False)

    # Check the cleaned dataset. Leave imputation for the model pipeline.
    if df.duplicated().any():
        raise ValueError("Records became identical after invalid-value replacement; review them.")
    if set(df["Outcome"].unique()) != {0, 1}:
        raise ValueError("Expected both diabetes classes.")
    if not all(pd.api.types.is_numeric_dtype(df[c]) for c in df.columns):
        raise ValueError("Some features are not numerical.")
    if df[FEATURES].isna().all().any():
        raise ValueError("An entire feature is missing.")
    df.describe().T.to_csv(results / "descriptive_statistics.csv")
    df.to_csv(results / "cleaned_diabetes_dataset.csv", index=False)
    pd.DataFrame([{"Original rows": original_rows, "Exact raw duplicates": raw_duplicate_count,
                   "Duplicates removed": duplicate_count, "Cleaned rows": len(df),
                   "Non-diabetic": int((df.Outcome == 0).sum()),
                   "Diabetic": int((df.Outcome == 1).sum())}]).to_csv(
                       results / "cleaning_summary.csv", index=False)
    print(f"Cleaning complete: {original_rows} rows -> {len(df)} unique rows.", flush=True)
    return df


def explore_data(df, figures, results):
    # Create a separate label column for plotting only.
    eda = df.assign(DiabetesStatus=df["Outcome"].map({0: CLASSES[0], 1: CLASSES[1]}))
    counts = eda["DiabetesStatus"].value_counts().reindex(CLASSES)
    fig, ax = plt.subplots(figsize=(7, 5))
    bars = ax.bar(CLASSES, counts, color=list(PALETTE.values()))
    ax.bar_label(bars, labels=[f"{v} ({v / len(df):.1%})" for v in counts], padding=4)
    ax.set(title="Distribution of diabetes classes", xlabel="Diabetes status",
           ylabel="Number of records", ylim=(0, counts.max() * 1.2))
    save_figure(fig, figures, "01_class_balance.png")

    # Histograms compare class distributions using density, not raw frequency.
    fig, axes = plt.subplots(4, 2, figsize=(13, 15), constrained_layout=True)
    for col, ax in zip(FEATURES, axes.flat):
        sns.histplot(data=eda, x=col, hue="DiabetesStatus", hue_order=CLASSES,
                     palette=PALETTE, bins=25, kde=(col not in ["Pregnancies", "Age"]),
                     stat="density", common_norm=False, alpha=0.4, ax=ax)
        ax.set(title=f"Distribution of {LABELS[col]}", xlabel=LABELS[col], ylabel="Density")
    fig.suptitle("Feature distributions by diabetes status", fontsize=17)
    save_figure(fig, figures, "02_feature_distributions.png")

    # Boxplots show medians, spread and possible outliers.
    fig, axes = plt.subplots(4, 2, figsize=(13, 15), constrained_layout=True)
    for col, ax in zip(FEATURES, axes.flat):
        sns.boxplot(data=eda, x="DiabetesStatus", y=col, hue="DiabetesStatus",
                    order=CLASSES, hue_order=CLASSES, palette=PALETTE,
                    legend=False, ax=ax)
        ax.set(title=f"{LABELS[col]} by diabetes status", xlabel="Diabetes status",
               ylabel=LABELS[col])
    fig.suptitle("Feature boxplots by diabetes status", fontsize=17)
    save_figure(fig, figures, "03_boxplots.png")

    # Pearson correlation uses available observation pairs without imputation.
    corr = df[FEATURES + ["Outcome"]].corr()
    corr.to_csv(results / "correlation_matrix.csv")
    renamed = corr.rename(index=LABELS, columns=LABELS)
    fig, ax = plt.subplots(figsize=(12, 9), constrained_layout=True)
    sns.heatmap(renamed, annot=True, fmt=".2f", cmap="coolwarm", vmin=-1,
                vmax=1, center=0, square=True, linewidths=0.4,
                cbar_kws={"label": "Pearson correlation coefficient"}, ax=ax)
    ax.set_title("Correlation heatmap of diabetes dataset")
    ax.tick_params(axis="x", labelrotation=45)
    for tick in ax.get_xticklabels():
        tick.set_ha("right")
    save_figure(fig, figures, "04_correlation_heatmap.png")

    target_corr = corr["Outcome"].drop("Outcome").sort_values()
    fig, ax = plt.subplots(figsize=(9, 5))
    bars = ax.barh([LABELS[c] for c in target_corr.index], target_corr,
                   color=["steelblue" if v >= 0 else "coral" for v in target_corr])
    ax.bar_label(bars, fmt="%.3f", padding=4)
    ax.axvline(0, color="black", linewidth=1)
    ax.set(title="Feature correlation with diabetes outcome",
           xlabel="Pearson correlation coefficient", ylabel="Feature", xlim=(-1, 1))
    fig.tight_layout()
    save_figure(fig, figures, "05_target_correlation.png")
    print("EDA figures saved.", flush=True)


def evaluate(model, X, y):
    # Use the default prediction threshold and positive-class probabilities.
    pred = model.predict(X)
    prob = model.predict_proba(X)[:, 1]
    tn, fp, fn, tp = confusion_matrix(y, pred, labels=[0, 1]).ravel()
    return {
        "Accuracy": accuracy_score(y, pred),
        "Balanced Accuracy": balanced_accuracy_score(y, pred),
        "Precision": precision_score(y, pred, zero_division=0),
        "Recall": recall_score(y, pred, zero_division=0),
        "Specificity": tn / (tn + fp),
        "F1-Score": f1_score(y, pred, zero_division=0),
        "ROC-AUC": roc_auc_score(y, prob),
        "False Positives": int(fp), "False Negatives": int(fn)
    }


def make_pipeline(model_name, **params):
    # The median imputer is fitted only on the training data of each fit.
    if model_name == "Random Forest":
        classifier = RandomForestClassifier(random_state=SEED, n_jobs=1, **params)
    else:
        classifier = XGBClassifier(objective="binary:logistic", eval_metric="logloss",
                                   tree_method="hist", random_state=SEED, n_jobs=1, **params)
    return Pipeline([("imputer", SimpleImputer(strategy="median")),
                     ("classifier", classifier)])


def train_and_tune(df, results, models_folder, n_iter, jobs):
    X, y = df[FEATURES], df["Outcome"]
    split_data, tuned_models = {}, {}
    baseline_rows, tuned_rows, gap_rows, params_rows, split_rows = [], [], [], [], []

    for split, test_size in SPLITS.items():
        # Stratification preserves the approximate class balance.
        X_train, X_test, y_train, y_test = train_test_split(
            X, y, test_size=test_size, stratify=y, random_state=SEED)
        split_data[split] = (X_train, X_test, y_train, y_test)
        for stage, labels in [("Train", y_train), ("Test", y_test)]:
            split_rows.append({"Split": split, "Set": stage, "Records": len(labels),
                               "Non-diabetic": int((labels == 0).sum()),
                               "Diabetic": int((labels == 1).sum())})
        ratio = (y_train == 0).sum() / (y_train == 1).sum()
        baselines = {
            "Random Forest": make_pipeline("Random Forest", n_estimators=200,
                                           class_weight="balanced"),
            "XGBoost": make_pipeline("XGBoost", n_estimators=200, max_depth=4,
                                     learning_rate=0.05, scale_pos_weight=ratio)
        }

        for name, model in baselines.items():
            print(f"Training baseline {name} ({split})...", flush=True)
            model.fit(X_train, y_train)
            baseline_rows.append({"Model": name, "Split": split,
                                  **evaluate(model, X_test, y_test)})

        for name, params in [("Random Forest", RF_PARAMS), ("XGBoost", XGB_PARAMS)]:
            # Search training folds only. Class weights are either calculated
            # per Random Forest fit or tested as XGBoost candidate parameters.
            print(f"Tuning {name} ({split}): {n_iter} candidates x 5 folds...", flush=True)
            search = RandomizedSearchCV(
                make_pipeline(name), params, n_iter=n_iter, scoring=SCORING,
                refit="recall", cv=CV, random_state=SEED, n_jobs=jobs,
                return_train_score=True, error_score="raise"
            )
            search.fit(X_train, y_train)
            best = search.best_estimator_
            tuned_models[(name, split)] = best
            train_metrics = evaluate(best, X_train, y_train)
            test_metrics = evaluate(best, X_test, y_test)
            idx = search.best_index_
            stats = search.cv_results_
            cv_train = float(stats["mean_train_recall"][idx])
            cv_recall = float(search.best_score_)
            common = {"Model": name, "Split": split}
            tuned_rows.append({
                **common, "CV Recall": cv_recall, "CV Recall SD": stats["std_test_recall"][idx],
                "CV Precision": stats["mean_test_precision"][idx],
                "CV F1": stats["mean_test_f1"][idx],
                "CV ROC-AUC": stats["mean_test_roc_auc"][idx],
                "Training Recall": train_metrics["Recall"], **test_metrics
            })
            gap_rows.append({**common, "CV Training Recall": cv_train,
                             "CV Validation Recall": cv_recall, "Recall Gap": cv_train - cv_recall})
            params_rows.append({**common, **{k.replace("classifier__", ""): v for k, v in search.best_params_.items()}})
            slug = name.lower().replace(" ", "_") + "_" + split.replace("/", "_")
            pd.DataFrame(stats).to_csv(results / f"cv_search_{slug}.csv", index=False)
            joblib.dump(best, models_folder / f"{slug}_tuned.joblib", compress=3)
            print(f"  CV recall: {cv_recall:.4f}; test recall: {test_metrics['Recall']:.4f}", flush=True)

    baseline = pd.DataFrame(baseline_rows)
    tuned = pd.DataFrame(tuned_rows)
    gaps = pd.DataFrame(gap_rows)
    baseline.to_csv(results / "baseline_model_comparison.csv", index=False)
    tuned.to_csv(results / "tuned_model_comparison.csv", index=False)
    gaps.to_csv(results / "overfitting_analysis.csv", index=False)
    pd.DataFrame(params_rows).to_csv(results / "best_hyperparameters.csv", index=False)
    pd.DataFrame(split_rows).to_csv(results / "split_summary.csv", index=False)
    metrics = ["Recall", "F1-Score", "ROC-AUC"]
    comparison = baseline[["Model", "Split"] + metrics].merge(
        tuned[["Model", "Split"] + metrics], on=["Model", "Split"],
        suffixes=("_Baseline", "_Tuned"))
    for metric in metrics:
        comparison[f"{metric}_Improvement"] = comparison[f"{metric}_Tuned"] - comparison[f"{metric}_Baseline"]
    comparison.to_csv(results / "baseline_vs_tuned_comparison.csv", index=False)
    return baseline, tuned, gaps, split_data, tuned_models


def comparison_plots(baseline, tuned, gaps, figures):
    # Compare baseline performance across all seven main metrics.
    metrics = ["Accuracy", "Balanced Accuracy", "Precision", "Recall",
               "Specificity", "F1-Score", "ROC-AUC"]
    base = baseline.assign(Configuration=baseline["Model"] + " (" + baseline["Split"] + ")")
    long = base.melt(id_vars="Configuration", value_vars=metrics,
                     var_name="Metric", value_name="Score")
    fig, ax = plt.subplots(figsize=(15, 6), constrained_layout=True)
    sns.barplot(data=long, x="Metric", y="Score", hue="Configuration",
                palette="Set2", errorbar=None, ax=ax)
    for bars in ax.containers:
        ax.bar_label(bars, fmt="%.2f", padding=2, fontsize=8)
    ax.set(title="Baseline model performance comparison", xlabel="Metric",
           ylabel="Score", ylim=(0, 1.14))
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.12), ncol=2)
    save_figure(fig, figures, "06_baseline_metrics.png")

    # Compare raw false-negative counts (test sizes differ).
    fig, ax = plt.subplots(figsize=(9, 5), constrained_layout=True)
    sns.barplot(data=baseline, x="Model", y="False Negatives", hue="Split", palette="Set2",
                errorbar=None, ax=ax)
    for bars in ax.containers:
        ax.bar_label(bars, fmt="%.0f", padding=3)
    ax.set(title="Baseline missed diabetic cases", xlabel="Model", ylabel="False negatives",
           ylim=(0, max(1, baseline["False Negatives"].max()) * 1.2))
    save_figure(fig, figures, "07_baseline_false_negatives.png")

    # Show how recall changed after tuning.
    stages = pd.concat([baseline.assign(Stage="Baseline"), tuned.assign(Stage="Tuned")])
    stages["Configuration"] = stages["Model"] + " (" + stages["Split"] + ")"
    fig, ax = plt.subplots(figsize=(11, 5), constrained_layout=True)
    sns.barplot(data=stages, x="Configuration", y="Recall", hue="Stage",
                palette=["steelblue", "coral"], errorbar=None, ax=ax)
    for bars in ax.containers:
        ax.bar_label(bars, fmt="%.3f", padding=3)
    ax.set(title="Recall before and after hyperparameter tuning", xlabel="Model and split",
           ylabel="Test recall", ylim=(0, 1.13))
    ax.tick_params(axis="x", labelrotation=12)
    save_figure(fig, figures, "08_recall_before_after_tuning.png")

    # Compare tuned performance separately from the baseline models.
    long = stages[stages["Stage"] == "Tuned"].melt(
        id_vars="Configuration", value_vars=metrics, var_name="Metric", value_name="Score")
    fig, ax = plt.subplots(figsize=(15, 6), constrained_layout=True)
    sns.barplot(data=long, x="Metric", y="Score", hue="Configuration",
                palette="Set2", errorbar=None, ax=ax)
    for bars in ax.containers:
        ax.bar_label(bars, fmt="%.2f", padding=2, fontsize=8)
    ax.set(title="Tuned model performance comparison", xlabel="Metric",
           ylabel="Test score", ylim=(0, 1.14))
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.12), ncol=2)
    save_figure(fig, figures, "09_tuned_metrics.png")

    # A large training-validation gap can indicate overfitting.
    gap_plot = gaps.assign(Configuration=gaps["Model"] + " (" + gaps["Split"] + ")")
    gap_plot = gap_plot.melt(id_vars="Configuration",
                             value_vars=["CV Training Recall", "CV Validation Recall"],
                             var_name="Dataset", value_name="Recall")
    fig, ax = plt.subplots(figsize=(11, 5), constrained_layout=True)
    sns.barplot(data=gap_plot, x="Configuration", y="Recall", hue="Dataset",
                palette=["steelblue", "coral"], errorbar=None, ax=ax)
    for bars in ax.containers:
        ax.bar_label(bars, fmt="%.3f", padding=3)
    ax.set(title="Training and validation recall at tuned settings", xlabel="Model and split",
           ylabel="Mean cross-validation recall", ylim=(0, 1.14))
    ax.tick_params(axis="x", labelrotation=12)
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.19), ncol=2)
    save_figure(fig, figures, "10_training_validation_gap.png")


def evaluate_plots(split_data, tuned_models, figures, results):
    # Confusion matrices: the lower left cell is the number of missed cases.
    fig, axes = plt.subplots(2, 2, figsize=(11, 9), constrained_layout=True)
    for ((name, split), model), ax in zip(tuned_models.items(), axes.flat):
        _, X_test, _, y_test = split_data[split]
        ConfusionMatrixDisplay.from_predictions(
            y_test, model.predict(X_test), labels=[0, 1], display_labels=CLASSES,
            cmap="Blues", colorbar=False, values_format="d", ax=ax)
        ax.set(title=f"{name} ({split})", xlabel="Predicted class", ylabel="Actual class")
    fig.suptitle("Confusion matrices of tuned models", fontsize=17)
    save_figure(fig, figures, "11_confusion_matrices.png")

    # ROC curves compare performance across all classification thresholds.
    fig, axes = plt.subplots(1, 2, figsize=(13, 5), constrained_layout=True)
    for split, ax in zip(SPLITS, axes):
        _, X_test, _, y_test = split_data[split]
        for name in ["Random Forest", "XGBoost"]:
            prob = tuned_models[(name, split)].predict_proba(X_test)[:, 1]
            fpr, tpr, _ = roc_curve(y_test, prob)
            auc = roc_auc_score(y_test, prob)
            ax.plot(fpr, tpr, linewidth=2, label=f"{name} (AUC = {auc:.3f})")
        ax.plot([0, 1], [0, 1], "--", color="grey", label="Random classifier")
        ax.set(title=f"ROC curves ({split} split)", xlabel="False positive rate (1 - specificity)",
               ylabel="True positive rate (recall)", xlim=(0, 1), ylim=(0, 1.05))
        ax.legend(loc="lower right")
    save_figure(fig, figures, "12_roc_curves.png")

    # Native feature importance measures differ between RF and XGBoost.
    importance_rows = []
    fig, axes = plt.subplots(2, 2, figsize=(14, 9), constrained_layout=True)
    for ((name, split), model), ax in zip(tuned_models.items(), axes.flat):
        imp = pd.Series(model.named_steps["classifier"].feature_importances_, index=FEATURES).sort_values()
        measure = "Impurity-based" if name == "Random Forest" else "Gain-based"
        bars = ax.barh([LABELS[c] for c in imp.index], imp, color="steelblue")
        ax.bar_label(bars, fmt="%.3f", padding=3, fontsize=9)
        ax.set(title=f"{name} ({split})", xlabel=f"{measure} importance", ylabel="",
               xlim=(0, max(0.05, imp.max() * 1.3)))
        for col, value in imp.items():
            importance_rows.append({"Model": name, "Split": split, "Feature": col,
                                    "Importance": value, "Measure": measure})
    fig.suptitle("Feature importance of tuned models", fontsize=17)
    save_figure(fig, figures, "13_feature_importance.png")
    pd.DataFrame(importance_rows).to_csv(results / "feature_importance.csv", index=False)


def estimator_curves(split_data, tuned_models, figures, results, jobs):
    # Vary only the tree count, keeping other tuned parameters fixed.
    # Each point is based on five training/validation folds, not the test set.
    recall_fig, recall_axes = plt.subplots(2, 2, figsize=(14, 9), constrained_layout=True)
    balance_fig, balance_axes = plt.subplots(2, 2, figsize=(14, 9), constrained_layout=True)
    all_curves = []
    for ((name, split), model), ax, bal_ax in zip(
            tuned_models.items(), recall_axes.flat, balance_axes.flat):
        X_train, _, y_train, _ = split_data[split]
        print(f"Checking estimator count for {name} ({split})...", flush=True)

        # Measure recall and balanced accuracy in the same CV fits.
        # High recall alone can occur if every record is predicted positive.
        train_recall, val_recall, train_balance, val_balance = [], [], [], []
        for count in ESTIMATORS:
            candidate = clone(model).set_params(classifier__n_estimators=count)
            scores = cross_validate(
                candidate, X_train, y_train, cv=CV, n_jobs=jobs,
                scoring={"recall": SCORING["recall"],
                         "balanced_accuracy": "balanced_accuracy"},
                return_train_score=True, error_score="raise")
            train_recall.append(scores["train_recall"])
            val_recall.append(scores["test_recall"])
            train_balance.append(scores["train_balanced_accuracy"])
            val_balance.append(scores["test_balanced_accuracy"])

        train, val = np.array(train_recall), np.array(val_recall)
        train_b, val_b = np.array(train_balance), np.array(val_balance)
        tm, ts = train.mean(axis=1), train.std(axis=1)
        vm, vs = val.mean(axis=1), val.std(axis=1)
        btm, bts = train_b.mean(axis=1), train_b.std(axis=1)
        bvm, bvs = val_b.mean(axis=1), val_b.std(axis=1)
        selected = model.get_params()["classifier__n_estimators"]

        for panel, tr_mean, tr_sd, va_mean, va_sd, metric in [
            (ax, tm, ts, vm, vs, "Recall"),
            (bal_ax, btm, bts, bvm, bvs, "Balanced accuracy")
        ]:
            panel.plot(ESTIMATORS, tr_mean, "o-", label="Training", color="steelblue")
            panel.plot(ESTIMATORS, va_mean, "s-", label="Validation", color="coral")
            panel.fill_between(ESTIMATORS, np.clip(tr_mean-tr_sd, 0, 1),
                               np.clip(tr_mean+tr_sd, 0, 1), color="steelblue", alpha=0.15)
            panel.fill_between(ESTIMATORS, np.clip(va_mean-va_sd, 0, 1),
                               np.clip(va_mean+va_sd, 0, 1), color="coral", alpha=0.15)
            panel.axvline(selected, linestyle="--", color="grey", label=f"Tuned count: {selected}")
            panel.set(title=f"{name} ({split})",
                      xlabel="Number of trees" if name == "Random Forest" else "Boosting rounds",
                      ylabel=f"Mean {metric.lower()}", ylim=(0, 1.05))
            panel.legend(loc="lower right", fontsize=9)
        all_curves.append(pd.DataFrame({
            "Model": name, "Split": split, "Estimators": ESTIMATORS,
            "Training Recall": tm, "Training SD": ts, "Validation Recall": vm,
            "Validation SD": vs, "Recall Gap": tm-vm,
            "Training Balanced Accuracy": btm, "Training Balanced Accuracy SD": bts,
            "Validation Balanced Accuracy": bvm, "Validation Balanced Accuracy SD": bvs,
            "Balanced Accuracy Gap": btm-bvm
        }))
    recall_fig.suptitle("Training and validation recall across estimator counts", fontsize=17)
    balance_fig.suptitle("Training and validation balanced accuracy across estimator counts", fontsize=17)
    save_figure(recall_fig, figures, "14_estimator_validation_curves.png")
    save_figure(balance_fig, figures, "15_balanced_accuracy_validation_curves.png")
    pd.concat(all_curves, ignore_index=True).to_csv(
        results / "estimator_validation_curves.csv", index=False)


def interpret_results(tuned, gaps, results):
    # Select preferred models by validation recall, not test performance.
    preferred = []
    lines = ["MODEL INTERPRETATION", "Primary metric: recall (sensitivity).",
             "Recall alone is insufficient; also examine precision, specificity and F1.",
             "Check balanced accuracy alongside recall in the estimator curves; predicting everyone positive gives recall 1 but balanced accuracy 0.5.",
             "", "Comparisons within each split:"]
    for split in SPLITS:
        subset = tuned[tuned["Split"] == split].sort_values(
            ["CV Recall", "CV F1", "CV ROC-AUC"], ascending=False)
        best, other = subset.iloc[0], subset.iloc[1]
        preferred.append(best)
        gap = gaps[(gaps["Model"] == best["Model"]) & (gaps["Split"] == split)].iloc[0]["Recall Gap"]
        delta = (best["CV Recall"] - other["CV Recall"]) * 100
        lines.extend([
            "", f"{split} split: {best['Model']} is preferred on validation results.",
            f"CV recall: {best['CV Recall']:.4f} (SD {best['CV Recall SD']:.4f}); "
            f"{other['Model']}: {other['CV Recall']:.4f}.",
            f"Validation recall difference: {delta:.2f} percentage points.",
            f"Test recall: {best['Recall']:.4f} vs {other['Recall']:.4f}; "
            f"missed diabetic cases: {int(best['False Negatives'])} vs {int(other['False Negatives'])}.",
            f"Preferred model test precision: {best['Precision']:.4f}; "
            f"specificity: {best['Specificity']:.4f}; F1: {best['F1-Score']:.4f}; "
            f"ROC-AUC: {best['ROC-AUC']:.4f}.",
            f"Training-validation recall gap for preferred model: {gap:.4f}."
        ])
        if np.isclose(delta, 0):
            lines.append("Validation recall is effectively tied; CV F1 and ROC-AUC break exact ties.")
        if best["Recall"] > other["Recall"]:
            lines.append("The validation advantage was also supported by higher test recall.")
        elif best["Recall"] < other["Recall"]:
            lines.append("The validation advantage was not confirmed by higher test recall.")
        else:
            lines.append("The two models achieved equal test recall.")
        if best["Precision"] < other["Precision"]:
            lines.append("The preferred model has lower test precision; this trade-off matters.")
        if best["Specificity"] < other["Specificity"]:
            lines.append("The preferred model has lower test specificity and may generate more false positives.")
        if best["F1-Score"] > other["F1-Score"]:
            lines.append("Its higher test F1 indicates a better precision-recall balance.")
        if best["ROC-AUC"] > other["ROC-AUC"]:
            lines.append("Its higher test ROC-AUC indicates better discrimination on this split.")
        lines.append("A large positive training-validation gap can indicate overfitting; inspect the curves.")
    lines.extend([
        "", "The two split ratios use different, overlapping test samples.",
        "Do not treat small score differences as proof of superiority.",
        "CV scores are used for tuning and are not an independent external evaluation.",
        "Feature importance is not medical causation. This is a coursework analysis, not a clinical tool."
    ])
    summary = "\n".join(lines)
    (results / "model_interpretation.txt").write_text(summary + "\n", encoding="utf-8")
    pd.DataFrame(preferred).to_csv(results / "preferred_models.csv", index=False)
    print("\n" + summary, flush=True)


def main():
    # Run from the project folder or supply your own input/output paths.
    parser = argparse.ArgumentParser(description=__doc__)
    base_dir = Path(__file__).resolve().parent
    parser.add_argument("--input", type=Path, default=base_dir / "MLNN_assignment_data_2026A.xlsx")
    parser.add_argument("--output", type=Path, default=base_dir,
                        help="Folder for figures, results and models.")
    parser.add_argument("--n-iter", type=int, default=30, help="Random search candidates per model and split.")
    parser.add_argument("--jobs", type=int, default=2, help="Parallel cross-validation workers.")
    args = parser.parse_args()
    if args.n_iter < 1 or args.jobs == 0:
        parser.error("--n-iter must be positive and --jobs cannot be zero.")
    if not args.input.is_file():
        parser.error(f"Input workbook not found: {args.input}")

    figures = args.output / "figures"
    results = args.output / "results"
    models = args.output / "models"
    for folder in (figures, results, models):
        folder.mkdir(parents=True, exist_ok=True)
    sns.set_theme(style="whitegrid")

    df = clean_data(args.input, results)
    explore_data(df, figures, results)
    baseline, tuned, gaps, splits, fitted = train_and_tune(
        df, results, models, args.n_iter, args.jobs)
    comparison_plots(baseline, tuned, gaps, figures)
    evaluate_plots(splits, fitted, figures, results)
    estimator_curves(splits, fitted, figures, results, args.jobs)
    interpret_results(tuned, gaps, results)
    print("\nComplete. Files saved in:", args.output.resolve(), flush=True)


if __name__ == "__main__":
    main()
