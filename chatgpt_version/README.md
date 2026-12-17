# Diabetes prediction with Random Forest and XGBoost

This project cleans the supplied Excel dataset, performs exploratory data analysis (EDA), trains and tunes two classifiers and saves labelled graphs, evaluation tables and trained pipelines. Recall (sensitivity) is the primary metric because the coursework prioritises missed diabetic cases.

## 1. Prepare the files

Use Python 3.12 (the tested version). Download or extract the project and place the original Excel file in the same folder:

    diabetes_project/
    ├── diabetes_analysis.py
    ├── requirements.txt
    ├── README.md
    └── MLNN_assignment_data_2026A.xlsx

The original workbook is not bundled; use your supplied copy. It will never be overwritten. The ZIP also includes the generated figures, results and models from the full tested run.

## 2. Install the required libraries

Open Command Prompt or Terminal in the project folder.

Windows (Command Prompt):

    py -3.12 -m venv .venv
    .venv\Scripts\activate.bat
    python -m pip install -r requirements.txt

macOS/Linux:

    python3.12 -m venv .venv
    source .venv/bin/activate
    python -m pip install -r requirements.txt

## 3. Run the analysis

Run this single command from the project folder:

    python diabetes_analysis.py

There is no GPU requirement. The default run evaluates 30 random hyperparameter configurations with five stratified folds for each model and split (600 CV fits, plus four refits and the separate validation curves). It may take several minutes depending on your computer.

For a faster initial test with fewer search candidates:

    python diabetes_analysis.py --n-iter 5

This is only a preliminary check. Use the default 30 candidates for the full experiment.

To use a different workbook path or output folder:

    python diabetes_analysis.py --input "path/to/MLNN_assignment_data_2026A.xlsx" --output "experiment_1"

By default, two parallel workers are used. A slower computer can run with --jobs 1. A computer with more CPU cores can use --jobs 4. Re-running with the same output location replaces the generated files; use a new output folder to preserve earlier results.

## 4. What the script does

1. Loads the Data worksheet using the second row as headers.
2. Corrects quotes, spaces, units, decimal commas and text-based numbers.
3. Standardises all diabetes target labels to 0 (non-diabetic) and 1 (diabetic).
4. Removes exact/format-normalised duplicates and checks for unexpected values.
5. Converts impossible ages, negative measurements and likely missing biological zeros into missing values. Valid zero pregnancies are retained. Potential genuine outliers are retained.
6. Saves the cleaned dataset with missing measurements still marked as missing.
7. Performs EDA using available data without imputing the entire dataset.
8. Creates 70/30 and 80/20 stratified train/test splits, reproducibly using random seed 42.
9. Trains weighted Random Forest and XGBoost baseline pipelines.
10. Tunes both models with RandomizedSearchCV and five-fold stratified cross-validation. Median imputation is fitted inside each training fold. Random Forest uses balanced class weights and XGBoost tunes positive-class weights.
11. Compares recall, precision, specificity, accuracy, balanced accuracy, F1 and ROC-AUC. Saves predictions' confusion matrices and false-negative counts.
12. Examines training-versus-validation recall and balanced accuracy at different tree counts and boosting rounds.
13. Saves trained pipelines and writes a result-based interpretation. Model preference within a split uses cross-validation recall, with CV F1 and ROC-AUC as exact-tie breakers.

## 5. Generated files

All graphs are saved as high-resolution PNG files in figures/:

| Figure | Explanation |
| --- | --- |
| 01_class_balance.png | Number and percentage of diabetic and non-diabetic records |
| 02_feature_distributions.png | Feature distributions by diabetes class, using density |
| 03_boxplots.png | Medians, variability and possible outliers by class |
| 04_correlation_heatmap.png | Pearson correlations among eight features and the target |
| 05_target_correlation.png | Feature correlations with the binary target |
| 06_baseline_metrics.png | Baseline evaluation metrics for all four configurations |
| 07_baseline_false_negatives.png | Baseline counts of missed diabetic cases |
| 08_recall_before_after_tuning.png | Test recall before and after hyperparameter tuning |
| 09_tuned_metrics.png | All main test metrics for the four tuned models |
| 10_training_validation_gap.png | Mean training and validation recall for tuned configurations |
| 11_confusion_matrices.png | Correct predictions and prediction errors on the test splits |
| 12_roc_curves.png | Model discrimination across thresholds for each split |
| 13_feature_importance.png | Native feature importance for each tuned model |
| 14_estimator_validation_curves.png | Training and validation recall by tree/boosting-round count; shading shows ±1 fold SD |
| 15_balanced_accuracy_validation_curves.png | Supporting balanced accuracy curves to detect misleading high-recall predictions |

The results/ folder contains:

- cleaned_diabetes_dataset.csv, cleaning_summary.csv, formatting_audit.csv, original_target_labels.csv, missing_values.csv, potential_outliers.csv and descriptive_statistics.csv.
- correlation_matrix.csv and feature_importance.csv.
- split_summary.csv, baseline_model_comparison.csv, tuned_model_comparison.csv, baseline_vs_tuned_comparison.csv, best_hyperparameters.csv and preferred_models.csv.
- Four cv_search_*.csv files showing the candidate hyperparameters and fold scores.
- overfitting_analysis.csv and estimator_validation_curves.csv.
- model_interpretation.txt, an automatically generated explanation based on the actual results.

The models/ folder contains the four tuned pipelines as compressed .joblib files, including their fitted median imputers. Load only trusted joblib files.

## 6. How to interpret the results

- Recall = TP / (TP + FN), the percentage of actual diabetic cases detected. Higher is better for this task.
- False negatives = diabetic records predicted as non-diabetic. Compare recall rather than raw false-negative counts across unequal test sizes.
- Precision = the percentage of predicted diabetic records that belong to the diabetic class.
- Specificity = the percentage of non-diabetic records correctly identified.
- F1-score balances precision and recall. ROC-AUC measures discrimination across thresholds.
- A large training versus validation recall gap may indicate overfitting. If validation recall falls as the estimator count increases while training recall stays high, it may indicate overfitting. Inspect balanced accuracy too: a model predicting every record as positive would have recall of 1 but balanced accuracy of 0.5.
- Use the preferred model in each split as an exploratory comparison, not as proof that one model generalises better in every setting.

## 7. Important limitations and design decisions

- The supplied workbook should yield 768 unique records (500 non-diabetic and 268 diabetic). The script checks formatting and labels before training.
- Zeros in glucose, blood pressure, skin thickness, insulin and BMI are assumed to represent likely missing measurements; this is not independently confirmed by a data dictionary.
- The actual ages represented by -25 and 500 are unknown, so they are marked missing rather than guessed. The age validity check uses a broad 1–120 year range.
- Median imputation preserves records but may reduce variability, particularly for highly incomplete features such as insulin.
- EDA uses the cleaned full dataset for description only. No features are selected or tuning decisions made from these plots in the script.
- The baseline and tuned models use the same test split within each ratio for comparison. Test sets across the two ratios overlap, and the CV scores used for model selection are exploratory. Independent validation or nested cross-validation would strengthen the final evaluation.
- The classification threshold is the model default (approximately 0.5). Recall optimisation may reduce precision or specificity. The validation curves hold other tuned parameters fixed and reuse the tuning folds, so they are diagnostic rather than independent performance estimates.
- The feature importance values are different measures: impurity-based (Random Forest) and gain-based (XGBoost). Compare rankings, not absolute values across the two methods.
- Skin thickness in mm is assumed from the conventional dataset structure; confirm this unit against the assignment's data dictionary if available.
- This project is for academic analysis, not medical diagnosis or deployment.

## 8. Troubleshooting

- File not found: check the exact workbook filename and placement, or supply --input.
- Missing library: activate the virtual environment and run python -m pip install -r requirements.txt.
- Installation issue on older Python versions: install Python 3.12 and recreate the virtual environment.
- Slow training: reduce --jobs to 1 if memory is limited, or run --n-iter 5 first as a preliminary check.
- Figures do not pop up: this is expected. The script saves graphs in figures/ instead of opening graphical windows.
