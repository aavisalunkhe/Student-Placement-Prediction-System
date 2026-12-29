"""Build the project report and additional descriptive charts from saved results."""

import json
from pathlib import Path

import joblib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import brier_score_loss, roc_auc_score
from threadpoolctl import threadpool_limits

from placement import (
    CATEGORICAL, FEATURES, FIGURES, NUMERICAL, RESULTS, ROOT, TARGET, LABELS,
    load_data, split_data,
)


FEATURE_ROLES = {
    "student_id": "Identifier", "age": "Personal background", "gender": "Personal background",
    "cgpa": "Academic performance", "branch": "Academic background", "college_tier": "Academic background",
    "internships_count": "Career preparation", "projects_count": "Career preparation",
    "certifications_count": "Career preparation", "coding_skill_score": "Technical ability",
    "aptitude_score": "Aptitude and reasoning", "communication_skill_score": "Communication",
    "logical_reasoning_score": "Aptitude and reasoning", "hackathons_participated": "Career preparation",
    "github_repos": "Career preparation", "linkedin_connections": "Career preparation",
    "mock_interview_score": "Career preparation", "attendance_percentage": "Academic performance",
    "backlogs": "Academic performance", "extracurricular_score": "Personal development",
    "leadership_score": "Personal development", "volunteer_experience": "Personal development",
    "sleep_hours": "Personal habits", "study_hours_per_day": "Personal habits",
    "placement_status": "Prediction target", "salary_package_lpa": "Post-placement outcome",
}


def profile_data(frame):
    """Document each column and flag unusual numeric observations for review."""
    assert set(FEATURE_ROLES) == set(frame.columns)
    dictionary = []
    profile = []
    for column in frame.columns:
        role = "Identifier, excluded" if column == "student_id" else (
            "Post-placement outcome, excluded" if column == "salary_package_lpa" else
            "Target" if column == TARGET else "Predictor")
        dictionary.append({"column": column, "subject": FEATURE_ROLES[column], "model_role": role})
        series = frame[column]
        numeric = pd.api.types.is_numeric_dtype(series)
        low = high = flags = None
        if numeric:
            low, high = float(series.min()), float(series.max())
            if column != "student_id":
                q1, q3 = series.quantile([0.25, 0.75])
                spread = q3 - q1
                flags = int(((series < q1 - 1.5 * spread) | (series > q3 + 1.5 * spread)).sum())
        profile.append({"column": column, "dtype": str(series.dtype), "unique_values": int(series.nunique()),
                        "missing": int(series.isna().sum()), "minimum": low, "maximum": high, "iqr_flags": flags})
    pd.DataFrame(dictionary).to_csv(RESULTS / "data_dictionary.csv", index=False)
    pd.DataFrame(profile).to_csv(RESULTS / "data_profile.csv", index=False)
    bounds = {"age": (0, 120), "cgpa": (0, 10), "sleep_hours": (0, 24), "study_hours_per_day": (0, 24)}
    for column in ["coding_skill_score", "aptitude_score", "communication_skill_score", "logical_reasoning_score",
                   "mock_interview_score", "attendance_percentage", "extracurricular_score", "leadership_score"]:
        bounds[column] = (0, 100)
    for column in ["internships_count", "projects_count", "certifications_count", "hackathons_participated",
                   "github_repos", "linkedin_connections", "backlogs"]:
        bounds[column] = (0, None)
    checks = []
    for column, (low, high) in bounds.items():
        invalid = frame[column] < low
        if high is not None:
            invalid |= frame[column] > high
        checks.append({"column": column, "assumed_min": low, "assumed_max": high,
                       "outside_bounds": int(invalid.sum())})
    pd.DataFrame(checks).to_csv(RESULTS / "range_checks.csv", index=False)


def markdown_table(frame):
    def cell(value):
        if isinstance(value, (float, np.floating)):
            return f"{value:.3f}"
        return str(value).replace("|", "/").replace("\n", " ")
    header = "| " + " | ".join(map(str, frame.columns)) + " |"
    rule = "| " + " | ".join(["---"] * len(frame.columns)) + " |"
    rows = ["| " + " | ".join(cell(v) for v in row) + " |" for row in frame.itertuples(index=False, name=None)]
    return "\n".join([header, rule, *rows])


def extra_analysis(frame, summary):
    y = frame[TARGET].map(LABELS)
    profile_data(frame)
    matrix = frame[NUMERICAL].corr()
    matrix.to_csv(RESULTS / "numeric_correlation_matrix.csv", float_format="%.6f")
    pairs = []
    for index, first in enumerate(matrix.columns):
        for second in matrix.columns[index + 1:]:
            value = float(matrix.loc[first, second])
            pairs.append({"feature_1": first, "feature_2": second, "correlation": value,
                          "absolute_correlation": abs(value)})
    pd.DataFrame(pairs).sort_values("absolute_correlation", ascending=False).to_csv(
        RESULTS / "numeric_correlation_pairs.csv", index=False, float_format="%.6f"
    )
    numerical = frame[NUMERICAL].copy()
    numerical["placement"] = y.map({0: "Not Placed", 1: "Placed"})
    means = numerical.groupby("placement")[NUMERICAL].mean().T.rename_axis("feature").reset_index()
    means.to_csv(RESULTS / "numeric_by_status.csv", index=False, float_format="%.4f")

    features = ["cgpa", "internships_count", "projects_count", "certifications_count", "coding_skill_score",
                "aptitude_score", "communication_skill_score", "logical_reasoning_score", "mock_interview_score",
                "attendance_percentage", "backlogs", "hackathons_participated", "github_repos", "leadership_score",
                "extracurricular_score", "study_hours_per_day"]
    fig, axes = plt.subplots(4, 4, figsize=(17, 14))
    for ax, feature in zip(axes.flat, features):
        values = frame[feature]
        bins = pd.cut(values, bins=8, duplicates="drop") if values.nunique() > 15 else values
        rate = y.groupby(bins, observed=True).mean() * 100
        ax.plot(range(len(rate)), rate.values, marker="o", color="#327b86", linewidth=1.5)
        ax.set_xticks(range(len(rate)), [str(v) for v in rate.index], rotation=55, fontsize=7)
        ax.set_title(feature.replace("_", " "), fontsize=10)
        ax.set_ylim(0, 100)
        ax.grid(axis="y", alpha=0.2)
    fig.supylabel("Placed (%)")
    fig.suptitle("Placement rates by student characteristics", fontsize=16)
    fig.tight_layout(rect=(0.02, 0, 1, 0.97))
    fig.savefig(FIGURES / "10_numeric_relationships.png", dpi=150)
    plt.close(fig)

    panels = [
        ["cgpa", "internships_count", "projects_count", "certifications_count", "backlogs"],
        ["coding_skill_score", "aptitude_score", "communication_skill_score", "logical_reasoning_score", "mock_interview_score"],
        ["attendance_percentage", "hackathons_participated", "github_repos", "leadership_score", "extracurricular_score", "study_hours_per_day"],
    ]
    numeric_rows = []
    for number, panel in enumerate(panels, start=12):
        fig, axes = plt.subplots(2, 3, figsize=(10, 6.5))
        for ax, feature in zip(axes.flat, panel):
            values = frame[feature]
            if values.nunique() > 8:
                bins = pd.cut(values, bins=6, duplicates="drop")
                rate = y.groupby(bins, observed=True).mean() * 100
                counts = y.groupby(bins, observed=True).size()
                positions = [v.mid for v in rate.index]
            else:
                rate = y.groupby(values).mean() * 100
                counts = y.groupby(values).size()
                positions = list(rate.index)
            for label, pct in rate.items():
                numeric_rows.append({"feature": feature, "group": str(label), "students": int(counts.loc[label]),
                                     "placed_rate": float(pct / 100)})
            ax.plot(positions, rate.values, marker="o", color="#327b86")
            ax.set(title=feature.replace("_", " ").title(), ylim=(0, 100), ylabel="Placed (%)")
            ax.tick_params(axis="both", labelsize=8)
            ax.grid(axis="y", alpha=0.2)
        for ax in list(axes.flat)[len(panel):]:
            ax.set_visible(False)
        fig.tight_layout()
        fig.savefig(FIGURES / f"{number:02}_relationships.png", dpi=160)
        plt.close(fig)
    pd.DataFrame(numeric_rows).to_csv(RESULTS / "numeric_relationships.csv", index=False, float_format="%.6f")

    fig, axes = plt.subplots(2, 2, figsize=(12, 8))
    for ax, feature in zip(axes.flat, CATEGORICAL):
        rates = y.groupby(frame[feature]).mean() * 100
        ax.bar(rates.index.astype(str), rates.values, color="#327b86")
        ax.set(title=feature.replace("_", " "), ylabel="Placed (%)", ylim=(0, 100))
        ax.tick_params(axis="x", labelrotation=20)
    fig.suptitle("Placement rates by category")
    fig.tight_layout()
    fig.savefig(FIGURES / "11_category_relationships.png", dpi=150)
    plt.close(fig)

    _, x_test, _, y_test, _, _, _, _ = split_data(frame)
    bundle = joblib.load(RESULTS / "placement_model.joblib")
    estimator = bundle["model"].named_steps["model"]
    coefficients = pd.DataFrame(columns=["feature", "type", "coefficient", "absolute_coefficient"])
    if hasattr(estimator, "coef_"):
        names = bundle["model"].named_steps["preprocess"].get_feature_names_out()
        values = estimator.coef_[0]
        coefficients = pd.DataFrame({
            "feature": [name.split("__", 1)[-1] for name in names],
            "type": ["numeric" if name.startswith("numeric__") else "category indicator" for name in names],
            "coefficient": values, "absolute_coefficient": np.abs(values),
        }).sort_values("absolute_coefficient", ascending=False)
    coefficients.to_csv(RESULTS / "selected_model_coefficients.csv", index=False, float_format="%.6f")
    with threadpool_limits(limits=4):
        probabilities = bundle["model"].predict_proba(x_test)[:, 1]
    predicted = (probabilities > 0.5).astype(int)
    expected_matrix = np.array(summary["confusion_matrix"])
    actual_matrix = np.zeros((2, 2), dtype=int)
    np.add.at(actual_matrix, (y_test.to_numpy(), predicted), 1)
    if not np.array_equal(actual_matrix, expected_matrix):
        with threadpool_limits(limits=4):
            predicted = bundle["model"].predict(x_test)
    diagnostic = pd.DataFrame({"truth": y_test.to_numpy(), "prediction": predicted,
                               "probability": probabilities}, index=x_test.index)
    diagnostic["correct"] = diagnostic.truth == diagnostic.prediction
    slices = []
    for feature in ["cgpa", "coding_skill_score", "mock_interview_score", "backlogs", "internships_count", "branch", "college_tier"]:
        values = x_test[feature]
        groups = pd.qcut(values, q=5, duplicates="drop") if feature in NUMERICAL and values.nunique() > 10 else values
        for label, idx in groups.groupby(groups, observed=True).groups.items():
            part = diagnostic.loc[idx]
            slices.append({"feature": feature, "group": str(label), "students": len(part),
                           "placed_rate": part.truth.mean(), "accuracy": part.correct.mean()})
    pd.DataFrame(slices).to_csv(RESULTS / "error_slices.csv", index=False, float_format="%.6f")
    confidence = np.maximum(probabilities, 1 - probabilities)
    diagnostic["confidence_band"] = pd.cut(confidence, [0.499999, 0.55, 0.60, 0.70, 0.80, 1.000001], include_lowest=True)
    bands = diagnostic.groupby("confidence_band", observed=True).agg(students=("correct", "size"), accuracy=("correct", "mean"))
    bands.to_csv(RESULTS / "confidence_bands.csv", float_format="%.6f")
    quality = {"brier_score": float(brier_score_loss(y_test, probabilities)),
               "roc_auc": float(roc_auc_score(y_test, probabilities))}
    (RESULTS / "probability_metrics.json").write_text(json.dumps(quality, indent=2), encoding="utf-8")
    return quality


def build():
    summary = json.loads((RESULTS / "experiment_summary.json").read_text(encoding="utf-8"))
    frame = load_data()
    with threadpool_limits(limits=4):
        quality = extra_analysis(frame, summary)
    metrics = pd.read_csv(RESULTS / "test_metrics.csv")
    validation = pd.read_csv(RESULTS / "validation_metrics.csv")
    correlations = pd.read_csv(RESULTS / "correlations.csv")
    importance = pd.read_csv(RESULTS / "forest_importance.csv")
    corr_index = correlations.set_index("feature")["correlation"]
    strongest_pair = pd.read_csv(RESULTS / "numeric_correlation_pairs.csv").iloc[0]
    importance_index = importance.set_index("feature")["importance"]
    correlation_features = ["cgpa", "coding_skill_score", "aptitude_score", "communication_skill_score",
                            "logical_reasoning_score", "mock_interview_score", "internships_count", "projects_count",
                            "backlogs", "attendance_percentage", "study_hours_per_day"]
    correlation_requested = correlations[correlations.feature.isin(correlation_features)][["feature", "correlation"]]
    range_checks = pd.read_csv(RESULTS / "range_checks.csv")
    outside_bounds = int(range_checks.outside_bounds.sum())
    requested_features = ["cgpa", "coding_skill_score", "aptitude_score", "communication_skill_score",
                          "internships_count", "projects_count", "mock_interview_score", "backlogs",
                          "college_tier", "certifications_count"]
    importance_requested = importance[importance.feature.isin(requested_features)]
    coefficients = pd.read_csv(RESULTS / "selected_model_coefficients.csv")
    numeric_coefficients = coefficients[coefficients["type"] == "numeric"].head(5)
    coefficient_section = "The selected model does not expose linear coefficients."
    if not numeric_coefficients.empty:
        terms = ", ".join(f"{row.feature.replace('_', ' ')} ({row.coefficient:+.3f})"
                          for row in numeric_coefficients.itertuples())
        coefficient_section = (f"For the selected linear model, the largest absolute numeric coefficients were {terms}. "
                               "Each coefficient is a change in log odds for a one-standard-deviation increase, "
                               "holding the other encoded inputs fixed. These associations do not establish cause.")
    categories = pd.read_csv(RESULTS / "category_rates.csv")
    slices = pd.read_csv(RESULTS / "error_slices.csv")
    bands = pd.read_csv(RESULTS / "confidence_bands.csv")
    cm = summary["confusion_matrix"]
    original = summary["original_test_metrics"]
    tuned = summary["tuned_test_metrics"]
    baseline = cm[1][0] + cm[1][1]
    baseline = baseline / sum(sum(row) for row in cm)
    selected = summary["selected_model"]
    largest = slices[slices.students >= 300].sort_values("accuracy").iloc[0]
    delta = tuned["macro_f1"] - original["macro_f1"]
    comparison = "increased" if delta > 0 else "decreased" if delta < 0 else "was unchanged"
    scaling_path = RESULTS / "scaling_comparison.csv"
    scaling_section = ""
    if scaling_path.exists():
        scaling = pd.read_csv(scaling_path)
        knn = scaling[scaling.model == "K-Nearest Neighbors"].iloc[0]
        scaling_section = (f"\nIn the validation-only comparison, KNN macro F1 was {knn.scaled_macro_f1:.4f} with scaling "
                           f"and {knn.unscaled_macro_f1:.4f} without scaling. A convergence warning limits interpretation "
                           "of the affected unscaled fit.\n\n" + markdown_table(scaling) + "\n")
    display_metrics = metrics[["model", "accuracy", "precision_not_placed", "recall_not_placed", "f1_not_placed",
                               "precision_placed", "recall_placed", "f1_placed", "macro_f1"]].copy()
    text = f"""# Student Placement Prediction System

## Project report

The project estimates whether a student will be placed using information available before the placement decision. It compares four classifiers and provides a local interface for exploring the selected model. The estimates are uncertain and should be used for supportive discussion.

## Results at a glance

The validation-selected {selected} model achieved **{tuned['accuracy']:.2%} accuracy**, **{tuned['macro_f1']:.3f} macro F1** and **{tuned['recall_not_placed']:.2%} recall for Not Placed** on the holdout. Always predicting Placed would achieve {baseline:.2%} accuracy on this split. The low recall for Not Placed limits the model's usefulness for identifying students who may need support.

## Task 1 · Dataset overview

The CSV contains **{summary['data_checks']['rows']:,} rows and {summary['data_checks']['columns']} columns**. The target is `placement_status`, with {summary['data_checks']['placed']:,} Placed and {summary['data_checks']['not_placed']:,} Not Placed records. A sample of the first, last and random rows appears in the notebook. Inputs cover academics, skills, experience and personal characteristics. The role of every column is listed in `results/data_dictionary.csv`.

## Task 2 · Inspection

The dataset has {summary['data_checks']['missing_cells']} missing cells, {summary['data_checks']['duplicate_rows']} duplicate rows and {summary['data_checks']['duplicate_ids']} duplicate student IDs. The class split is {summary['data_checks']['placed']/summary['data_checks']['rows']:.2%} Placed and {summary['data_checks']['not_placed']/summary['data_checks']['rows']:.2%} Not Placed. The classes are reasonably close in size. A classifier that always predicts Placed would achieve about {baseline:.2%} accuracy on the test set.

![Placement status distribution](results/figures/01_status.png)

Column types, distinct-value counts, missing counts and numeric ranges are in `results/data_profile.csv`. Descriptive statistics are in `results/data_summary.csv`. The near-balanced classes make accuracy easier to interpret, while class-specific recall still matters for identifying unplaced students.

## Task 3 · Cleaning and preprocessing

The loader checks the expected columns, missing values, duplicate records, duplicate IDs, target labels and finite numeric inputs. Range checks found {outside_bounds} values outside the assumed bounds in `results/range_checks.csv`. The assumptions include a 0–10 CGPA scale and 0–100 skill and attendance scales. `results/data_profile.csv` also flags values beyond 1.5 times the interquartile range for review. Such flags can reflect valid rare observations. No rows were removed. The source is preserved. Numerical features are standardized within the training pipeline and categorical features are one-hot encoded. The identifier and salary are excluded from model inputs.

## Task 4 · Exploratory analysis

The panels show observed placement rates across values or intervals for academic, skill and experience features. The category chart compares gender, branch, college tier and volunteering. Rates use the full dataset for description. Differences can be small and should be read alongside group sizes in `results/category_rates.csv` and `results/numeric_relationships.csv`.

In the supplied records, placement rates generally rise with internship count and fall as backlogs increase. Coding, aptitude, communication, reasoning and interview scores show smaller positive relationships with placement. CGPA has a weak linear relationship in these records. The categorical placement rates are similar across the observed gender, branch, college tier and volunteer groups. Rare values can produce unstable rates.

![Numeric relationships](results/figures/10_numeric_relationships.png)

![Categorical relationships](results/figures/11_category_relationships.png)

## Task 5 · Correlation

Pearson correlations use 1 for Placed and 0 for Not Placed. The requested numeric features are ordered by absolute correlation below. The signs agree with the broad placement-rate patterns for internships and backlogs. Attendance and study hours have little linear association. Small correlations suggest limited individual linear association. Interactions and nonlinear relationships require model evaluation, and correlation does not establish causation.

The numeric input-to-input matrix is in `results/numeric_correlation_matrix.csv`. The strongest absolute pair was `{strongest_pair['feature_1']}` and `{strongest_pair['feature_2']}` with a correlation of {strongest_pair['correlation']:.3f}. Even this pair has little linear association. The pairs are ranked in `results/numeric_correlation_pairs.csv`.

{markdown_table(correlation_requested)}

![Numeric correlations](results/figures/02_correlations.png)

## Task 6 · Categorical features

Many estimators require numeric inputs. One-hot encoding creates a binary indicator for each observed category without imposing an order on branches or genders. Branch and college-tier rates vary only slightly in the table. The volunteer groups also have nearly identical placement rates. These rates describe the supplied records and do not establish effects of group membership.

{markdown_table(categories[['feature', 'category', 'students', 'placed_rate']])}

## Task 7 · Inputs and target

The model uses {len(FEATURES)} input columns. `placement_status` is mapped to 0 for Not Placed and 1 for Placed. `student_id` is an identifier. `salary_package_lpa` is excluded because the salary is known after placement and would reveal the outcome. Including the target itself would also let the model copy the answer during evaluation.

## Task 8 · Training and testing

The stratified 80:20 split uses random seed 42. The training set has {summary['training_rows']:,} rows and the final test set has {summary['test_rows']:,}. Within the training set, {summary['fit_rows']:,} rows are used to fit candidates and {summary['validation_rows']:,} for validation. This keeps the final test set out of model selection. Overfitting occurs when a model learns patterns that do not generalize to new students.

## Task 9 · Encoding and scaling

The preprocessing pipeline fits one-hot encoding and standard scaling on training data. CGPA ranges from {frame.cgpa.min():.1f} to {frame.cgpa.max():.1f}, while LinkedIn connections range from {frame.linkedin_connections.min():.0f} to {frame.linkedin_connections.max():.0f}. Without scaling, large numeric ranges can dominate distance calculations. Standard scaling gives numeric columns comparable scales. It matters especially for distance-based KNN and the linear SVM, and can help logistic regression. Trees generally do not require scaling.
{scaling_section}

## Task 10 · Model training

- Logistic regression estimates class probabilities from a linear combination of inputs.
- Random forest combines predictions from many decision trees.
- The support vector machine uses a linear decision boundary with sigmoid probability calibration.
- K-nearest neighbors predicts from the labels of nearby training examples.

The candidates were ranked by validation macro F1, with Not Placed recall used to break ties.

{markdown_table(validation[['model', 'accuracy', 'recall_not_placed', 'macro_f1']])}

## Task 11 · Evaluation

The table reports the final holdout results after each original model was fitted on the full training set. The tuned model is shown separately. Macro F1 gives equal weight to the two class F1 scores. Precision measures how often a predicted class is correct, and recall measures how many members of that class were found. Accuracy alone can hide poor recall for students needing support.

{markdown_table(display_metrics)}

![Model comparison](results/figures/07_model_comparison.png)

## Task 12 · Confusion matrix

The tuned model correctly identified {cm[0][0]:,} Not Placed and {cm[1][1]:,} Placed students. With Placed treated as positive, the {cm[0][1]:,} Not Placed students predicted Placed are false positives. The {cm[1][0]:,} Placed students predicted Not Placed are false negatives. False positives can leave a student without support. False negatives may cause unnecessary concern. A department prioritizing outreach to unplaced students may place more weight on reducing false positives while considering the cost of additional outreach.

![Confusion matrix](results/figures/08_confusion_matrix.png)

## Task 13 · Feature importance

The random forest's impurity importance is summed across encoded columns belonging to each original feature. It describes how the forest used inputs. It can favor features with many possible split points and does not measure causal effects. The table compares the features named in the assignment, ordered by forest importance. All features appear in `results/forest_importance.csv`.

Coding and mock interview scores have positive placement correlations of {corr_index['coding_skill_score']:.3f} and {corr_index['mock_interview_score']:.3f}, and rank highly in the forest. Backlogs have the strongest absolute numeric correlation at {corr_index['backlogs']:.3f}, yet their forest importance is {importance_index['backlogs']:.3f}. CGPA has a weak correlation of {corr_index['cgpa']:.3f} and a forest importance of {importance_index['cgpa']:.3f}. The measures describe different aspects of the data and need not rank features identically.

{markdown_table(importance_requested)}

![Forest importance](results/figures/09_importance.png)

## Task 14 · Model improvement

The validation-selected model was {selected}. After tuning, test macro F1 {comparison} from {original['macro_f1']:.4f} to {tuned['macro_f1']:.4f}, a change of {delta:+.4f}. This single split does not establish that the difference will repeat on new data. Greater complexity can fit noise.

## Task 15 · Hyperparameter tuning

Three-fold stratified cross-validation optimized macro F1 on {summary['tuning_sample_size']:,} training-only rows. The best parameters were `{json.dumps(summary['tuning_parameters'])}` and the best mean cross-validation macro F1 was **{summary['tuning_cv_macro_f1']:.4f}**. The chosen configuration was refitted on all training rows. See `results/tuning_results.csv` for the search results.

## Task 16 · Prediction interface

Run `python -m streamlit run app.py` from the project folder. Enter a student's pre-placement details and submit the form. The interface returns a predicted status, estimated placement probability and a probability category. The fitted preprocessing pipeline is reused for each prediction.

## Task 17 · Placement risk analysis

The interface labels probabilities of at least 70% High, 40% to below 70% Moderate, and below 40% Low. These are display thresholds chosen for this prototype. It compares individual inputs with the training median or most common category to show changes in the estimate. The preparation ideas are general suggestions. Neither the comparisons nor the suggestions establish causation.

## Task 18 · Final model analysis

On the holdout set, the tuned model's ROC AUC was {quality['roc_auc']:.3f} and Brier score was {quality['brier_score']:.3f}. The Brier score is the mean squared probability error, with lower values better. Probability estimates require calibration checks on independent data.

{coefficient_section} The encoded coefficients are listed in `results/selected_model_coefficients.csv`.

Among the examined slices with at least 300 students, the lowest observed accuracy was {largest['accuracy']:.2%} for `{largest['feature']}` in group `{largest['group']}` ({int(largest['students']):,} students). This is a descriptive comparison across several slices. Small differences may reflect sampling variation. Full slice results are in `results/error_slices.csv`, and confidence-band accuracy is shown below.

{markdown_table(bands)}

Performance by category is in `results/test_group_metrics.csv`. Demographic inputs are included for this assignment's encoding exercise. Before real use, assess fairness, consider removing sensitive attributes, validate across institutions and time periods, and involve people in decisions affecting students. The origin and representativeness of the supplied data are not established.

## Task 19 · Conclusion

The project checked and cleaned the data, explored relationships, encoded categories and scaled numerical inputs. Four models were compared using accuracy, precision, recall, F1 and the confusion matrix. Forest importance and the selected model's coefficients helped describe predictive relationships. The selected {selected} model was tuned using cross-validation and evaluated on a held-out set. The local interface demonstrates how a new record can be scored. The observed results and limitations should guide any further validation. Placement estimates should never be treated as a guarantee or used alone to determine a student's opportunities.
"""
    (ROOT / "Project Report.md").write_text(text, encoding="utf-8")
    print("Report and additional analysis saved.", flush=True)


if __name__ == "__main__":
    build()
