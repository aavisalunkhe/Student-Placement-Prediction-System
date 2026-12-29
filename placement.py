"""Student placement classification, evaluation and prediction utilities."""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path

import joblib
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.calibration import CalibratedClassifierCV
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    precision_recall_fscore_support,
)
from sklearn.model_selection import GridSearchCV, StratifiedKFold, train_test_split
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.svm import LinearSVC
from threadpoolctl import threadpool_limits


ROOT = Path(__file__).resolve().parent
DATA = ROOT / "student_placement_prediction_dataset_2026.csv"
RESULTS = ROOT / "results"
FIGURES = RESULTS / "figures"
SEED = 42
TARGET = "placement_status"
LABELS = {"Not Placed": 0, "Placed": 1}
CATEGORICAL = ["gender", "branch", "college_tier", "volunteer_experience"]
NUMERICAL = [
    "age", "cgpa", "internships_count", "projects_count", "certifications_count",
    "coding_skill_score", "aptitude_score", "communication_skill_score",
    "logical_reasoning_score", "hackathons_participated", "github_repos",
    "linkedin_connections", "mock_interview_score", "attendance_percentage", "backlogs",
    "extracurricular_score", "leadership_score", "sleep_hours", "study_hours_per_day",
]
FEATURES = NUMERICAL + CATEGORICAL
MODEL_NAMES = ["Logistic Regression", "Random Forest", "Support Vector Machine", "K-Nearest Neighbors"]


def load_data(path=DATA):
    """Load and validate the source without altering it."""
    frame = pd.read_csv(path)
    expected = set(FEATURES + ["student_id", TARGET, "salary_package_lpa"])
    if set(frame.columns) != expected:
        raise ValueError(f"Unexpected columns. Missing {expected - set(frame.columns)}, extra {set(frame.columns) - expected}")
    if frame.isna().any().any():
        raise ValueError("Missing values found. Review them before running the model.")
    if frame.duplicated().any() or frame["student_id"].duplicated().any():
        raise ValueError("Duplicate records or student IDs found. Review them before training.")
    if not frame[TARGET].isin(LABELS).all():
        raise ValueError("Unexpected placement status.")
    for column in NUMERICAL:
        if not pd.api.types.is_numeric_dtype(frame[column]) or not np.isfinite(frame[column]).all():
            raise ValueError(f"Invalid numerical column {column}.")
    return frame


def split_data(frame):
    """Keep a final 20% test set and a validation set inside the 80% training set."""
    x = frame[FEATURES].copy()
    y = frame[TARGET].map(LABELS).astype(int)
    x_train, x_test, y_train, y_test = train_test_split(
        x, y, test_size=0.2, stratify=y, random_state=SEED
    )
    x_fit, x_val, y_fit, y_val = train_test_split(
        x_train, y_train, test_size=0.2, stratify=y_train, random_state=SEED
    )
    return x_train, x_test, y_train, y_test, x_fit, x_val, y_fit, y_val


def make_pipeline(name):
    """Create preprocessing fitted only on training data and a classifier."""
    preprocessing = ColumnTransformer(
        [("numeric", StandardScaler(), NUMERICAL),
         ("category", OneHotEncoder(handle_unknown="ignore", sparse_output=False), CATEGORICAL)],
        sparse_threshold=0,
    )
    estimators = {
        "Logistic Regression": LogisticRegression(max_iter=1500, random_state=SEED),
        "Random Forest": RandomForestClassifier(
            n_estimators=120, max_depth=16, min_samples_leaf=5, n_jobs=4, random_state=SEED
        ),
        "Support Vector Machine": CalibratedClassifierCV(
            LinearSVC(dual="auto", max_iter=10000, random_state=SEED), cv=3
        ),
        "K-Nearest Neighbors": KNeighborsClassifier(n_neighbors=21, weights="distance", n_jobs=4),
    }
    return Pipeline([("preprocess", preprocessing), ("model", estimators[name])])


def metric_row(name, truth, predictions):
    precision, recall, f1, _ = precision_recall_fscore_support(
        truth, predictions, labels=[0, 1], zero_division=0
    )
    return {
        "model": name, "accuracy": float(accuracy_score(truth, predictions)),
        "precision_not_placed": float(precision[0]), "recall_not_placed": float(recall[0]),
        "f1_not_placed": float(f1[0]), "precision_placed": float(precision[1]),
        "recall_placed": float(recall[1]), "f1_placed": float(f1[1]),
        "macro_f1": float(np.mean(f1)),
    }


def save_table(table, filename):
    table.to_csv(RESULTS / filename, index=False, float_format="%.6f")


def draw_bar(labels, values, title, xlabel, ylabel, filename):
    fig, ax = plt.subplots(figsize=(9, 5))
    ax.bar(labels, values, color="#327b86")
    ax.set(title=title, xlabel=xlabel, ylabel=ylabel)
    ax.tick_params(axis="x", labelrotation=25)
    fig.tight_layout()
    fig.savefig(FIGURES / filename, dpi=150)
    plt.close(fig)


def explore(frame):
    """Write data checks, descriptive tables and exploratory figures."""
    RESULTS.mkdir(exist_ok=True)
    FIGURES.mkdir(exist_ok=True)
    y = frame[TARGET].map(LABELS)
    checks = {
        "rows": len(frame), "columns": len(frame.columns),
        "missing_cells": int(frame.isna().sum().sum()),
        "duplicate_rows": int(frame.duplicated().sum()),
        "duplicate_ids": int(frame.student_id.duplicated().sum()),
        "placed": int(y.sum()), "not_placed": int((y == 0).sum()),
    }
    (RESULTS / "data_checks.json").write_text(json.dumps(checks, indent=2), encoding="utf-8")
    frame.describe(include="all").transpose().to_csv(RESULTS / "data_summary.csv")
    pd.DataFrame({"column": frame.columns, "dtype": frame.dtypes.astype(str).values,
                  "missing": frame.isna().sum().values}).to_csv(RESULTS / "column_types.csv", index=False)
    correlations = frame[NUMERICAL].corrwith(y).rename("correlation").rename_axis("feature").reset_index()
    correlations["absolute_correlation"] = correlations.correlation.abs()
    correlations = correlations.sort_values("absolute_correlation", ascending=False)
    save_table(correlations, "correlations.csv")
    cat_tables = []
    for column in CATEGORICAL:
        table = pd.DataFrame({"students": y.groupby(frame[column]).size(),
                              "placed_rate": y.groupby(frame[column]).mean()})
        table.index.name = "category"
        table = table.reset_index()
        table.insert(0, "feature", column)
        cat_tables.append(table)
    categories = pd.concat(cat_tables, ignore_index=True)
    save_table(categories, "category_rates.csv")
    draw_bar(["Not Placed", "Placed"], [checks["not_placed"], checks["placed"]],
             "Placement status distribution", "Status", "Students", "01_status.png")
    top = correlations.head(12).iloc[::-1]
    fig, ax = plt.subplots(figsize=(9, 6))
    ax.barh(top.feature, top.correlation, color="#327b86")
    ax.axvline(0, color="#555555", linewidth=0.8)
    ax.set(title="Strongest numeric correlations with placement", xlabel="Pearson correlation")
    fig.tight_layout()
    fig.savefig(FIGURES / "02_correlations.png", dpi=150)
    plt.close(fig)
    for column, filename in [("cgpa", "03_cgpa.png"), ("internships_count", "04_internships.png"),
                              ("backlogs", "05_backlogs.png"), ("mock_interview_score", "06_interview.png")]:
        series = frame[column]
        bins = pd.cut(series, bins=10, duplicates="drop") if series.nunique() > 15 else series
        rates = y.groupby(bins, observed=True).mean()
        draw_bar([str(v) for v in rates.index], rates.values * 100,
                 f"Placement rate by {column.replace('_', ' ')}", column.replace("_", " "),
                 "Placed (%)", filename)
    return checks


def tune_model(name, x_fit, y_fit):
    """Tune on a stratified training-only sample with three-fold cross-validation."""
    if len(x_fit) > 20000:
        x_tune, _, y_tune, _ = train_test_split(
            x_fit, y_fit, train_size=20000, stratify=y_fit, random_state=SEED
        )
    else:
        x_tune, y_tune = x_fit, y_fit
    grids = {
        "Logistic Regression": {"model__C": [0.1, 1.0, 10.0]},
        "Random Forest": {"model__max_depth": [10, 18], "model__min_samples_leaf": [3, 10]},
        "Support Vector Machine": {"model__estimator__C": [0.1, 1.0, 10.0]},
        "K-Nearest Neighbors": {"model__n_neighbors": [7, 21, 51], "model__weights": ["uniform", "distance"]},
    }
    cv = StratifiedKFold(n_splits=3, shuffle=True, random_state=SEED)
    search = GridSearchCV(make_pipeline(name), grids[name], scoring="f1_macro", cv=cv,
                          n_jobs=1, refit=False, return_train_score=False, error_score="raise")
    search.fit(x_tune, y_tune)
    table = pd.DataFrame(search.cv_results_)[["params", "mean_test_score", "std_test_score", "rank_test_score"]]
    table["params"] = table["params"].apply(json.dumps)
    save_table(table, "tuning_results.csv")
    return search.best_params_, float(search.best_score_), len(x_tune)


def forest_importance(pipeline):
    """Aggregate one-hot importance back to each original input column."""
    preprocessing = pipeline.named_steps["preprocess"]
    values = pipeline.named_steps["model"].feature_importances_
    names = list(NUMERICAL)
    encoder = preprocessing.named_transformers_["category"]
    for column, categories in zip(CATEGORICAL, encoder.categories_):
        names.extend([column] * len(categories))
    result = pd.DataFrame({"feature": names, "importance": values})
    return result.groupby("feature", as_index=False).importance.sum().sort_values("importance", ascending=False)


def train():
    """Run the complete experiment. The test set is used only after selection and tuning."""
    frame = load_data()
    checks = explore(frame)
    x_train, x_test, y_train, y_test, x_fit, x_val, y_fit, y_val = split_data(frame)
    print(f"Data checked: {checks['rows']} rows. Training {len(x_train)}, test {len(x_test)}.", flush=True)
    validation = []
    for name in MODEL_NAMES:
        print(f"Training validation candidate: {name}", flush=True)
        candidate = make_pipeline(name).fit(x_fit, y_fit)
        validation.append(metric_row(name, y_val, candidate.predict(x_val)))
        del candidate
    validation_table = pd.DataFrame(validation).sort_values(["macro_f1", "recall_not_placed"], ascending=False)
    save_table(validation_table, "validation_metrics.csv")
    selected = str(validation_table.iloc[0].model)
    print(f"Selected on validation macro F1: {selected}. Tuning parameters.", flush=True)
    params, cv_score, tune_n = tune_model(selected, x_fit, y_fit)
    print(f"Best cross-validation macro F1: {cv_score:.4f}; parameters: {params}", flush=True)
    rows = []
    forest = None
    for name in MODEL_NAMES:
        print(f"Refitting and evaluating on the held-out test set: {name}", flush=True)
        model = make_pipeline(name).fit(x_train, y_train)
        predictions = model.predict(x_test)
        rows.append(metric_row(name, y_test, predictions))
        if name == "Random Forest":
            forest = model
        else:
            del model
    print("Fitting tuned model on the full training set.", flush=True)
    final_model = make_pipeline(selected).set_params(**params).fit(x_train, y_train)
    final_predictions = final_model.predict(x_test)
    final_metrics = metric_row(selected + " (tuned)", y_test, final_predictions)
    rows.append(final_metrics)
    metrics = pd.DataFrame(rows)
    save_table(metrics, "test_metrics.csv")
    matrix = confusion_matrix(y_test, final_predictions, labels=[0, 1])
    pd.DataFrame(matrix, index=["Actual Not Placed", "Actual Placed"],
                 columns=["Predicted Not Placed", "Predicted Placed"]).to_csv(RESULTS / "confusion_matrix.csv")
    fig, ax = plt.subplots(figsize=(6, 5))
    ax.imshow(matrix, cmap="Blues")
    ax.set_xticks([0, 1], ["Not Placed", "Placed"])
    ax.set_yticks([0, 1], ["Not Placed", "Placed"])
    ax.set(xlabel="Predicted status", ylabel="Actual status", title="Tuned model confusion matrix")
    for (i, j), value in np.ndenumerate(matrix):
        ax.text(j, i, str(value), ha="center", va="center", color="white" if value > matrix.max() / 2 else "black")
    fig.tight_layout()
    fig.savefig(FIGURES / "08_confusion_matrix.png", dpi=150)
    plt.close(fig)
    importance = forest_importance(forest)
    save_table(importance, "forest_importance.csv")
    top = importance.head(12).iloc[::-1]
    fig, ax = plt.subplots(figsize=(9, 6))
    ax.barh(top.feature, top.importance, color="#327b86")
    ax.set(title="Random forest feature importance", xlabel="Aggregated impurity importance")
    fig.tight_layout()
    fig.savefig(FIGURES / "09_importance.png", dpi=150)
    plt.close(fig)
    fig, ax = plt.subplots(figsize=(9, 5))
    ax.barh(metrics.model, metrics.macro_f1, color="#327b86")
    ax.set(title="Held-out test performance", xlabel="Macro F1", xlim=(0, 1))
    fig.tight_layout()
    fig.savefig(FIGURES / "07_model_comparison.png", dpi=150)
    plt.close(fig)
    group_rows = []
    for column in CATEGORICAL:
        for category in sorted(x_test[column].unique()):
            mask = x_test[column] == category
            group = metric_row(str(category), y_test.loc[mask], final_predictions[mask.to_numpy()])
            group_rows.append({"feature": column, "category": category, "students": int(mask.sum()),
                               "placed_rate": float(y_test.loc[mask].mean()), **group})
    save_table(pd.DataFrame(group_rows), "test_group_metrics.csv")
    baseline = next(row for row in rows if row["model"] == selected)
    summary = {"selected_model": selected, "selection_metric": "validation macro F1",
               "tuning_parameters": params, "tuning_cv_macro_f1": cv_score,
               "tuning_sample_size": tune_n, "training_rows": len(x_train), "test_rows": len(x_test),
               "validation_rows": len(x_val), "fit_rows": len(x_fit),
               "original_test_metrics": baseline, "tuned_test_metrics": final_metrics,
               "confusion_matrix": matrix.tolist(), "data_checks": checks}
    (RESULTS / "experiment_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    joblib.dump({"model": final_model, "name": selected, "features": FEATURES,
                 "reference": {**{c: float(x_train[c].median()) for c in NUMERICAL},
                               **{c: str(x_train[c].mode().iloc[0]) for c in CATEGORICAL}},
                 "categories": {c: sorted(x_train[c].unique().tolist()) for c in CATEGORICAL},
                 "ranges": {c: [float(x_train[c].min()), float(x_train[c].max())] for c in NUMERICAL}},
                RESULTS / "placement_model.joblib", compress=3)
    print("Experiment complete. Results saved in results/.", flush=True)
    return summary


def placement_prediction(bundle, values):
    """Return a probability and single-feature changes against a typical training profile."""
    if set(values) != set(FEATURES):
        raise ValueError("Provide all expected input features.")
    row = pd.DataFrame([values], columns=FEATURES)
    probability = float(bundle["model"].predict_proba(row)[0, 1])
    effects = []
    for feature in FEATURES:
        comparison = row.copy()
        comparison.loc[0, feature] = bundle["reference"][feature]
        alternative = float(bundle["model"].predict_proba(comparison)[0, 1])
        effects.append({"feature": feature, "probability_change": probability - alternative})
    effects.sort(key=lambda item: abs(item["probability_change"]), reverse=True)
    category = "High" if probability >= 0.70 else "Moderate" if probability >= 0.40 else "Low"
    predicted_class = int(bundle["model"].predict(row)[0])
    return {"status": "Placed" if predicted_class == 1 else "Not Placed", "probability": probability,
            "category": category, "effects": effects}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Train and evaluate student placement classifiers.")
    parser.add_argument("--explore-only", action="store_true", help="Generate only data checks and exploratory results.")
    args = parser.parse_args()
    with threadpool_limits(limits=4):
        if args.explore_only:
            print(json.dumps(explore(load_data()), indent=2))
        else:
            train()
