# Student Placement Prediction System

## Project report

The project estimates whether a student will be placed using information available before the placement decision. It compares four classifiers and provides a local interface for exploring the selected model. The estimates are uncertain and should be used for supportive discussion.

## Results at a glance

The validation-selected Logistic Regression model achieved **57.00% accuracy**, **0.536 macro F1** and **32.81% recall for Not Placed** on the holdout. Always predicting Placed would achieve 54.46% accuracy on this split. The low recall for Not Placed limits the model's usefulness for identifying students who may need support.

## Task 1 · Dataset overview

The CSV contains **100,000 rows and 26 columns**. The target is `placement_status`, with 54,459 Placed and 45,541 Not Placed records. A sample of the first, last and random rows appears in the notebook. Inputs cover academics, skills, experience and personal characteristics. The role of every column is listed in `results/data_dictionary.csv`.

## Task 2 · Inspection

The dataset has 0 missing cells, 0 duplicate rows and 0 duplicate student IDs. The class split is 54.46% Placed and 45.54% Not Placed. The classes are reasonably close in size. A classifier that always predicts Placed would achieve about 54.46% accuracy on the test set.

![Placement status distribution](results/figures/01_status.png)

Column types, distinct-value counts, missing counts and numeric ranges are in `results/data_profile.csv`. Descriptive statistics are in `results/data_summary.csv`. The near-balanced classes make accuracy easier to interpret, while class-specific recall still matters for identifying unplaced students.

## Task 3 · Cleaning and preprocessing

The loader checks the expected columns, missing values, duplicate records, duplicate IDs, target labels and finite numeric inputs. Range checks found 0 values outside the assumed bounds in `results/range_checks.csv`. The assumptions include a 0–10 CGPA scale and 0–100 skill and attendance scales. `results/data_profile.csv` also flags values beyond 1.5 times the interquartile range for review. Such flags can reflect valid rare observations. No rows were removed. The source is preserved. Numerical features are standardized within the training pipeline and categorical features are one-hot encoded. The identifier and salary are excluded from model inputs.

## Task 4 · Exploratory analysis

The panels show observed placement rates across values or intervals for academic, skill and experience features. The category chart compares gender, branch, college tier and volunteering. Rates use the full dataset for description. Differences can be small and should be read alongside group sizes in `results/category_rates.csv` and `results/numeric_relationships.csv`.

In the supplied records, placement rates generally rise with internship count and fall as backlogs increase. Coding, aptitude, communication, reasoning and interview scores show smaller positive relationships with placement. CGPA has a weak linear relationship in these records. The categorical placement rates are similar across the observed gender, branch, college tier and volunteer groups. Rare values can produce unstable rates.

![Numeric relationships](results/figures/10_numeric_relationships.png)

![Categorical relationships](results/figures/11_category_relationships.png)

## Task 5 · Correlation

Pearson correlations use 1 for Placed and 0 for Not Placed. The requested numeric features are ordered by absolute correlation below. The signs agree with the broad placement-rate patterns for internships and backlogs. Attendance and study hours have little linear association. Small correlations suggest limited individual linear association. Interactions and nonlinear relationships require model evaluation, and correlation does not establish causation.

The numeric input-to-input matrix is in `results/numeric_correlation_matrix.csv`. The strongest absolute pair was `projects_count` and `leadership_score` with a correlation of -0.008. Even this pair has little linear association. The pairs are ranked in `results/numeric_correlation_pairs.csv`.

| feature | correlation |
| --- | --- |
| backlogs | -0.082 |
| internships_count | 0.063 |
| projects_count | 0.061 |
| coding_skill_score | 0.051 |
| mock_interview_score | 0.046 |
| logical_reasoning_score | 0.036 |
| communication_skill_score | 0.032 |
| aptitude_score | 0.032 |
| cgpa | 0.012 |
| attendance_percentage | -0.008 |
| study_hours_per_day | -0.001 |

![Numeric correlations](results/figures/02_correlations.png)

## Task 6 · Categorical features

Many estimators require numeric inputs. One-hot encoding creates a binary indicator for each observed category without imposing an order on branches or genders. Branch and college-tier rates vary only slightly in the table. The volunteer groups also have nearly identical placement rates. These rates describe the supplied records and do not establish effects of group membership.

| feature | category | students | placed_rate |
| --- | --- | --- | --- |
| gender | Female | 39972 | 0.544 |
| gender | Male | 60028 | 0.545 |
| branch | CSE | 34818 | 0.546 |
| branch | Civil | 10021 | 0.552 |
| branch | ECE | 14908 | 0.541 |
| branch | EEE | 10177 | 0.543 |
| branch | IT | 19999 | 0.543 |
| branch | Mechanical | 10077 | 0.541 |
| college_tier | Tier 1 | 20161 | 0.545 |
| college_tier | Tier 2 | 49955 | 0.543 |
| college_tier | Tier 3 | 29884 | 0.547 |
| volunteer_experience | No | 59963 | 0.544 |
| volunteer_experience | Yes | 40037 | 0.545 |

## Task 7 · Inputs and target

The model uses 23 input columns. `placement_status` is mapped to 0 for Not Placed and 1 for Placed. `student_id` is an identifier. `salary_package_lpa` is excluded because the salary is known after placement and would reveal the outcome. Including the target itself would also let the model copy the answer during evaluation.

## Task 8 · Training and testing

The stratified 80:20 split uses random seed 42. The training set has 80,000 rows and the final test set has 20,000. Within the training set, 64,000 rows are used to fit candidates and 16,000 for validation. This keeps the final test set out of model selection. Overfitting occurs when a model learns patterns that do not generalize to new students.

## Task 9 · Encoding and scaling

The preprocessing pipeline fits one-hot encoding and standard scaling on training data. CGPA ranges from 4.5 to 10.0, while LinkedIn connections range from 50 to 999. Without scaling, large numeric ranges can dominate distance calculations. Standard scaling gives numeric columns comparable scales. It matters especially for distance-based KNN and the linear SVM, and can help logistic regression. Trees generally do not require scaling.

In the validation-only comparison, KNN macro F1 was 0.5206 with scaling and 0.5060 without scaling. A convergence warning limits interpretation of the affected unscaled fit.

| model | scaled_macro_f1 | unscaled_macro_f1 | scaled_recall_not_placed | unscaled_recall_not_placed | convergence_warnings |
| --- | --- | --- | --- | --- | --- |
| Logistic Regression | 0.536 | 0.536 | 0.326 | 0.325 | 1 |
| Random Forest | 0.516 | 0.515 | 0.267 | 0.266 | 0 |
| Support Vector Machine | 0.535 | 0.535 | 0.322 | 0.321 | 0 |
| K-Nearest Neighbors | 0.521 | 0.506 | 0.373 | 0.357 | 0 |


## Task 10 · Model training

- Logistic regression estimates class probabilities from a linear combination of inputs.
- Random forest combines predictions from many decision trees.
- The support vector machine uses a linear decision boundary with sigmoid probability calibration.
- K-nearest neighbors predicts from the labels of nearby training examples.

The candidates were ranked by validation macro F1, with Not Placed recall used to break ties.

| model | accuracy | recall_not_placed | macro_f1 |
| --- | --- | --- | --- |
| Logistic Regression | 0.571 | 0.326 | 0.536 |
| Support Vector Machine | 0.572 | 0.322 | 0.535 |
| K-Nearest Neighbors | 0.540 | 0.373 | 0.521 |
| Random Forest | 0.566 | 0.267 | 0.516 |

## Task 11 · Evaluation

The table reports the final holdout results after each original model was fitted on the full training set. The tuned model is shown separately. Macro F1 gives equal weight to the two class F1 scores. Precision measures how often a predicted class is correct, and recall measures how many members of that class were found. Accuracy alone can hide poor recall for students needing support.

| model | accuracy | precision_not_placed | recall_not_placed | f1_not_placed | precision_placed | recall_placed | f1_placed | macro_f1 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Logistic Regression | 0.570 | 0.547 | 0.328 | 0.410 | 0.579 | 0.772 | 0.662 | 0.536 |
| Random Forest | 0.562 | 0.539 | 0.264 | 0.355 | 0.569 | 0.811 | 0.669 | 0.512 |
| Support Vector Machine | 0.570 | 0.546 | 0.323 | 0.406 | 0.578 | 0.776 | 0.663 | 0.534 |
| K-Nearest Neighbors | 0.540 | 0.494 | 0.376 | 0.427 | 0.565 | 0.677 | 0.616 | 0.521 |
| Logistic Regression (tuned) | 0.570 | 0.547 | 0.328 | 0.410 | 0.579 | 0.772 | 0.662 | 0.536 |

![Model comparison](results/figures/07_model_comparison.png)

## Task 12 · Confusion matrix

The tuned model correctly identified 2,988 Not Placed and 8,413 Placed students. With Placed treated as positive, the 6,120 Not Placed students predicted Placed are false positives. The 2,479 Placed students predicted Not Placed are false negatives. False positives can leave a student without support. False negatives may cause unnecessary concern. A department prioritizing outreach to unplaced students may place more weight on reducing false positives while considering the cost of additional outreach.

![Confusion matrix](results/figures/08_confusion_matrix.png)

## Task 13 · Feature importance

The random forest's impurity importance is summed across encoded columns belonging to each original feature. It describes how the forest used inputs. It can favor features with many possible split points and does not measure causal effects. The table compares the features named in the assignment, ordered by forest importance. All features appear in `results/forest_importance.csv`.

Coding and mock interview scores have positive placement correlations of 0.051 and 0.046, and rank highly in the forest. Backlogs have the strongest absolute numeric correlation at -0.082, yet their forest importance is 0.029. CGPA has a weak correlation of 0.012 and a forest importance of 0.060. The measures describe different aspects of the data and need not rank features identically.

| feature | importance |
| --- | --- |
| coding_skill_score | 0.073 |
| mock_interview_score | 0.070 |
| aptitude_score | 0.068 |
| communication_skill_score | 0.067 |
| cgpa | 0.060 |
| projects_count | 0.031 |
| backlogs | 0.029 |
| internships_count | 0.026 |
| certifications_count | 0.021 |
| college_tier | 0.019 |

![Forest importance](results/figures/09_importance.png)

## Task 14 · Model improvement

The validation-selected model was Logistic Regression. After tuning, test macro F1 was unchanged from 0.5359 to 0.5359, a change of +0.0000. This single split does not establish that the difference will repeat on new data. Greater complexity can fit noise.

## Task 15 · Hyperparameter tuning

Three-fold stratified cross-validation optimized macro F1 on 20,000 training-only rows. The best parameters were `{"model__C": 10.0}` and the best mean cross-validation macro F1 was **0.5332**. The chosen configuration was refitted on all training rows. See `results/tuning_results.csv` for the search results.

## Task 16 · Prediction interface

Run `python -m streamlit run app.py` from the project folder. Enter a student's pre-placement details and submit the form. The interface returns a predicted status, estimated placement probability and a probability category. The fitted preprocessing pipeline is reused for each prediction.

## Task 17 · Placement risk analysis

The interface labels probabilities of at least 70% High, 40% to below 70% Moderate, and below 40% Low. These are display thresholds chosen for this prototype. It compares individual inputs with the training median or most common category to show changes in the estimate. The preparation ideas are general suggestions. Neither the comparisons nor the suggestions establish causation.

## Task 18 · Final model analysis

On the holdout set, the tuned model's ROC AUC was 0.585 and Brier score was 0.242. The Brier score is the mean squared probability error, with lower values better. Probability estimates require calibration checks on independent data.

For the selected linear model, the largest absolute numeric coefficients were backlogs (-0.173), internships count (+0.128), projects count (+0.126), coding skill score (+0.106), mock interview score (+0.094). Each coefficient is a change in log odds for a one-standard-deviation increase, holding the other encoded inputs fixed. These associations do not establish cause. The encoded coefficients are listed in `results/selected_model_coefficients.csv`.

Among the examined slices with at least 300 students, the lowest observed accuracy was 54.51% for `backlogs` in group `1` (6,070 students). This is a descriptive comparison across several slices. Small differences may reflect sampling variation. Full slice results are in `results/error_slices.csv`, and confidence-band accuracy is shown below.

| confidence_band | students | accuracy |
| --- | --- | --- |
| (0.499, 0.55] | 7913 | 0.524 |
| (0.55, 0.6] | 6493 | 0.564 |
| (0.6, 0.7] | 5236 | 0.636 |
| (0.7, 0.8] | 355 | 0.730 |
| (0.8, 1.0] | 3 | 0.667 |

Performance by category is in `results/test_group_metrics.csv`. Demographic inputs are included for this assignment's encoding exercise. Before real use, assess fairness, consider removing sensitive attributes, validate across institutions and time periods, and involve people in decisions affecting students. The origin and representativeness of the supplied data are not established.

## Task 19 · Conclusion

The project checked and cleaned the data, explored relationships, encoded categories and scaled numerical inputs. Four models were compared using accuracy, precision, recall, F1 and the confusion matrix. Forest importance and the selected model's coefficients helped describe predictive relationships. The selected Logistic Regression model was tuned using cross-validation and evaluated on a held-out set. The local interface demonstrates how a new record can be scored. The observed results and limitations should guide any further validation. Placement estimates should never be treated as a guarantee or used alone to determine a student's opportunities.
