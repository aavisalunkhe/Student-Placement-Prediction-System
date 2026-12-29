# Student Placement Prediction System

This project explores a 100,000-row student dataset, compares four classifiers, tunes the selected model and provides a local prediction interface.

## Project files

- `Student Placement Prediction System.docx` contains the assignment brief.
- `student_placement_prediction_dataset_2026.csv` is the original dataset.
- `Placement Prediction.ipynb` contains the guided analysis and saved results.
- `Project Report.md` summarizes the methods, findings and limitations.
- `Student Placement Project Report.docx` is the Word version of the report.
- `placement.py` contains the reproducible data, training and prediction code.
- `app.py` provides the local prediction interface.
- `results/` contains tables, figures, the experiment summary and the trained model.

## Run locally

Use Python 3.12 in a virtual environment and install the dependencies.

```powershell
python -m pip install -r requirements.txt
python placement.py
python scaling_study.py
python build_report.py
python build_word_report.py
python build_notebook.py --execute
python -m streamlit run app.py
```

Training can take several minutes or longer, particularly for nearest-neighbor prediction. The provided model and saved results can be used immediately without retraining. Open the notebook in Jupyter to explore the analysis. The `--execute` option runs the notebook cells and saves their outputs.

## Experiment design

The target is `placement_status`, encoded as 0 for Not Placed and 1 for Placed. `student_id` and `salary_package_lpa` are excluded from the predictors. The test set is a stratified 20% holdout. Candidate selection uses a validation portion of the remaining 80%, and tuning uses three-fold cross-validation on a stratified sample from the fitting portion. The final model is refitted on the full 80% training set.

The interface includes demographic variables because the brief asks for categorical analysis and encoding. Review performance across groups, remove sensitive inputs where appropriate, and validate on independent institutional data before considering real use. The supplied data alone cannot establish real-world validity or causation.
