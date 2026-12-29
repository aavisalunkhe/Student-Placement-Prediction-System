"""Compare scaled and unscaled candidates on the validation split."""

import warnings

import pandas as pd
from sklearn.exceptions import ConvergenceWarning
from threadpoolctl import threadpool_limits

from placement import MODEL_NAMES, RESULTS, load_data, make_pipeline, metric_row, split_data


def run():
    frame = load_data()
    _, _, _, _, x_fit, x_val, y_fit, y_val = split_data(frame)
    scaled = pd.read_csv(RESULTS / "validation_metrics.csv").set_index("model")
    rows = []
    with threadpool_limits(limits=4):
        for name in MODEL_NAMES:
            print(f"Comparing unscaled {name}", flush=True)
            pipeline = make_pipeline(name).set_params(preprocess__numeric="passthrough")
            with warnings.catch_warnings(record=True) as captured:
                warnings.simplefilter("always", ConvergenceWarning)
                pipeline.fit(x_fit, y_fit)
            unscaled = metric_row(name, y_val, pipeline.predict(x_val))
            rows.append({"model": name, "scaled_macro_f1": scaled.loc[name, "macro_f1"],
                         "unscaled_macro_f1": unscaled["macro_f1"],
                         "scaled_recall_not_placed": scaled.loc[name, "recall_not_placed"],
                         "unscaled_recall_not_placed": unscaled["recall_not_placed"],
                         "convergence_warnings": sum(issubclass(w.category, ConvergenceWarning) for w in captured)})
    pd.DataFrame(rows).to_csv(RESULTS / "scaling_comparison.csv", index=False, float_format="%.6f")
    print("Scaling comparison saved.", flush=True)


if __name__ == "__main__":
    run()
