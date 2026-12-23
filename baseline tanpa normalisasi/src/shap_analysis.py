"""SHAP explanation of a newly refitted full-data model, not an outer-fold model."""

import json
import os
import re
from collections import Counter
from pathlib import Path

os.environ.setdefault("LOKY_MAX_CPU_COUNT", str(max(1, (os.cpu_count() or 1) - 1)))

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import shap
from cv_config import K_FOLDS, RANDOM_STATE
from model_training import ID_COLUMN, TARGET, build_models, make_pipeline

BASE_DIR = Path(__file__).resolve().parent.parent
DATA_FILE = BASE_DIR / "preprocessing" / "preprocessed_data.csv"
EVAL_FILE = BASE_DIR / "evaluation" / f"K_{K_FOLDS}" / "evaluation_results.csv"
PARAMS_FILE = BASE_DIR / "model_training" / f"K_{K_FOLDS}" / "best_params_per_fold.csv"
MODEL_OVERRIDE = None  # Set to an exact Experiment or Model name to select another refit.
N_EXPLAIN_POS = 100
N_EXPLAIN_NEG = 200
N_BACKGROUND = 50
KERNEL_NSAMPLES = 1000

TREE_MODELS = {"Random Forest", "XGBoost", "CatBoost"}


def slug(value):
    return re.sub(r"[^a-zA-Z0-9_-]+", "_", value).strip("_").lower()


def main():
    for path in (DATA_FILE, EVAL_FILE, PARAMS_FILE):
        if not path.exists():
            raise FileNotFoundError(f"Required refit-SHAP input missing: {path}")
    evaluation = pd.read_csv(EVAL_FILE)
    params = pd.read_csv(PARAMS_FILE)
    if evaluation.empty or params.empty:
        raise ValueError("Evaluation and per-fold parameter files must not be empty.")

    if MODEL_OVERRIDE is None:
        best_row = evaluation.iloc[0]
    else:
        matches = evaluation.loc[
            (evaluation["Experiment"] == MODEL_OVERRIDE)
            | (evaluation["Model"] == MODEL_OVERRIDE)
        ]
        if matches.empty:
            raise ValueError(f"No evaluated experiment matches {MODEL_OVERRIDE!r}.")
        best_row = matches.iloc[0]
    experiment = str(best_row["Experiment"])
    model_name = str(best_row["Model"])
    variant = str(best_row["Sampling"])
    models, _ = build_models()
    if model_name == "Age-only Logistic Regression":
        base_model = models["Logistic Regression"]
        feature_names = ["age"]
    else:
        base_model = models[model_name]
        feature_names = None

    matching_params = params.loc[params["Experiment"] == experiment, "Best_Params"].dropna()
    if matching_params.empty:
        raise ValueError(f"No tuned parameters found for {experiment!r}.")
    best_params = json.loads(Counter(matching_params).most_common(1)[0][0])
    best_params = {
        f"model__{key}": tuple(value) if isinstance(value, list) else value
        for key, value in best_params.items()
    }

    data = pd.read_csv(DATA_FILE)
    if TARGET not in data.columns or ID_COLUMN not in data.columns:
        raise ValueError("Preprocessed rows must contain target and SampleID.")
    y = data[TARGET].astype(int)
    raw_features = data.drop(columns=[TARGET, ID_COLUMN, "SampleOrder"])
    if feature_names is None:
        feature_names = list(raw_features.columns)
    X = raw_features.loc[:, feature_names]

    # This is deliberately a separate full-data refit for descriptive SHAP;
    # it is not the calibrated estimator that generated outer OOF predictions.
    pipeline = make_pipeline(
        base_model,
        undersample=(variant == "undersampling"),
        feature_names=feature_names,
        memory=None,
    )
    pipeline.set_params(**best_params)
    pipeline.fit(X, y)
    refit_model = pipeline.named_steps["model"]
    transformed = pipeline.named_steps["preprocess"].transform(X)
    transformed_names = pipeline.named_steps["preprocess"].get_feature_names_out()
    X_transformed = pd.DataFrame(transformed, columns=transformed_names, index=X.index)

    positive_idx = y[y == 1].sample(
        n=min(N_EXPLAIN_POS, int((y == 1).sum())), random_state=RANDOM_STATE
    ).index
    negative_idx = y[y == 0].sample(
        n=min(N_EXPLAIN_NEG, int((y == 0).sum())), random_state=RANDOM_STATE
    ).index
    explain_idx = positive_idx.append(negative_idx)
    X_explain = X_transformed.loc[explain_idx]

    if model_name in TREE_MODELS:
        values = shap.TreeExplainer(refit_model).shap_values(X_explain)
    elif model_name == "Logistic Regression":
        background = X_transformed.sample(
            n=min(N_BACKGROUND, len(X_transformed)), random_state=RANDOM_STATE
        )
        values = shap.LinearExplainer(refit_model, background).shap_values(X_explain)
    else:
        background = shap.kmeans(
            X_transformed, min(N_BACKGROUND, len(X_transformed))
        )
        score_function = (
            refit_model.predict_proba
            if hasattr(refit_model, "predict_proba")
            else refit_model.decision_function
        )
        explainer = shap.KernelExplainer(score_function, background)
        values = explainer.shap_values(X_explain, nsamples=KERNEL_NSAMPLES)

    if isinstance(values, list):
        values = values[1]
    values = np.asarray(values)
    if values.ndim == 3:
        values = values[:, :, 1]
    if values.shape != (len(X_explain), X_transformed.shape[1]):
        raise ValueError(
            f"Unexpected SHAP shape {values.shape}; expected "
            f"{(len(X_explain), X_transformed.shape[1])}."
        )

    output_dir = BASE_DIR / "shap" / "refit" / slug(experiment)
    output_dir.mkdir(parents=True, exist_ok=True)
    (output_dir / "analysis_scope.txt").write_text(
        "SHAP describes a new model refit on the complete preprocessed dataset "
        "using the most frequent outer-fold hyperparameters. It is not an "
        "outer-fold model explanation and is not an unbiased held-out evaluation.\n",
        encoding="utf-8",
    )
    plt.figure()
    shap.summary_plot(values, X_explain, show=False)
    plt.title("SHAP — full-data refit (descriptive analysis)")
    plt.tight_layout()
    plt.savefig(output_dir / "shap_summary.png", dpi=300, bbox_inches="tight")
    plt.close()

    plt.figure()
    shap.summary_plot(values, X_explain, plot_type="bar", show=False)
    plt.title("SHAP importance — full-data refit")
    plt.tight_layout()
    plt.savefig(output_dir / "shap_bar.png", dpi=300, bbox_inches="tight")
    plt.close()

    importance = pd.DataFrame({
        "Feature": X_transformed.columns,
        "MeanAbsSHAP": np.abs(values).mean(axis=0),
    }).sort_values("MeanAbsSHAP", ascending=False)
    importance.to_csv(output_dir / "shap_importance.csv", index=False)
    print(f"Refit experiment: {experiment}")
    print("Interpretation scope: descriptive SHAP of full-data refit, not outer-fold predictions.")
    print(importance.to_string(index=False))


if __name__ == "__main__":
    main()
