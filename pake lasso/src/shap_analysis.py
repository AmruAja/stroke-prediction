"""Explain one calibrated outer-fold pipeline from nested CV with SHAP."""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import shap
from imblearn.pipeline import Pipeline
from imblearn.under_sampling import RandomUnderSampler
from sklearn.base import clone
from sklearn.calibration import CalibratedClassifierCV
from sklearn.model_selection import StratifiedKFold
from sklearn.preprocessing import StandardScaler

from cv_config import K_FOLDS
from model_training import (
    CALIBRATION_SPLITS,
    LassoFeatureSelector,
    RANDOM_STATE,
    models,
)


BASE_DIR = Path(__file__).resolve().parent.parent
DATA_FILE = BASE_DIR / "preprocessing" / "preprocessed_data.csv"
PARAMS_FILE = BASE_DIR / "model_training" / f"K_{K_FOLDS}" / "best_params_per_fold.csv"
PREDICTIONS_FILE = BASE_DIR / "model_training" / f"K_{K_FOLDS}" / "training_predictions.csv"
OUT_DIR = BASE_DIR / "shap"

# Choose the evaluated outer fold whose already-tuned and calibrated pipeline is explained.
SHAP_K = K_FOLDS
SHAP_REPEAT = 1
SHAP_MODEL_OVERRIDE: str | None = None
N_EXPLAIN_POS = 50
N_EXPLAIN_NEG = 100
N_BACKGROUND = 40
KERNEL_NSAMPLES = 100


def _build_pipeline(model_name: str, params: dict[str, object], lasso_c: float) -> Pipeline:
    estimator = clone(models[model_name])
    if model_name == "MLP" and isinstance(params.get("hidden_layer_sizes"), list):
        params = dict(params)
        params["hidden_layer_sizes"] = tuple(params["hidden_layer_sizes"])
    estimator.set_params(**params)
    return Pipeline(
        steps=[
            ("scaler", StandardScaler()),
            ("feature_selection", LassoFeatureSelector(C=lasso_c)),
            ("sampler", RandomUnderSampler(random_state=RANDOM_STATE)),
            ("model", estimator),
        ]
    )


def main() -> None:
    for path in (DATA_FILE, PARAMS_FILE, PREDICTIONS_FILE):
        if not path.exists():
            raise FileNotFoundError(
                f"Required nested-CV artifact not found: {path}. "
                "Run preprocessing and revised model training/evaluation first."
            )

    data = pd.read_csv(DATA_FILE)
    parameter_rows = pd.read_csv(PARAMS_FILE)
    predictions = pd.read_csv(PREDICTIONS_FILE)
    if "stroke" not in data.columns:
        raise ValueError("Target column 'stroke' is missing from preprocessed data.")
    required_parameters = {
        "Model", "K", "Repeat", "Fold", "Params", "LassoC", "SelectedByInnerCV"
    }
    missing = required_parameters.difference(parameter_rows.columns)
    if missing:
        raise ValueError(f"Parameter output is missing columns: {sorted(missing)}")

    subset = parameter_rows[
        (parameter_rows["K"] == SHAP_K)
        & (parameter_rows["Repeat"] == SHAP_REPEAT)
    ].copy()
    if subset.empty:
        raise ValueError(f"No fitted parameters found for K={SHAP_K}, repeat={SHAP_REPEAT}.")

    if SHAP_MODEL_OVERRIDE is None:
        selected = subset[subset["SelectedByInnerCV"].astype(bool)]
        if selected.empty:
            raise ValueError("No nested inner-CV selected model is recorded for this K/repeat.")
        best_name = selected["Model"].value_counts().sort_values(ascending=False).index[0]
    else:
        best_name = SHAP_MODEL_OVERRIDE
    if best_name not in models:
        raise ValueError(f"Unknown model name: {best_name!r}")

    chosen = subset[subset["Model"] == best_name].copy()
    if SHAP_MODEL_OVERRIDE is None:
        chosen = chosen[chosen["SelectedByInnerCV"].astype(bool)]
    chosen = chosen.sort_values("Fold")
    if chosen.empty:
        raise ValueError(
            f"No fitted parameters were found for model {best_name!r} in "
            f"K={SHAP_K}, repeat={SHAP_REPEAT}."
        )
    chosen_row = chosen.iloc[0]
    fold = int(chosen_row["Fold"])
    model_params = json.loads(chosen_row["Params"])
    lasso_c = float(chosen_row["LassoC"])
    operating_threshold = float(chosen_row["OperatingThreshold"])

    X = data.drop(columns=["stroke"]).reset_index(drop=True).astype(float)
    y = data["stroke"].astype(int).reset_index(drop=True)
    if set(y.unique()) != {0, 1}:
        raise ValueError("SHAP expects binary target labels encoded as {0, 1}.")

    outer_cv = StratifiedKFold(
        n_splits=SHAP_K,
        shuffle=True,
        random_state=RANDOM_STATE + SHAP_REPEAT - 1,
    )
    splits = list(outer_cv.split(X, y))
    if not 1 <= fold <= len(splits):
        raise ValueError(f"Fold {fold} is outside 1..{len(splits)}.")
    train_idx, validation_idx = splits[fold - 1]
    X_train, y_train = X.iloc[train_idx], y.iloc[train_idx]
    X_validation, y_validation = X.iloc[validation_idx], y.iloc[validation_idx]
    recorded_oof = predictions[
        (predictions["Model"] == best_name)
        & (predictions["K"] == SHAP_K)
        & (predictions["Repeat"] == SHAP_REPEAT)
        & (predictions["Fold"] == fold)
    ]
    expected_sample_ids = set(validation_idx.tolist())
    if set(recorded_oof["SampleID"].astype(int)) != expected_sample_ids:
        raise ValueError(
            "Stored OOF rows do not match the reconstructed outer-validation fold. "
            "Ensure the prediction artifacts and source data are from the same run."
        )

    pipeline = _build_pipeline(best_name, model_params, lasso_c)
    calibration_n_splits = min(CALIBRATION_SPLITS, int(y_train.value_counts().min()))
    if calibration_n_splits < 2:
        raise ValueError("Not enough outer-training samples to reproduce calibration CV.")
    calibration_cv = StratifiedKFold(
        n_splits=calibration_n_splits,
        shuffle=True,
        random_state=RANDOM_STATE + 20000 + 1000 * SHAP_REPEAT + 10 * SHAP_K + fold,
    )
    explained_model = CalibratedClassifierCV(
        estimator=pipeline,
        method="sigmoid",
        cv=calibration_cv,
        ensemble=True,
    )
    explained_model.fit(X_train, y_train)

    positive_idx = y_validation[y_validation == 1].sample(
        n=min(N_EXPLAIN_POS, int((y_validation == 1).sum())),
        random_state=RANDOM_STATE,
    ).index
    negative_idx = y_validation[y_validation == 0].sample(
        n=min(N_EXPLAIN_NEG, int((y_validation == 0).sum())),
        random_state=RANDOM_STATE,
    ).index
    explain_idx = positive_idx.union(negative_idx)
    X_explain = X_validation.loc[explain_idx]
    X_background = X_train.sample(
        n=min(N_BACKGROUND, len(X_train)),
        random_state=RANDOM_STATE,
    )

    def score_function(values: np.ndarray) -> np.ndarray:
        frame = pd.DataFrame(values, columns=X.columns)
        return explained_model.predict_proba(frame)[:, 1]

    explainer = shap.KernelExplainer(score_function, X_background)
    shap_values = explainer.shap_values(X_explain, nsamples=KERNEL_NSAMPLES)
    if isinstance(shap_values, list):
        shap_values = shap_values[-1]
    shap_values = np.asarray(shap_values)
    if shap_values.ndim == 3:
        shap_values = shap_values[:, :, -1]
    if shap_values.shape != (len(X_explain), X.shape[1]):
        raise ValueError(
            f"Unexpected SHAP shape {shap_values.shape}; expected "
            f"{(len(X_explain), X.shape[1])}."
        )

    OUT_DIR = (
        BASE_DIR
        / "shap"
        / f"K_{SHAP_K}"
        / f"{best_name.lower().replace(' ', '_')}_R{SHAP_REPEAT}_F{fold}"
    )
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    explanation = shap.Explanation(
        values=shap_values,
        data=X_explain.to_numpy(),
        feature_names=list(X.columns),
    )

    plt.figure()
    shap.summary_plot(shap_values, X_explain, show=False)
    plt.tight_layout()
    plt.savefig(OUT_DIR / "shap_summary.png", dpi=300, bbox_inches="tight")
    plt.close()

    plt.figure()
    shap.summary_plot(shap_values, X_explain, plot_type="bar", show=False)
    plt.tight_layout()
    plt.savefig(OUT_DIR / "shap_bar.png", dpi=300, bbox_inches="tight")
    plt.close()

    importance = (
        pd.DataFrame(
            {
                "Feature": X.columns,
                "MeanAbsSHAP": np.abs(shap_values).mean(axis=0),
            }
        )
        .sort_values("MeanAbsSHAP", ascending=False)
        .reset_index(drop=True)
    )
    importance.to_csv(OUT_DIR / "shap_importance.csv", index=False)
    metadata = {
        "Model": best_name,
        "K": SHAP_K,
        "Repeat": SHAP_REPEAT,
        "Fold": fold,
        "Params": model_params,
        "LassoC": lasso_c,
        "DecisionThreshold": operating_threshold,
        "ExplainedData": "outer validation fold only",
        "ModelPipeline": "StandardScaler -> L1 LASSO -> RandomUnderSampler -> classifier, calibrated within outer training",
        "Interpretation": "Explains one evaluated calibrated outer-fold pipeline; not a new full-data refit.",
    }
    (OUT_DIR / "shap_metadata.json").write_text(
        json.dumps(metadata, indent=2, default=str), encoding="utf-8"
    )
    print(f"Explained {best_name}, K={SHAP_K}, repeat={SHAP_REPEAT}, fold={fold}.")
    print(f"SHAP outputs saved to: {OUT_DIR}")


if __name__ == "__main__":
    main()
