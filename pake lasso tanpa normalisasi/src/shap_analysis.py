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

from cv_config import K_FOLDS, N_REPEATS, RANDOM_STATE
from model_training import (
    AGE_ONLY_MODEL,
    CALIBRATION_SPLITS,
    LassoFeatureSelector,
    models,
)
from oof_validation import (
    build_expected_oof_models,
    validate_oof_predictions,
)


BASE_DIR = Path(__file__).resolve().parent.parent
NORMALIZATION = False
EXPERIMENT_VARIANT = "no_normalization"
DATA_FILE = BASE_DIR / "preprocessing" / EXPERIMENT_VARIANT / "preprocessed_data.csv"
DATA_METADATA_FILE = BASE_DIR / "preprocessing" / EXPERIMENT_VARIANT / "preprocessing_metadata.json"
PARAMS_FILE = BASE_DIR / "model_training" / EXPERIMENT_VARIANT / f"K_{K_FOLDS}" / "best_params_per_fold.csv"
PREDICTIONS_FILE = BASE_DIR / "model_training" / EXPERIMENT_VARIANT / f"K_{K_FOLDS}" / "training_predictions.csv"
OUT_DIR = BASE_DIR / "shap" / EXPERIMENT_VARIANT

# Choose the evaluated outer fold whose already-tuned and calibrated pipeline is explained.
SHAP_K = K_FOLDS
SHAP_REPEAT = 1
SHAP_MODEL_OVERRIDE: str | None = None
N_EXPLAIN_POS = 50
N_EXPLAIN_NEG = 100
N_BACKGROUND = 40
KERNEL_NSAMPLES = 100


def _validate_parameter_rows(
    parameter_rows: pd.DataFrame,
    expected_models: set[str],
    *,
    k_folds: int,
    n_repeats: int,
) -> pd.DataFrame:
    required = {"Model", "K", "Repeat", "Fold", "Normalization"}
    missing = required.difference(parameter_rows.columns)
    if missing:
        raise ValueError(f"Parameter output is missing columns: {sorted(missing)}")
    if parameter_rows.empty:
        raise ValueError("Parameter output is empty.")
    if not parameter_rows["Normalization"].eq(NORMALIZATION).all():
        raise ValueError("SHAP refuses parameter artifacts not marked Normalization=False.")
    if set(pd.to_numeric(parameter_rows["K"], errors="coerce")) != {k_folds}:
        raise ValueError(f"Parameter K values must equal {{{k_folds}}}.")
    if set(pd.to_numeric(parameter_rows["Repeat"], errors="coerce")) != set(
        range(1, n_repeats + 1)
    ):
        raise ValueError("Parameter rows do not contain every configured repeat.")
    if set(pd.to_numeric(parameter_rows["Fold"], errors="coerce")) != set(
        range(1, k_folds + 1)
    ):
        raise ValueError("Parameter rows do not contain every configured fold.")
    if set(parameter_rows["Model"].unique()) != expected_models:
        raise ValueError("Parameter rows have missing or unexpected model names.")
    if parameter_rows.duplicated(["Model", "K", "Repeat", "Fold"]).any():
        raise ValueError("Duplicate model/K/repeat/fold parameter row found.")
    expected_rows = len(expected_models) * n_repeats * k_folds
    if len(parameter_rows) != expected_rows:
        raise ValueError(
            f"Expected {expected_rows} parameter rows, found {len(parameter_rows)}."
        )
    return parameter_rows


def _build_pipeline(model_name: str, params: dict[str, object], lasso_c: float) -> Pipeline:
    estimator = clone(models[model_name])
    if model_name == "MLP" and isinstance(params.get("hidden_layer_sizes"), list):
        params = dict(params)
        params["hidden_layer_sizes"] = tuple(params["hidden_layer_sizes"])
    estimator.set_params(**params)
    return Pipeline(
        steps=[
            ("feature_selection", LassoFeatureSelector(C=lasso_c)),
            ("sampler", RandomUnderSampler(random_state=RANDOM_STATE)),
            ("model", estimator),
        ]
    )


def main() -> None:
    for path in (DATA_FILE, DATA_METADATA_FILE, PARAMS_FILE, PREDICTIONS_FILE):
        if not path.exists():
            raise FileNotFoundError(
                f"Required nested-CV artifact not found: {path}. "
                "Run preprocessing and revised model training/evaluation first."
            )

    preprocessing_metadata = json.loads(DATA_METADATA_FILE.read_text(encoding="utf-8"))
    if preprocessing_metadata.get("Normalization") is not NORMALIZATION:
        raise ValueError("SHAP refuses preprocessing artifacts not marked Normalization=False.")

    data = pd.read_csv(DATA_FILE)
    parameter_rows = pd.read_csv(PARAMS_FILE)
    predictions = pd.read_csv(PREDICTIONS_FILE)
    if "stroke" not in data.columns:
        raise ValueError("Target column 'stroke' is missing from preprocessed data.")
    required_parameter_models = set(models) | {AGE_ONLY_MODEL}
    required_parameters = {
        "Model", "K", "Repeat", "Fold", "Params", "LassoC", "SelectedByInnerCV",
        "Normalization",
    }
    missing_parameters = required_parameters.difference(parameter_rows.columns)
    if missing_parameters:
        raise ValueError(
            f"Parameter output is missing columns: {sorted(missing_parameters)}"
        )
    parameter_rows = _validate_parameter_rows(
        parameter_rows,
        required_parameter_models,
        k_folds=SHAP_K,
        n_repeats=N_REPEATS,
    )

    if "stroke" not in data.columns:
        raise ValueError("Preprocessed cohort is missing the 'stroke' target.")
    predictions = validate_oof_predictions(
        predictions,
        data["stroke"],
        k_folds=SHAP_K,
        n_repeats=N_REPEATS,
        random_state=RANDOM_STATE,
        normalization=NORMALIZATION,
        expected_models=build_expected_oof_models(),
    )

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
    if (
        recorded_oof["SampleID"].duplicated().any()
        or set(recorded_oof["SampleID"].astype(int)) != expected_sample_ids
    ):
        raise ValueError(
            "Stored OOF rows do not match the reconstructed outer-validation fold. "
            "Ensure the prediction artifacts and source data are from the same run."
        )
    expected_actual = y.iloc[sorted(expected_sample_ids)].to_numpy(dtype=int)
    actual_by_sample = (
        recorded_oof.set_index("SampleID")["Actual"]
        .reindex(sorted(expected_sample_ids))
        .to_numpy(dtype=int)
    )
    if not np.array_equal(actual_by_sample, expected_actual):
        raise ValueError("Stored OOF Actual labels do not match the SHAP validation fold.")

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
        / EXPERIMENT_VARIANT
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
        "DatasetRowCount": int(len(data)),
        "ValidationSampleIDs": sorted(expected_sample_ids),
        "ValidationRowCount": int(len(recorded_oof)),
        "Normalization": NORMALIZATION,
        "ModelPipeline": "Raw features -> L1 LASSO -> RandomUnderSampler -> classifier, calibrated within outer training",
        "Interpretation": "Explains one evaluated calibrated outer-fold pipeline; not a new full-data refit.",
    }
    (OUT_DIR / "shap_metadata.json").write_text(
        json.dumps(metadata, indent=2, default=str), encoding="utf-8"
    )
    print(
        f"Normalization=False | explained {best_name}, K={SHAP_K}, "
        f"repeat={SHAP_REPEAT}, fold={fold}."
    )
    print(f"SHAP outputs saved to: {OUT_DIR}")


if __name__ == "__main__":
    main()
