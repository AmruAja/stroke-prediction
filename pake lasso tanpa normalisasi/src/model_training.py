"""Leakage-safe nested repeated cross-validation for stroke classifiers."""

from __future__ import annotations

import itertools
import hashlib
import json
import os
import re
import time
from pathlib import Path
from typing import Any

# GridSearchCV parallelizes estimator fits; cap native math libraries to one
# thread per worker to avoid nested BLAS/OpenMP oversubscription on Windows.
os.environ["OMP_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"
os.environ["OPENBLAS_NUM_THREADS"] = "1"
os.environ["NUMEXPR_NUM_THREADS"] = "1"

import numpy as np
import pandas as pd
from catboost import CatBoostClassifier
from imblearn.pipeline import Pipeline
from imblearn.under_sampling import RandomUnderSampler
from joblib import Memory, dump, load, parallel_backend
from sklearn.base import BaseEstimator, TransformerMixin, clone
from sklearn.calibration import CalibratedClassifierCV
from sklearn.ensemble import RandomForestClassifier
from sklearn.dummy import DummyClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_curve
from sklearn.model_selection import GridSearchCV, StratifiedKFold
from sklearn.neighbors import KNeighborsClassifier
from sklearn.neural_network import MLPClassifier
from sklearn.svm import SVC
from threadpoolctl import threadpool_limits
from xgboost import XGBClassifier

from cv_config import K_FOLDS, N_REPEATS, RANDOM_STATE
from oof_validation import (
    build_expected_oof_models,
    make_split_id,
    validate_oof_predictions,
)

PROJECT_DIR = Path(__file__).resolve().parent.parent
NORMALIZATION = False
EXPERIMENT_VARIANT = "no_normalization"
PREPROCESSING_DIR = PROJECT_DIR / "preprocessing" / EXPERIMENT_VARIANT
INPUT_FILE = PREPROCESSING_DIR / "preprocessed_data.csv"
PREPROCESSING_METADATA_FILE = PREPROCESSING_DIR / "preprocessing_metadata.json"
OUTPUT_DIR = PROJECT_DIR / "model_training" / EXPERIMENT_VARIANT / f"K_{K_FOLDS}"
PREDICTIONS_FILE = OUTPUT_DIR / "training_predictions.csv"
PARAMETERS_FILE = OUTPUT_DIR / "best_params_per_fold.csv"
FEATURES_BY_FOLD_FILE = OUTPUT_DIR / "selected_features_by_fold.csv"
FEATURE_FREQUENCY_FILE = OUTPUT_DIR / "feature_selection_frequency.csv"
JACCARD_BY_FOLD_FILE = OUTPUT_DIR / "jaccard_similarity_by_fold.csv"
JACCARD_SUMMARY_FILE = OUTPUT_DIR / "jaccard_similarity_summary.csv"
FALLBACK_SUMMARY_FILE = OUTPUT_DIR / "fallback_selection_summary.csv"
LASSO_SENSITIVITY_FILE = OUTPUT_DIR / "lasso_threshold_sensitivity.csv"
LASSO_SENSITIVITY_PREDICTIONS_PREFIX = "LASSO sensitivity"
AGE_ONLY_MODEL = "Age-only Logistic Regression"

TARGET_COLUMN = "stroke"
INNER_SPLITS = K_FOLDS
OUTER_SPLITS = K_FOLDS
CALIBRATION_SPLITS = 3
# Keep worker count and queued fits bounded to the requested eight concurrent fits.
N_JOBS = 8
PRE_DISPATCH = 8
CACHE_MAX_BYTES = int(os.environ.get("STROKE_CACHE_MAX_BYTES", str(20 * 1024**3)))
CHECKPOINT_SCHEMA = 5
LASSO_C_VALUES = (0.001, 0.01, 0.1, 1.0, 10.0, 100.0)
SELECTION_TOLERANCE = 0.01
LASSO_SENSITIVITY_THRESHOLDS = (0.001, 0.01, 0.05)


class LassoFeatureSelector(BaseEstimator, TransformerMixin):
    """Select nonzero coefficients from an explicitly L1-penalized logistic model."""

    def __init__(
        self,
        C: float = 1.0,
        threshold: float = SELECTION_TOLERANCE,
        max_iter: int = 5000,
        random_state: int = RANDOM_STATE,
    ) -> None:
        self.C = C
        self.threshold = threshold
        self.max_iter = max_iter
        self.random_state = random_state

    def fit(self, X: Any, y: Any) -> "LassoFeatureSelector":
        values = np.asarray(X, dtype=float)
        if values.ndim != 2 or values.shape[1] == 0:
            raise ValueError("LASSO membutuhkan matriks fitur 2D yang tidak kosong.")

        self.n_features_in_ = values.shape[1]
        self.feature_names_in_ = np.asarray(
            getattr(X, "columns", [f"x{i}" for i in range(values.shape[1])]),
            dtype=object,
        )
        self.estimator_ = LogisticRegression(
            solver="liblinear",
            l1_ratio=1.0,
            C=self.C,
            class_weight="balanced",
            max_iter=self.max_iter,
            random_state=self.random_state,
        )
        self.estimator_.fit(values, y)
        self.coefficients_ = np.asarray(self.estimator_.coef_[0], dtype=float)
        self.nonzero_support_ = np.abs(self.coefficients_) > self.threshold
        self.fallback_used_ = not bool(self.nonzero_support_.any())
        self.fallback_index_ = (
            int(np.argmax(np.abs(self.coefficients_))) if self.fallback_used_ else None
        )
        self.support_ = self.nonzero_support_.copy()
        if self.fallback_used_:
            self.support_[self.fallback_index_] = True
        return self

    def transform(self, X: Any) -> np.ndarray:
        values = np.asarray(X, dtype=float)
        return values[:, self.support_]

    def get_support(self) -> np.ndarray:
        return self.support_.copy()

    def get_feature_names_out(self, input_features: Any = None) -> np.ndarray:
        names = self.feature_names_in_ if input_features is None else np.asarray(input_features)
        return names[self.support_]


models = {
    "Logistic Regression": LogisticRegression(
        solver="liblinear", max_iter=1000, random_state=RANDOM_STATE
    ),
    "Random Forest": RandomForestClassifier(random_state=RANDOM_STATE, n_jobs=1),
    "XGBoost": XGBClassifier(
        random_state=RANDOM_STATE, eval_metric="logloss", n_jobs=1
    ),
    "KNN": KNeighborsClassifier(),
    "SVM": SVC(random_state=RANDOM_STATE),
    "MLP": MLPClassifier(
        max_iter=5000,
        early_stopping=True,
        n_iter_no_change=20,
        random_state=RANDOM_STATE,
    ),
    "CatBoost": CatBoostClassifier(
        verbose=False,
        random_seed=RANDOM_STATE,
        thread_count=1,
        allow_writing_files=False,
    ),
}

# Preserve the study's exhaustive classifier search spaces; inner GridSearchCV
# evaluates their Cartesian product with the candidate LASSO C values.
model_param_grids = {
    "Logistic Regression": {
        "model__C": [0.01, 0.1, 1, 10, 100],
        # scikit-learn >=1.8 deprecates penalty; l1_ratio=0 is L2, 1 is L1.
        "model__l1_ratio": [0.0, 1.0],
    },
    "Random Forest": {
        "model__criterion": ["gini", "entropy"],
        "model__min_samples_leaf": [1, 2, 3, 4, 5],
        "model__min_samples_split": [2, 3, 4, 5, 6, 7],
        "model__n_estimators": [10, 15, 20, 25, 27, 30],
    },
    "XGBoost": {
        "model__max_depth": list(range(1, 11)),
        "model__min_child_weight": [1, 2, 3, 4, 5, 6, 8, 9, 10],
        "model__gamma": [0, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1],
    },
    "KNN": {
        "model__algorithm": ["auto", "ball_tree", "kd_tree", "brute"],
        "model__leaf_size": [1, 2, 3, 5],
        "model__n_neighbors": [3, 4, 5, 7, 9, 12, 14, 15, 16, 17],
        "model__weights": ["uniform", "distance"],
    },
    "SVM": {
        "model__kernel": ["rbf", "linear", "sigmoid"],
        # Match the paper's Table 2 literally; C=0.1 is listed twice there.
        "model__C": [0.001, 0.1, 0.1, 10, 25, 50, 100, 1000],
        "model__gamma": [0.01, 0.001, 0.0001, 1e-5],
    },
    "MLP": {
        "model__activation": ["tanh", "relu"],
        "model__alpha": [0.0001, 0.05],
        "model__hidden_layer_sizes": [(2, 5, 10), (5, 10, 20), (10, 20, 50)],
        "model__learning_rate": ["constant", "adaptive"],
        "model__solver": ["sgd", "adam"],
    },
    "CatBoost": {
        "model__depth": [4, 6, 8],
        "model__learning_rate": [0.01, 0.1],
        "model__iterations": [100, 200],
    },
}


def _json_value(value: Any) -> Any:
    if isinstance(value, np.generic):
        return value.item()
    if isinstance(value, tuple):
        return list(value)
    return value


def _clean_model_params(best_params: dict[str, Any]) -> dict[str, Any]:
    """Return classifier-only parameters for the SHAP post-hoc consumer."""
    return {
        key.removeprefix("model__"): _json_value(value)
        for key, value in best_params.items()
        if key.startswith("model__")
    }


def _pipeline_for(model: Any, memory: Memory | None = None) -> Pipeline:
    return Pipeline(
        steps=[
            ("feature_selection", LassoFeatureSelector()),
            ("sampler", RandomUnderSampler(random_state=RANDOM_STATE)),
            ("model", model),
        ],
        memory=memory,
    )


def _age_only_pipeline(memory: Memory | None = None) -> Pipeline:
    """Build the separate, fixed age-only logistic-regression comparator."""
    return Pipeline(
        steps=[
            ("sampler", RandomUnderSampler(random_state=RANDOM_STATE)),
            ("model", clone(models["Logistic Regression"])),
        ],
        memory=memory,
    )


def _safe_name(value: str) -> str:
    return re.sub(r"[^A-Za-z0-9_-]+", "_", value).strip("_").lower()


def _experiment_signature() -> str:
    digest = hashlib.sha256()
    digest.update(INPUT_FILE.read_bytes())
    configuration = {
        "schema": CHECKPOINT_SCHEMA,
        "normalization": NORMALIZATION,
        "experiment_variant": EXPERIMENT_VARIANT,
        "k": K_FOLDS,
        "repeats": N_REPEATS,
        "random_state": RANDOM_STATE,
        "lasso_c": LASSO_C_VALUES,
        "grids": model_param_grids,
        "model_defaults": {
            name: repr(estimator.get_params(deep=False))
            for name, estimator in models.items()
        },
        "calibration_splits": CALIBRATION_SPLITS,
        "selection_tolerance": SELECTION_TOLERANCE,
        "lasso_sensitivity_thresholds": LASSO_SENSITIVITY_THRESHOLDS,
        "age_only_baseline": AGE_ONLY_MODEL,
        "decision_threshold_method": "maximum inner-OOF G-Mean with nested calibration",
        "scoring": "roc_auc",
        "training_source_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
    }
    digest.update(json.dumps(configuration, sort_keys=True, default=repr).encode("utf-8"))
    return digest.hexdigest()[:16]


def _checkpoint_file(
    checkpoint_dir: Path,
    repeat: int,
    fold: int,
    model_name: str,
) -> Path:
    return (
        checkpoint_dir
        / f"repeat_{repeat:02d}"
        / f"fold_{fold:02d}"
        / f"{_safe_name(model_name)}.joblib"
    )


def _analysis_checkpoint_file(
    checkpoint_dir: Path,
    repeat: int,
    fold: int,
    task: str,
    analysis_name: str,
) -> Path:
    return _checkpoint_file(
        checkpoint_dir / "analysis" / _safe_name(task),
        repeat,
        fold,
        analysis_name,
    )


def _valid_checkpoint_artifact(
    artifact: Any,
    signature: str,
    model_name: str,
    repeat: int,
    fold: int,
) -> bool:
    """Validate common and stage-specific fields before resuming a checkpoint."""
    if not isinstance(artifact, dict):
        return False
    common_keys = {
        "schema", "signature", "stage", "best_score", "best_params",
        "OperatingThreshold", "InnerThresholdGMean", "feature_rows", "Normalization",
        "Model", "Repeat", "Fold",
    }
    if not common_keys.issubset(artifact):
        return False
    stage = artifact.get("stage")
    if stage == "tuned":
        stage_keys = {"best_pipeline"}
    elif stage == "complete":
        stage_keys = {"prediction", "parameter"}
    else:
        return False
    if not stage_keys.issubset(artifact):
        return False
    try:
        threshold = float(artifact["OperatingThreshold"])
        threshold_gmean = float(artifact["InnerThresholdGMean"])
        best_score = float(artifact["best_score"])
    except (TypeError, ValueError):
        return False
    if not (
        artifact.get("schema") == CHECKPOINT_SCHEMA
        and artifact.get("Normalization") is NORMALIZATION
        and artifact.get("signature") == signature
        and artifact.get("Model") == model_name
        and artifact.get("Repeat") == repeat
        and artifact.get("Fold") == fold
        and isinstance(artifact.get("best_params"), dict)
        and "feature_selection__C" in artifact["best_params"]
        and isinstance(artifact.get("feature_rows"), list)
        and np.isfinite(best_score)
        and np.isfinite(threshold)
        and 0.0 <= threshold <= 1.0
        and np.isfinite(threshold_gmean)
        and 0.0 <= threshold_gmean <= 1.0
    ):
        return False
    if stage == "tuned":
        return isinstance(artifact.get("best_pipeline"), Pipeline)
    return isinstance(artifact.get("prediction"), pd.DataFrame) and isinstance(
        artifact.get("parameter"), dict
    )


def _valid_analysis_checkpoint(
    artifact: Any,
    signature: str,
    task: str,
    model_name: str,
    repeat: int,
    fold: int,
    analysis_key: str,
) -> bool:
    """Check a complete age-only or LASSO-sensitivity prediction artifact."""
    required = {
        "schema", "signature", "stage", "task", "analysis_key", "Model",
        "Repeat", "Fold", "best_params", "best_score", "OperatingThreshold",
        "InnerThresholdGMean", "prediction", "parameter", "Normalization",
    }
    if not isinstance(artifact, dict) or not required.issubset(artifact):
        return False
    try:
        threshold = float(artifact["OperatingThreshold"])
        threshold_score = float(artifact["InnerThresholdGMean"])
        best_score = float(artifact["best_score"])
    except (TypeError, ValueError):
        return False
    prediction = artifact.get("prediction")
    return bool(
        artifact.get("schema") == CHECKPOINT_SCHEMA
        and artifact.get("Normalization") is NORMALIZATION
        and artifact.get("signature") == signature
        and artifact.get("stage") == "complete"
        and artifact.get("task") == task
        and artifact.get("analysis_key") == analysis_key
        and artifact.get("Model") == model_name
        and artifact.get("Repeat") == repeat
        and artifact.get("Fold") == fold
        and isinstance(artifact.get("best_params"), dict)
        and isinstance(artifact.get("parameter"), dict)
        and isinstance(prediction, pd.DataFrame)
        and not prediction.empty
        and np.isfinite(best_score)
        and np.isfinite(threshold)
        and 0.0 <= threshold <= 1.0
        and np.isfinite(threshold_score)
        and 0.0 <= threshold_score <= 1.0
        and "SplitID" in prediction.columns
        and prediction["SplitID"].eq(make_split_id(K_FOLDS, repeat, fold)).all()
    )


def _warm_grid_cache(
    pipeline: Pipeline,
    X: pd.DataFrame,
    y: pd.Series,
    cv_splits: list[tuple[np.ndarray, np.ndarray]],
    parameter_grid: dict[str, list[Any]],
) -> None:
    """Populate unique intermediate pipeline cache keys serially before parallel CV."""
    memory = pipeline.memory
    if memory is None or memory.location is None:
        return
    if "feature_selection__C" in parameter_grid:
        cache_params = [
            {"feature_selection__C": value}
            for value in parameter_grid["feature_selection__C"]
        ]
    else:
        cache_params = [{}]
    fit_partitions = [X.iloc[fit_indices] for fit_indices, _ in cv_splits]
    fit_targets = [y.iloc[fit_indices] for fit_indices, _ in cv_splits]
    # GridSearchCV also refits its winner on the entire outer-training partition.
    fit_partitions.append(X)
    fit_targets.append(y)
    for X_fit, y_fit in zip(fit_partitions, fit_targets):
        for params in cache_params:
            warm_pipeline = clone(pipeline).set_params(
                model=DummyClassifier(strategy="prior"), **params
            )
            warm_pipeline.fit(X_fit, y_fit)


def _save_checkpoint(path: Path, payload: dict[str, Any]) -> None:
    """Atomically persist one completed model/outer-fold result."""
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary_path = path.with_suffix(f".tmp{path.suffix}")
    dump(payload, temporary_path, compress=3)
    os.replace(temporary_path, path)


def _write_csv_atomic(frame: pd.DataFrame, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary_path = path.with_suffix(f".tmp{path.suffix}")
    frame.to_csv(temporary_path, index=False)
    os.replace(temporary_path, path)


def _metrics_for_fold(
    y_true: np.ndarray,
    y_probability: np.ndarray,
    threshold: float,
) -> tuple[np.ndarray, np.ndarray]:
    """Apply a threshold selected in the outer-training data only."""
    return (y_probability >= threshold).astype(int), y_probability


def _select_inner_gmean_threshold(
    estimator: Any,
    X_train: pd.DataFrame,
    y_train: pd.Series,
    inner_splits: list[tuple[np.ndarray, np.ndarray]],
    random_state: int,
) -> tuple[float, float]:
    """Choose operating threshold from calibrated inner-OOF scores only."""
    oof_probability = np.full(len(y_train), np.nan, dtype=float)
    y_values = y_train.to_numpy(dtype=int)
    for split_number, (fit_indices, holdout_indices) in enumerate(inner_splits, start=1):
        inner_X = X_train.iloc[fit_indices]
        inner_y = y_train.iloc[fit_indices]
        calibration_splits = min(CALIBRATION_SPLITS, int(inner_y.value_counts().min()))
        if calibration_splits < 2:
            raise ValueError(
                "Too few samples for nested calibration while selecting the threshold."
            )
        calibration_cv = StratifiedKFold(
            n_splits=calibration_splits,
            shuffle=True,
            random_state=random_state + split_number,
        )
        calibrated = CalibratedClassifierCV(
            estimator=clone(estimator),
            method="sigmoid",
            cv=calibration_cv,
            ensemble=True,
        )
        with threadpool_limits(limits=1):
            calibrated.fit(inner_X, inner_y)
        oof_probability[holdout_indices] = calibrated.predict_proba(
            X_train.iloc[holdout_indices]
        )[:, 1]

    if np.isnan(oof_probability).any():
        raise RuntimeError("Inner-CV threshold probabilities are incomplete.")
    false_positive_rate, true_positive_rate, thresholds = roc_curve(
        y_values, oof_probability
    )
    gmean = np.sqrt(true_positive_rate * (1.0 - false_positive_rate))
    finite = np.isfinite(thresholds)
    if not finite.any():
        raise RuntimeError("No finite inner-CV operating thresholds were produced.")
    best_score = float(np.max(gmean[finite]))
    best_indices = np.flatnonzero(finite & np.isclose(gmean, best_score))
    best_threshold = float(np.max(thresholds[best_indices]))
    return best_threshold, best_score


def _format_duration(seconds: float) -> str:
    total_seconds = max(0, int(round(seconds)))
    minutes, seconds_part = divmod(total_seconds, 60)
    hours, minutes = divmod(minutes, 60)
    if hours:
        return f"{hours} jam {minutes} menit {seconds_part} detik"
    if minutes:
        return f"{minutes} menit {seconds_part} detik"
    return f"{seconds_part} detik"


def _save_feature_diagnostics(
    selection_rows: list[dict[str, Any]],
) -> None:
    selections = pd.DataFrame(selection_rows)
    selections["Normalization"] = NORMALIZATION
    selections.to_csv(FEATURES_BY_FOLD_FILE, index=False)

    frequency = (
        selections.groupby(["Model", "K", "Feature"], as_index=False)
        .agg(
            SelectionFrequency=("UsedForModelFit", "mean"),
            NonzeroSelectionFrequency=("Selected", "mean"),
            FallbackFrequency=("FallbackSelected", "mean"),
            FitUseFrequency=("UsedForModelFit", "mean"),
            OuterFits=("Selected", "size"),
        )
    )
    frequency["Normalization"] = NORMALIZATION
    frequency.to_csv(FEATURE_FREQUENCY_FILE, index=False)

    sensitivity_rows: list[dict[str, Any]] = []
    for (model_name, k, repeat, fold), group in selections.groupby(
        ["Model", "K", "Repeat", "Fold"], sort=False
    ):
        absolute_coefficients = group["Coefficient"].abs().to_numpy(dtype=float)
        features = group["Feature"].tolist()
        for cutoff in LASSO_SENSITIVITY_THRESHOLDS:
            support = absolute_coefficients > cutoff
            fallback_used = not bool(support.any())
            if fallback_used and len(support):
                support[int(np.argmax(absolute_coefficients))] = True
            selected_count = int(support.sum())
            for feature, coefficient, is_selected in zip(
                features, absolute_coefficients, support
            ):
                sensitivity_rows.append(
                    {
                        "Normalization": NORMALIZATION,
                        "Model": model_name,
                        "K": int(k),
                        "Repeat": int(repeat),
                        "Fold": int(fold),
                        "CoefficientThreshold": cutoff,
                        "Feature": feature,
                        "AbsoluteCoefficient": float(coefficient),
                        "Selected": bool(is_selected),
                        "SelectedFeatureCount": selected_count,
                        "FallbackUsed": fallback_used,
                        "PrimaryThreshold": cutoff == SELECTION_TOLERANCE,
                    }
                )
    sensitivity = pd.DataFrame(sensitivity_rows)
    sensitivity.to_csv(LASSO_SENSITIVITY_FILE, index=False)
    if not sensitivity.empty:
        sensitivity_summary = (
            sensitivity.groupby(
                ["Model", "K", "CoefficientThreshold"], as_index=False
            )
            .agg(
                MeanSelectedFeatures=("SelectedFeatureCount", "mean"),
                MinSelectedFeatures=("SelectedFeatureCount", "min"),
                MaxSelectedFeatures=("SelectedFeatureCount", "max"),
                MeanFallbackRate=("FallbackUsed", "mean"),
                FeatureSelectionFrequency=("Selected", "mean"),
            )
        )
        fit_counts = (
            sensitivity[
                ["Model", "K", "CoefficientThreshold", "Repeat", "Fold"]
            ]
            .drop_duplicates()
            .groupby(["Model", "K", "CoefficientThreshold"], as_index=False)
            .size()
            .rename(columns={"size": "OuterFits"})
        )
        sensitivity_summary = sensitivity_summary.merge(
            fit_counts, on=["Model", "K", "CoefficientThreshold"], how="left"
        )
        sensitivity_summary["Normalization"] = NORMALIZATION
        sensitivity_summary.to_csv(
            OUTPUT_DIR / "lasso_threshold_sensitivity_summary.csv", index=False
        )
    fallback_summary = (
        selections.groupby(["Model", "K", "Repeat", "Fold"], as_index=False)
        .agg(FallbackUsed=("FallbackUsed", "max"))
        .groupby(["Model", "K"], as_index=False)
        .agg(
            FallbackCount=("FallbackUsed", "sum"),
            OuterFits=("FallbackUsed", "size"),
        )
    )
    fallback_summary["FallbackRate"] = (
        fallback_summary["FallbackCount"] / fallback_summary["OuterFits"]
    )
    fallback_summary["Normalization"] = NORMALIZATION
    fallback_summary.to_csv(FALLBACK_SUMMARY_FILE, index=False)

    pair_rows: list[dict[str, Any]] = []
    for (model_name, k), group in selections.groupby(["Model", "K"], sort=False):
        fold_sets = []
        for (repeat, fold), fold_data in group.groupby(["Repeat", "Fold"], sort=False):
            selected = set(fold_data.loc[fold_data["UsedForModelFit"], "Feature"])
            fold_sets.append((int(repeat), int(fold), selected))
        for left, right in itertools.combinations(fold_sets, 2):
            union = left[2] | right[2]
            similarity = (
                len(left[2] & right[2]) / len(union)
                if left[2] and right[2] and union
                else np.nan
            )
            pair_rows.append(
                {
                    "Normalization": NORMALIZATION,
                    "Model": model_name,
                    "K": k,
                    "Repeat_A": left[0],
                    "Fold_A": left[1],
                    "Repeat_B": right[0],
                    "Fold_B": right[1],
                    "Jaccard": similarity,
                }
            )

    pairwise = pd.DataFrame(
        pair_rows,
        columns=["Normalization", "Model", "K", "Repeat_A", "Fold_A", "Repeat_B", "Fold_B", "Jaccard"],
    )
    pairwise.to_csv(JACCARD_BY_FOLD_FILE, index=False)
    if pairwise.empty:
        summary = pd.DataFrame(
            columns=["Normalization", "Model", "K", "MeanJaccard", "SDJaccard", "PairCount"]
        )
    else:
        summary = (
            pairwise.groupby(["Normalization", "Model", "K"], as_index=False)
            .agg(MeanJaccard=("Jaccard", "mean"), SDJaccard=("Jaccard", "std"), PairCount=("Jaccard", "count"))
        )
    summary.to_csv(JACCARD_SUMMARY_FILE, index=False)


def _calibration_cv(y: pd.Series, random_state: int) -> StratifiedKFold:
    n_splits = min(CALIBRATION_SPLITS, int(y.value_counts().min()))
    if n_splits < 2:
        raise ValueError("Too few samples for calibration CV in the training partition.")
    return StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=random_state)


def _calibrated_outer_probability(
    estimator: Any,
    X_train: pd.DataFrame,
    y_train: pd.Series,
    X_validation: pd.DataFrame,
    random_state: int,
) -> np.ndarray:
    """Fit calibration only on a training partition and score its held-out fold."""
    calibrated = CalibratedClassifierCV(
        estimator=estimator,
        method="sigmoid",
        cv=_calibration_cv(y_train, random_state),
        ensemble=True,
    )
    with threadpool_limits(limits=1):
        calibrated.fit(X_train, y_train)
    return calibrated.predict_proba(X_validation)[:, 1]


def main() -> None:
    if not INPUT_FILE.exists():
        raise FileNotFoundError(
            f"Preprocessed data not found: {INPUT_FILE}. Run preprocessing.py first."
        )
    if not PREPROCESSING_METADATA_FILE.is_file():
        raise FileNotFoundError(
            f"Preprocessing provenance not found: {PREPROCESSING_METADATA_FILE}. "
            "Run the no-normalization preprocessing.py first."
        )
    preprocessing_metadata = json.loads(
        PREPROCESSING_METADATA_FILE.read_text(encoding="utf-8")
    )
    if preprocessing_metadata.get("Normalization") is not NORMALIZATION:
        raise ValueError(
            "Training refuses preprocessing artifacts not marked Normalization=False."
        )

    data = pd.read_csv(INPUT_FILE)
    if TARGET_COLUMN not in data.columns:
        raise ValueError(f"Target column {TARGET_COLUMN!r} is missing.")
    if data.empty:
        raise ValueError("Preprocessed dataset is empty.")

    y = data[TARGET_COLUMN].astype(int).reset_index(drop=True)
    X = data.drop(columns=[TARGET_COLUMN]).reset_index(drop=True)
    if not all(pd.api.types.is_numeric_dtype(dtype) for dtype in X.dtypes):
        raise ValueError("All model features must be numeric before nested CV.")
    if "age" not in X.columns:
        raise ValueError("The age-only comparator requires an 'age' feature.")
    if y.nunique() != 2 or set(y.unique()) != {0, 1}:
        raise ValueError("Target labels must contain exactly the binary values {0, 1}.")
    X = X.astype(float)
    sample_ids = np.arange(len(data), dtype=int)
    minority_count = int(y.value_counts().min())
    if K_FOLDS > minority_count:
        raise ValueError(
            f"K_FOLDS={K_FOLDS} is invalid; each class needs at least K_FOLDS samples."
        )

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    signature = _experiment_signature()
    checkpoint_dir = OUTPUT_DIR / "checkpoints" / signature
    memory_dir = OUTPUT_DIR / "joblib_cache" / signature
    checkpoint_dir.mkdir(parents=True, exist_ok=True)
    # Avoid mmap-held cache files on Windows: they can block cache eviction and
    # checkpoint/process cleanup. The preprocessed matrix is small enough to load
    # cached arrays into worker memory without material RAM duplication concerns.
    memory = Memory(location=memory_dir, verbose=0, mmap_mode=None, compress=False)
    memory.reduce_size(bytes_limit=CACHE_MAX_BYTES)

    all_selection_rows: list[dict[str, Any]] = []
    all_parameter_rows: list[dict[str, Any]] = []
    all_prediction_frames: list[pd.DataFrame] = []
    total_fits_this_run = 0
    start_time = time.perf_counter()
    model_names = list(models)
    k = K_FOLDS
    total_folds = N_REPEATS * k

    print("NESTED REPEATED STRATIFIED CROSS-VALIDATION")
    print("=" * 78)
    print(f"Dataset: {len(X):,} rows, {X.shape[1]} original features")
    print(f"Outer and inner K: {K_FOLDS}; repeats: {N_REPEATS}")
    print("Hyperparameter selection metric: ROC-AUC")
    print(
        "Operating threshold: maximize calibrated inner-OOF G-Mean; "
        f"LASSO coefficient cutoff={SELECTION_TOLERANCE:g}"
    )
    print("Normalization=False: raw features; no StandardScaler")
    print("Per fold: L1 Logistic LASSO -> undersampling -> classifier")
    print(
        f"GridSearch: n_jobs={N_JOBS}, pre_dispatch={PRE_DISPATCH}; "
        f"local SSD cache cap={CACHE_MAX_BYTES / 1024**3:.1f} GiB, serial prewarm enabled"
    )
    print(
        f"Additional comparisons: {AGE_ONLY_MODEL}; LASSO coefficient thresholds "
        f"{LASSO_SENSITIVITY_THRESHOLDS} (performance evaluated on outer folds)"
    )
    print(f"Output folder: {OUTPUT_DIR}")
    print("=" * 78, flush=True)

    for repeat in range(1, N_REPEATS + 1):
        repeat_start = time.perf_counter()
        outer_cv = StratifiedKFold(
            n_splits=OUTER_SPLITS,
            shuffle=True,
            random_state=RANDOM_STATE + repeat - 1,
        )
        outer_splits = list(outer_cv.split(X, y))

        for fold, (train_idx, validation_idx) in enumerate(outer_splits, start=1):
            fold_start = time.perf_counter()
            X_train, y_train = X.iloc[train_idx], y.iloc[train_idx]
            X_validation, y_validation = X.iloc[validation_idx], y.iloc[validation_idx]
            inner_n_splits = INNER_SPLITS
            if int(y_train.value_counts().min()) < inner_n_splits:
                raise ValueError(
                    f"Not enough minority samples in outer training for K={k}, "
                    f"repeat={repeat}, fold={fold}; inner K is also {inner_n_splits}."
                )
            inner_cv = StratifiedKFold(
                n_splits=inner_n_splits,
                shuffle=True,
                random_state=RANDOM_STATE + 1000 * repeat + 10 * k + fold,
            )
            inner_splits = list(inner_cv.split(X_train, y_train))
            fold_artifacts: dict[str, dict[str, Any]] = {}
            lasso_sensitivity_frames: list[pd.DataFrame] = []

            print("\n" + "-" * 78, flush=True)
            print(
                f"K={k} | Repeat {repeat}/{N_REPEATS} | Outer fold {fold}/{k} "
                f"| train={len(train_idx):,} | validation={len(validation_idx):,}",
                flush=True,
            )
            print("-" * 78, flush=True)

            print(f"\nNormalization=False | fitur mentah: {X_train.shape}")

            for model_name in model_names:
                model_start = time.perf_counter()
                checkpoint_path = _checkpoint_file(
                    checkpoint_dir, repeat, fold, model_name
                )
                if checkpoint_path.exists():
                    artifact = load(checkpoint_path)
                    valid_checkpoint = _valid_checkpoint_artifact(
                        artifact, signature, model_name, repeat, fold
                    )
                    if not valid_checkpoint:
                        raise ValueError(
                            f"Invalid or stale checkpoint: {checkpoint_path}. "
                            "Move aside this checkpoint folder before continuing."
                        )
                    print(
                        f"  [CHECKPOINT] {model_name} fold {fold}, repeat {repeat}: "
                        f"dipulihkan (status={artifact['stage']})",
                        flush=True,
                    )
                else:
                    artifact = {}

                if artifact.get("stage") != "complete":
                    if artifact.get("stage") == "tuned":
                        best_pipeline = artifact["best_pipeline"]
                        best_pipeline.set_params(memory=memory)
                        best_params = artifact["best_params"]
                        best_score = float(artifact["best_score"])
                        feature_rows = artifact["feature_rows"]
                        operating_threshold = float(artifact["OperatingThreshold"])
                        threshold_gmean = float(artifact["InnerThresholdGMean"])
                        print(
                            f"  [RESUME] {model_name}: tuning sudah tersimpan; lanjut kalibrasi/prediksi",
                            flush=True,
                        )
                    else:
                        search_space = {
                            **model_param_grids[model_name],
                            "feature_selection__C": list(LASSO_C_VALUES),
                        }
                        cached_search_pipeline = _pipeline_for(
                            models[model_name], memory=memory
                        )
                        _warm_grid_cache(
                            cached_search_pipeline, X_train, y_train, inner_splits,
                            search_space,
                        )
                        search = GridSearchCV(
                            estimator=cached_search_pipeline,
                            param_grid=search_space,
                            scoring="roc_auc",
                            cv=inner_splits,
                            refit=True,
                            n_jobs=N_JOBS,
                            pre_dispatch=PRE_DISPATCH,
                            return_train_score=False,
                            error_score="raise",
                        )
                        candidate_count = int(np.prod([
                            len(values) for values in search_space.values()
                        ]))
                        print(
                            f"  [{model_name}] {candidate_count:,} kombinasi x "
                            f"{inner_n_splits} inner folds = "
                            f"{candidate_count * inner_n_splits:,} fit; mulai...",
                            flush=True,
                        )
                        with threadpool_limits(limits=1):
                            with parallel_backend("threading", n_jobs=N_JOBS):
                                search.fit(X_train, y_train)
                        total_fits_this_run += (
                            len(search.cv_results_["params"]) * inner_n_splits
                        )
                        best_pipeline = search.best_estimator_
                        best_pipeline.set_params(memory=memory)
                        best_params = search.best_params_
                        best_score = float(search.best_score_)
                        operating_threshold, threshold_gmean = _select_inner_gmean_threshold(
                            best_pipeline,
                            X_train,
                            y_train,
                            inner_splits,
                            RANDOM_STATE + 30000 + 1000 * repeat + 10 * k + fold,
                        )
                        selector = best_pipeline.named_steps["feature_selection"]
                        selector_support = selector.get_support()
                        nonzero_support = selector.nonzero_support_
                        fallback_support = np.zeros(len(X.columns), dtype=bool)
                        if selector.fallback_used_:
                            fallback_support[selector.fallback_index_] = True
                        feature_rows = []
                        for feature_index, (feature, is_selected, coefficient) in enumerate(
                            zip(X.columns, nonzero_support, selector.coefficients_)
                        ):
                            feature_rows.append(
                                {
                                    "Model": model_name,
                                    "K": k,
                                    "Repeat": repeat,
                                    "Fold": fold,
                                    "Feature": feature,
                                    "Selected": bool(is_selected),
                                    "FallbackSelected": bool(fallback_support[feature_index]),
                                    "FallbackUsed": bool(selector.fallback_used_),
                                    "UsedForModelFit": bool(selector_support[feature_index]),
                                    "Coefficient": float(coefficient),
                                    "LassoC": float(best_params["feature_selection__C"]),
                                    "CoefficientThreshold": SELECTION_TOLERANCE,
                                    "Normalization": NORMALIZATION,
                                }
                            )
                        artifact = {
                            "schema": CHECKPOINT_SCHEMA,
                            "Normalization": NORMALIZATION,
                            "signature": signature,
                            "stage": "tuned",
                            "best_pipeline": best_pipeline,
                            "best_params": best_params,
                            "best_score": best_score,
                            "OperatingThreshold": operating_threshold,
                            "InnerThresholdGMean": threshold_gmean,
                            "feature_rows": feature_rows,
                            "Model": model_name,
                            "Repeat": repeat,
                            "Fold": fold,
                        }
                        _save_checkpoint(checkpoint_path, artifact)
                        print(
                            f"  [TUNED] {model_name}: {_format_duration(time.perf_counter() - model_start)} "
                            f"| ROC-AUC={best_score:.4f}; checkpoint disimpan",
                            flush=True,
                        )

                    selector = best_pipeline.named_steps["feature_selection"]
                    selected_count = int(selector.get_support().sum())
                    nonzero_count = int(selector.nonzero_support_.sum())
                    fallback_note = " (fallback dipakai)" if selector.fallback_used_ else ""
                    print(
                        f"  [LASSO] {model_name}: {selected_count}/{X.shape[1]} fitur "
                        f"digunakan (nonzero={nonzero_count}, "
                        f"C={best_params['feature_selection__C']:g}){fallback_note}",
                        flush=True,
                    )

                    calibration_n_splits = min(
                        CALIBRATION_SPLITS, int(y_train.value_counts().min())
                    )
                    if calibration_n_splits < 2:
                        raise ValueError(
                            f"Not enough samples for calibration CV at K={k}, "
                            f"repeat={repeat}, fold={fold}."
                        )
                    calibration_cv = StratifiedKFold(
                        n_splits=calibration_n_splits,
                        shuffle=True,
                        random_state=RANDOM_STATE + 20000 + 1000 * repeat + 10 * k + fold,
                    )
                    calibrated = CalibratedClassifierCV(
                        estimator=best_pipeline,
                        method="sigmoid",
                        cv=calibration_cv,
                        ensemble=True,
                    )
                    with threadpool_limits(limits=1):
                        calibrated.fit(X_train, y_train)
                    probability = calibrated.predict_proba(X_validation)[:, 1]
                    predicted, probability = _metrics_for_fold(
                        y_validation.to_numpy(), probability, operating_threshold
                    )
                    prediction_frame = pd.DataFrame(
                        {
                            "Normalization": NORMALIZATION,
                            "Model": model_name,
                            "K": k,
                            "Repeat": repeat,
                            "Fold": fold,
                            "SplitID": make_split_id(k, repeat, fold),
                            "SampleID": sample_ids[validation_idx],
                            "Actual": y_validation.to_numpy(),
                            "Predicted": predicted,
                            "Probability": probability,
                            "DecisionThreshold": operating_threshold,
                            "OperatingThreshold": operating_threshold,
                            "SelectedModel": False,
                            "SourceModel": model_name,
                        }
                    )
                    parameter_row = {
                        "Normalization": NORMALIZATION,
                        "Model": model_name,
                        "K": k,
                        "Repeat": repeat,
                        "Fold": fold,
                        "Params": json.dumps(_clean_model_params(best_params), sort_keys=True),
                        "LassoC": float(best_params["feature_selection__C"]),
                        "InnerScore": best_score,
                        "InnerScoring": "roc_auc",
                        "OperatingThreshold": operating_threshold,
                        "InnerThresholdGMean": threshold_gmean,
                        "SelectedByInnerCV": False,
                    }
                    artifact = {
                        "schema": CHECKPOINT_SCHEMA,
                        "Normalization": NORMALIZATION,
                        "signature": signature,
                        "stage": "complete",
                        "best_score": best_score,
                        "best_params": best_params,
                        "OperatingThreshold": operating_threshold,
                        "InnerThresholdGMean": threshold_gmean,
                        "prediction": prediction_frame,
                        "parameter": parameter_row,
                        "feature_rows": feature_rows,
                        "Model": model_name,
                        "Repeat": repeat,
                        "Fold": fold,
                    }
                    _save_checkpoint(checkpoint_path, artifact)
                    print(
                        f"  [SAVED] {model_name}: hasil model-fold dan prediksi tersimpan "
                        f"({_format_duration(time.perf_counter() - model_start)})",
                        flush=True,
                    )

                if artifact.get("stage") != "complete":
                    raise RuntimeError(
                        f"Checkpoint {checkpoint_path} is not complete after calibration."
                    )
                else:
                    operating_threshold = float(artifact["OperatingThreshold"])
                    threshold_gmean = float(artifact["InnerThresholdGMean"])
                fold_artifacts[model_name] = artifact
                base_pipeline = _pipeline_for(models[model_name], memory=memory).set_params(
                    **artifact["best_params"]
                )
                for cutoff in LASSO_SENSITIVITY_THRESHOLDS:
                    sensitivity_model_name = (
                        f"{LASSO_SENSITIVITY_PREDICTIONS_PREFIX} | {model_name} "
                        f"| cutoff={cutoff:g}"
                    )
                    sensitivity_key = f"{model_name}|cutoff={cutoff:g}"
                    sensitivity_checkpoint = _analysis_checkpoint_file(
                        checkpoint_dir, repeat, fold, "lasso_sensitivity", sensitivity_key
                    )
                    if sensitivity_checkpoint.exists():
                        sensitivity_artifact = load(sensitivity_checkpoint)
                        if not _valid_analysis_checkpoint(
                            sensitivity_artifact, signature, "lasso_sensitivity",
                            sensitivity_model_name, repeat, fold, sensitivity_key,
                        ):
                            raise ValueError(
                                f"Invalid LASSO sensitivity checkpoint: {sensitivity_checkpoint}"
                            )
                    else:
                        if cutoff == SELECTION_TOLERANCE:
                            sensitivity_prediction = artifact["prediction"].copy()
                            sensitivity_threshold = float(artifact["OperatingThreshold"])
                            sensitivity_threshold_gmean = float(
                                artifact["InnerThresholdGMean"]
                            )
                        else:
                            sensitivity_estimator = clone(base_pipeline).set_params(
                                feature_selection__threshold=cutoff
                            )
                            sensitivity_threshold, sensitivity_threshold_gmean = (
                                _select_inner_gmean_threshold(
                                    sensitivity_estimator,
                                    X_train,
                                    y_train,
                                    inner_splits,
                                    RANDOM_STATE + 40000 + 1000 * repeat + 100 * fold
                                    + int(round(cutoff * 1_000_000)),
                                )
                            )
                            sensitivity_probability = _calibrated_outer_probability(
                                sensitivity_estimator,
                                X_train,
                                y_train,
                                X_validation,
                                RANDOM_STATE + 20000 + 1000 * repeat + 10 * k + fold,
                            )
                            sensitivity_predicted, sensitivity_probability = _metrics_for_fold(
                                y_validation.to_numpy(),
                                sensitivity_probability,
                                sensitivity_threshold,
                            )
                            sensitivity_prediction = pd.DataFrame(
                                {
                                    "Normalization": NORMALIZATION,
                                    "Model": sensitivity_model_name,
                                    "K": k,
                                    "Repeat": repeat,
                                    "Fold": fold,
                                    "SplitID": make_split_id(k, repeat, fold),
                                    "SampleID": sample_ids[validation_idx],
                                    "Actual": y_validation.to_numpy(),
                                    "Predicted": sensitivity_predicted,
                                    "Probability": sensitivity_probability,
                                    "DecisionThreshold": sensitivity_threshold,
                                    "OperatingThreshold": sensitivity_threshold,
                                    "SelectedModel": False,
                                    "SourceModel": model_name,
                                }
                            )
                        sensitivity_prediction["Model"] = sensitivity_model_name
                        sensitivity_prediction["SourceModel"] = model_name
                        sensitivity_prediction["LassoCoefficientThreshold"] = cutoff
                        sensitivity_artifact = {
                            "schema": CHECKPOINT_SCHEMA,
                            "Normalization": NORMALIZATION,
                            "signature": signature,
                            "stage": "complete",
                            "task": "lasso_sensitivity",
                            "analysis_key": sensitivity_key,
                            "Model": sensitivity_model_name,
                            "Repeat": repeat,
                            "Fold": fold,
                            "best_params": dict(artifact["best_params"]),
                            "best_score": float(artifact["best_score"]),
                            "OperatingThreshold": sensitivity_threshold,
                            "InnerThresholdGMean": sensitivity_threshold_gmean,
                            "prediction": sensitivity_prediction,
                            "parameter": {
                                "Normalization": NORMALIZATION,
                                "Model": sensitivity_model_name,
                                "SourceModel": model_name,
                                "CoefficientThreshold": cutoff,
                                "OperatingThreshold": sensitivity_threshold,
                                "InnerThresholdGMean": sensitivity_threshold_gmean,
                            },
                        }
                        _save_checkpoint(sensitivity_checkpoint, sensitivity_artifact)
                    sensitivity_prediction = sensitivity_artifact["prediction"].copy()
                    sensitivity_prediction["LassoCoefficientThreshold"] = cutoff
                    lasso_sensitivity_frames.append(sensitivity_prediction)
                selected_features = [
                    row["Feature"]
                    for row in artifact["feature_rows"]
                    if row["UsedForModelFit"]
                ]
                print(f"\nHASIL SELEKSI FITUR - {model_name}")
                print(f"Repeat         : {repeat}")
                print(f"Fold           : {fold}")
                print(f"Fitur sebelum  : {X.shape[1]}")
                print(f"Fitur sesudah  : {len(selected_features)}")
                print(f"C terbaik      : {artifact['parameter']['LassoC']}")
                print("Fitur terpilih:")
                for feature in selected_features:
                    print(f"  - {feature}")
                print("-" * 60, flush=True)

            # Independent comparator: age alone, with the existing logistic-regression
            # classifier grid reused verbatim and no LASSO feature-selection step.
            X_train_age = X_train[["age"]]
            X_validation_age = X_validation[["age"]]
            age_analysis_key = "age_only_logistic_regression"
            age_checkpoint = _analysis_checkpoint_file(
                checkpoint_dir, repeat, fold, "age_only", age_analysis_key
            )
            if age_checkpoint.exists():
                age_artifact = load(age_checkpoint)
                if not _valid_analysis_checkpoint(
                    age_artifact, signature, "age_only", AGE_ONLY_MODEL,
                    repeat, fold, age_analysis_key,
                ):
                    raise ValueError(f"Invalid age-only checkpoint: {age_checkpoint}")
            else:
                age_search_pipeline = _age_only_pipeline(memory=memory)
                _warm_grid_cache(
                    age_search_pipeline,
                    X_train_age,
                    y_train,
                    inner_splits,
                    model_param_grids["Logistic Regression"],
                )
                age_search = GridSearchCV(
                    estimator=age_search_pipeline,
                    param_grid=model_param_grids["Logistic Regression"],
                    scoring="roc_auc",
                    cv=inner_splits,
                    refit=True,
                    n_jobs=N_JOBS,
                    pre_dispatch=PRE_DISPATCH,
                    return_train_score=False,
                    error_score="raise",
                )
                with threadpool_limits(limits=1):
                    with parallel_backend("threading", n_jobs=N_JOBS):
                        age_search.fit(X_train_age, y_train)
                age_pipeline = age_search.best_estimator_
                age_threshold, age_threshold_gmean = _select_inner_gmean_threshold(
                    age_pipeline,
                    X_train_age,
                    y_train,
                    inner_splits,
                    RANDOM_STATE + 50000 + 1000 * repeat + 10 * k + fold,
                )
                age_probability = _calibrated_outer_probability(
                    age_pipeline,
                    X_train_age,
                    y_train,
                    X_validation_age,
                    RANDOM_STATE + 20000 + 1000 * repeat + 10 * k + fold,
                )
                age_predicted, age_probability = _metrics_for_fold(
                    y_validation.to_numpy(), age_probability, age_threshold
                )
                age_prediction = pd.DataFrame(
                    {
                        "Normalization": NORMALIZATION,
                        "Model": AGE_ONLY_MODEL,
                        "K": k,
                        "Repeat": repeat,
                        "Fold": fold,
                        "SampleID": sample_ids[validation_idx],
                        "Actual": y_validation.to_numpy(),
                        "Predicted": age_predicted,
                        "Probability": age_probability,
                        "DecisionThreshold": age_threshold,
                        "OperatingThreshold": age_threshold,
                        "SelectedModel": False,
                        "SourceModel": AGE_ONLY_MODEL,
                    }
                )
                age_prediction["SplitID"] = make_split_id(k, repeat, fold)
                age_best_params = dict(age_search.best_params_)
                age_best_params["model__l1_ratio"] = float(
                    age_best_params.get("model__l1_ratio", 0.0)
                )
                age_parameter = {
                    "Normalization": NORMALIZATION,
                    "Model": AGE_ONLY_MODEL,
                    "K": k,
                    "Repeat": repeat,
                    "Fold": fold,
                    "Params": json.dumps(
                        _clean_model_params(age_best_params), sort_keys=True
                    ),
                    "LassoC": np.nan,
                    "InnerScore": float(age_search.best_score_),
                    "InnerScoring": "roc_auc",
                    "OperatingThreshold": age_threshold,
                    "InnerThresholdGMean": age_threshold_gmean,
                    "SelectedByInnerCV": False,
                }
                age_artifact = {
                    "schema": CHECKPOINT_SCHEMA,
                    "Normalization": NORMALIZATION,
                    "signature": signature,
                    "stage": "complete",
                    "task": "age_only",
                    "analysis_key": age_analysis_key,
                    "Model": AGE_ONLY_MODEL,
                    "Repeat": repeat,
                    "Fold": fold,
                    "best_params": age_best_params,
                    "best_score": float(age_search.best_score_),
                    "OperatingThreshold": age_threshold,
                    "InnerThresholdGMean": age_threshold_gmean,
                    "prediction": age_prediction,
                    "parameter": age_parameter,
                }
                _save_checkpoint(age_checkpoint, age_artifact)
            age_prediction = age_artifact["prediction"].copy()
            all_prediction_frames.append(age_prediction)
            all_prediction_frames.extend(lasso_sensitivity_frames)
            all_parameter_rows.append(dict(age_artifact["parameter"]))

            best_model_name = max(
                model_names,
                key=lambda name: float(fold_artifacts[name]["best_score"]),
            )
            for model_name in model_names:
                artifact = fold_artifacts[model_name]
                prediction_frame = artifact["prediction"].copy()
                is_selected = model_name == best_model_name
                prediction_frame["SelectedModel"] = is_selected
                all_prediction_frames.append(prediction_frame)
                parameter_row = dict(artifact["parameter"])
                parameter_row["SelectedByInnerCV"] = is_selected
                all_parameter_rows.append(parameter_row)
                all_selection_rows.extend(artifact["feature_rows"])

            selected_rows = fold_artifacts[best_model_name]["prediction"].copy()
            selected_rows["Model"] = "Nested model-selection procedure"
            selected_rows["SelectedModel"] = True
            all_prediction_frames.append(selected_rows)

            print(
                f"\n  MODEL PILIHAN INNER CV: {best_model_name} "
                f"(ROC-AUC={fold_artifacts[best_model_name]['best_score']:.4f})",
                flush=True,
            )
            fold_elapsed = time.perf_counter() - fold_start
            completed_folds = (repeat - 1) * k + fold
            average_fold_seconds = (time.perf_counter() - start_time) / completed_folds
            eta_seconds = average_fold_seconds * (total_folds - completed_folds)
            print(
                f"  FOLD {fold}/{k} SELESAI dalam {_format_duration(fold_elapsed)} "
                f"| total repeat {repeat}: {_format_duration(time.perf_counter() - repeat_start)} "
                f"| progres {completed_folds}/{total_folds} "
                f"| estimasi sisa {_format_duration(eta_seconds)}",
                flush=True,
            )
            memory.reduce_size(bytes_limit=CACHE_MAX_BYTES)

    if not all_prediction_frames:
        raise RuntimeError("No completed model-fold checkpoints were found or produced.")
    combined_predictions = pd.concat(all_prediction_frames, ignore_index=True)
    combined_predictions["SplitID"] = combined_predictions.apply(
        lambda row: make_split_id(
            int(row["K"]), int(row["Repeat"]), int(row["Fold"])
        ),
        axis=1,
    )
    combined_predictions = validate_oof_predictions(
        combined_predictions,
        y,
        k_folds=K_FOLDS,
        n_repeats=N_REPEATS,
        random_state=RANDOM_STATE,
        normalization=NORMALIZATION,
        expected_models=build_expected_oof_models(LASSO_SENSITIVITY_THRESHOLDS),
    )
    combined_predictions = combined_predictions.sort_values(
        ["Model", "K", "Repeat", "Fold", "SampleID"],
        kind="stable",
    ).reset_index(drop=True)
    _write_csv_atomic(combined_predictions, PREDICTIONS_FILE)
    _write_csv_atomic(pd.DataFrame(all_parameter_rows), PARAMETERS_FILE)
    _save_feature_diagnostics(all_selection_rows)
    print("\n" + "=" * 78)
    print(
        f"TRAINING SELESAI dalam {_format_duration(time.perf_counter() - start_time)} "
        f"| inner fits pada sesi ini={total_fits_this_run:,}"
    )
    print(f"OOF predictions: {PREDICTIONS_FILE}")
    print(f"Checkpoints: {checkpoint_dir}")
    print(f"Pipeline cache: {memory_dir}")
    print("=" * 78)


if __name__ == "__main__":
    main()
