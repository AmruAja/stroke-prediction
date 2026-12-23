"""Validation helpers for repeated nested-CV out-of-fold artifacts."""

from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedKFold


PRIMARY_CLASSIFIER_NAMES = {
    "Logistic Regression",
    "Random Forest",
    "XGBoost",
    "KNN",
    "SVM",
    "MLP",
    "CatBoost",
}
AGE_ONLY_MODEL = "Age-only Logistic Regression"
NESTED_SELECTION_MODEL = "Nested model-selection procedure"


def make_split_id(k_folds: int, repeat: int, fold: int) -> str:
    """Return a deterministic identifier for one repeated-CV split."""
    return f"K{k_folds}_R{repeat}_F{fold}"


def build_expected_oof_models(
    sensitivity_thresholds: tuple[float, ...] = (0.001, 0.01, 0.05),
) -> set[str]:
    """Build primary classifiers and all configured experiment variants."""
    expected = set(PRIMARY_CLASSIFIER_NAMES)
    expected.update({AGE_ONLY_MODEL, NESTED_SELECTION_MODEL})
    for model in PRIMARY_CLASSIFIER_NAMES:
        for cutoff in sensitivity_thresholds:
            expected.add(f"LASSO sensitivity | {model} | cutoff={cutoff:g}")
    return expected


def validate_oof_predictions(
    predictions: pd.DataFrame,
    labels: pd.Series | np.ndarray,
    *,
    k_folds: int,
    n_repeats: int,
    random_state: int,
    normalization: bool = False,
    expected_models: set[str] | None = None,
) -> pd.DataFrame:
    """Require exact per-fold IDs and labels for every model and repeat."""
    predictions = predictions.copy()
    required = {
        "Normalization", "Model", "K", "Repeat", "Fold", "SplitID", "SampleID", "Actual",
        "Predicted", "Probability", "DecisionThreshold", "OperatingThreshold",
    }
    missing = required.difference(predictions.columns)
    if missing:
        raise ValueError(f"OOF predictions are missing columns: {sorted(missing)}")
    if predictions.empty:
        raise ValueError("OOF predictions are empty.")
    if not predictions["Normalization"].eq(normalization).all():
        raise ValueError(
            f"OOF artifacts must have Normalization={normalization}."
        )
    if predictions["Model"].isna().any() or predictions["Model"].astype(str).str.strip().eq("").any():
        raise ValueError("OOF predictions contain an empty Model value.")

    expected_labels = np.asarray(labels, dtype=int)
    if expected_labels.ndim != 1 or len(expected_labels) == 0:
        raise ValueError("Expected labels must be a non-empty one-dimensional sequence.")
    if not np.isin(expected_labels, [0, 1]).all():
        raise ValueError("Expected labels must contain only binary values {0, 1}.")
    if np.bincount(expected_labels, minlength=2).min() < k_folds:
        raise ValueError("Each class must contain at least K_FOLDS samples.")

    for column in ("K", "Repeat", "Fold", "SampleID", "Actual"):
        numeric = pd.to_numeric(predictions[column], errors="coerce")
        if numeric.isna().any() or not np.equal(numeric, np.floor(numeric)).all():
            raise ValueError(f"OOF column {column} must contain finite integers only.")
        predictions[column] = numeric.astype(int)

    expected_repeats = set(range(1, n_repeats + 1))
    expected_folds = set(range(1, k_folds + 1))
    if set(predictions["K"].unique()) != {k_folds}:
        raise ValueError(f"OOF K values must equal {{{k_folds}}}.")
    if set(predictions["Repeat"].unique()) != expected_repeats:
        raise ValueError(
            f"OOF repeat values must equal {sorted(expected_repeats)}."
        )
    if set(predictions["Fold"].unique()) != expected_folds:
        raise ValueError(f"OOF fold values must equal {sorted(expected_folds)}.")

    duplicate_keys = ["Model", "K", "Repeat", "Fold", "SampleID"]
    duplicate_rows = predictions.duplicated(duplicate_keys, keep=False)
    if duplicate_rows.any():
        duplicates = (
            predictions.loc[duplicate_rows, duplicate_keys]
            .drop_duplicates()
            .head(5)
            .to_dict("records")
        )
        raise ValueError(f"Duplicate OOF row found for model/repeat/fold/SampleID: {duplicates}")

    expected_sample_ids = np.arange(len(expected_labels), dtype=int)
    if predictions["SampleID"].lt(0).any() or predictions["SampleID"].ge(len(expected_labels)).any():
        raise ValueError("OOF SampleID values must index dataset rows from 0 to len(labels)-1.")

    models = predictions["Model"].dropna().astype(str).unique()
    if expected_models is not None:
        observed_models = set(models)
        missing_models = sorted(set(expected_models) - observed_models)
        unexpected_models = sorted(observed_models - set(expected_models))
        if missing_models or unexpected_models:
            raise ValueError(
                f"OOF classifier coverage mismatch; missing_models={missing_models[:10]}, "
                f"unexpected_models={unexpected_models[:10]}."
            )

    split_ids = (
        predictions[["K", "Repeat", "Fold", "SplitID"]]
        .drop_duplicates()
    )
    for row in split_ids.itertuples(index=False, name=None):
        k_value, repeat_value, fold_value, recorded_split_id = row
        expected_split_id = make_split_id(
            int(k_value), int(repeat_value), int(fold_value)
        )
        if str(recorded_split_id) != expected_split_id:
            raise ValueError(
                f"Invalid SplitID for K={k_value}, Repeat={repeat_value}, "
                f"Fold={fold_value}: expected {expected_split_id}, got {recorded_split_id}."
            )

    models = predictions["Model"].dropna().astype(str).unique()

    expected_by_repeat_fold: dict[tuple[int, int], np.ndarray] = {}
    for repeat in sorted(expected_repeats):
        splitter = StratifiedKFold(
            n_splits=k_folds,
            shuffle=True,
            random_state=random_state + repeat - 1,
        )
        splits = list(splitter.split(expected_sample_ids, expected_labels))
        for fold, (_, validation_indices) in enumerate(splits, start=1):
            expected_by_repeat_fold[(repeat, fold)] = validation_indices

    for (model, repeat, fold), group in predictions.groupby(
        ["Model", "Repeat", "Fold"], sort=False
    ):
        sample_ids = group["SampleID"].to_numpy(dtype=int)
        expected_ids = expected_by_repeat_fold[(int(repeat), int(fold))]
        if len(sample_ids) != len(expected_ids) or not np.array_equal(
            np.sort(sample_ids), np.sort(expected_ids)
        ):
            missing_ids = sorted(set(expected_ids) - set(sample_ids))[:5]
            extra_ids = sorted(set(sample_ids) - set(expected_ids))[:5]
            raise ValueError(
                f"Wrong OOF SampleID coverage for Model={model!r}, repeat={repeat}, "
                f"fold={fold}; missing={missing_ids}, unexpected={extra_ids}."
            )

        labels_by_id = pd.Series(expected_labels, index=expected_sample_ids)
        actual_by_id = group.set_index("SampleID")["Actual"]
        expected_actual = labels_by_id.reindex(actual_by_id.index).to_numpy(dtype=int)
        actual_values = actual_by_id.to_numpy(dtype=int)
        if not np.array_equal(actual_values, expected_actual):
            raise ValueError(
                f"Actual labels do not match dataset SampleID order for Model={model!r}, "
                f"repeat={repeat}, fold={fold}."
            )

    for model in models:
        for repeat in sorted(expected_repeats):
            repeat_groups = predictions[
                (predictions["Model"] == model)
                & (predictions["Repeat"] == repeat)
            ]
            observed_ids = repeat_groups["SampleID"].to_numpy(dtype=int)
            if len(observed_ids) != len(expected_labels) or set(observed_ids) != set(expected_sample_ids):
                missing_ids = sorted(set(expected_sample_ids) - set(observed_ids))[:5]
                extra_ids = sorted(set(observed_ids) - set(expected_sample_ids))[:5]
                raise ValueError(
                    f"OOF repeat lost or duplicated samples for Model={model!r}, repeat={repeat}; "
                    f"missing={missing_ids}, unexpected={extra_ids}."
                )

    probability = pd.to_numeric(predictions["Probability"], errors="coerce")
    if probability.isna().any() or not np.isfinite(probability.to_numpy(dtype=float)).all():
        raise ValueError("OOF Probability values must be finite.")
    if ((probability < 0.0) | (probability > 1.0)).any():
        raise ValueError("OOF Probability values must be within [0, 1].")

    return predictions