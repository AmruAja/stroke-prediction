"""Summarize nested repeated-CV predictions and paired comparisons."""

from __future__ import annotations

import json
from itertools import combinations
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import t as student_t
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    balanced_accuracy_score,
    brier_score_loss,
    confusion_matrix,
    fbeta_score,
    f1_score,
    matthews_corrcoef,
    precision_score,
    roc_auc_score,
)

from cv_config import K_FOLDS, N_REPEATS, RANDOM_STATE
from oof_validation import (
    build_expected_oof_models,
    validate_oof_predictions,
)


BASE_DIR = Path(__file__).resolve().parent.parent
NORMALIZATION = False
EXPERIMENT_VARIANT = "no_normalization"
PREDICTIONS_FILE = (
    BASE_DIR / "model_training" / EXPERIMENT_VARIANT / f"K_{K_FOLDS}" / "training_predictions.csv"
)
PREPROCESSED_FILE = (
    BASE_DIR / "preprocessing" / EXPERIMENT_VARIANT / "preprocessed_data.csv"
)
PREPROCESSING_METADATA_FILE = (
    BASE_DIR / "preprocessing" / EXPERIMENT_VARIANT / "preprocessing_metadata.json"
)
OUTPUT_DIR = BASE_DIR / "evaluation" / EXPERIMENT_VARIANT / f"K_{K_FOLDS}"
SUMMARY_FILE = OUTPUT_DIR / "evaluation_results.csv"
FOLD_METRICS_FILE = OUTPUT_DIR / "fold_metrics.csv"
REPEAT_METRICS_FILE = OUTPUT_DIR / "repeat_metrics.csv"
REPEATED_OOF_FILE = OUTPUT_DIR / "repeated_oof_metrics.csv"
PAIRED_FILE = OUTPUT_DIR / "paired_comparisons.csv"
NESTED_SELECTION_FILE = OUTPUT_DIR / "nested_model_selection_results.csv"
CALIBRATION_FILE = OUTPUT_DIR / "calibration_curve_data.csv"
DECISION_CURVE_FILE = OUTPUT_DIR / "decision_curve_data.csv"
DECISION_CURVE_SUMMARY_FILE = OUTPUT_DIR / "decision_curve_summary.csv"
LASSO_SENSITIVITY_PERFORMANCE_FILE = OUTPUT_DIR / "lasso_threshold_sensitivity_performance.csv"
LEAKAGE_AUDIT_FILE = OUTPUT_DIR / "data_leakage_audit.csv"
FEATURES_BY_FOLD_FILE = (
    BASE_DIR / "model_training" / EXPERIMENT_VARIANT / f"K_{K_FOLDS}" / "selected_features_by_fold.csv"
)

METRICS = [
    "Accuracy",
    "Precision",
    "F1",
    "MCC",
    "Sensitivity",
    "Specificity",
    "G-Mean",
    "ROC_AUC",
    "Average_Precision",
    "Brier",
    "ECE",
    "FPR",
    "FNR",
    "NPV",
    "Balanced_Accuracy",
    "F2",
    "Youden_J",
    "LR_Positive",
    "LR_Negative",
    "Diagnostic_Odds_Ratio",
    "Prevalence",
]
BASE_MODELS = {
    "Logistic Regression",
    "Random Forest",
    "XGBoost",
    "KNN",
    "SVM",
    "MLP",
    "CatBoost",
}
AGE_ONLY_MODEL = "Age-only Logistic Regression"
LASSO_SENSITIVITY_PREFIX = "LASSO sensitivity | "
PRIMARY_OUTER_K = K_FOLDS


def _expected_calibration_error(y_true: np.ndarray, probability: np.ndarray, bins: int = 10) -> float:
    order = np.argsort(probability, kind="mergesort")
    chunks = np.array_split(order, min(bins, len(order)))
    total = max(1, len(y_true))
    return float(
        sum(
            len(indices)
            / total
            * abs(float(np.mean(probability[indices])) - float(np.mean(y_true[indices])))
            for indices in chunks
            if len(indices)
        )
    )


def _score_fold(group: pd.DataFrame) -> dict[str, float | int]:
    y_true = group["Actual"].to_numpy(dtype=int)
    y_pred = group["Predicted"].to_numpy(dtype=int)
    probability = np.clip(group["Probability"].to_numpy(dtype=float), 0.0, 1.0)
    tn, fp, fn, tp = confusion_matrix(y_true, y_pred, labels=[0, 1]).ravel()
    sensitivity = tp / (tp + fn) if tp + fn else 0.0
    specificity = tn / (tn + fp) if tn + fp else 0.0
    npv = tn / (tn + fn) if tn + fn else 0.0
    fpr = fp / (fp + tn) if fp + tn else 0.0
    fnr = fn / (fn + tp) if fn + tp else 0.0
    lr_positive = sensitivity / fpr if fpr > 0 else float("inf")
    lr_negative = fnr / specificity if specificity > 0 else float("inf")
    diagnostic_odds_ratio = (
        (tp * tn) / (fp * fn) if fp > 0 and fn > 0 else float("inf")
    )
    return {
        "N": int(len(group)),
        "TN": int(tn),
        "FP": int(fp),
        "FN": int(fn),
        "TP": int(tp),
        "Accuracy": float(accuracy_score(y_true, y_pred)),
        "Precision": float(precision_score(y_true, y_pred, zero_division=0)),
        "F1": float(f1_score(y_true, y_pred, zero_division=0)),
        "MCC": float(matthews_corrcoef(y_true, y_pred)),
        "Sensitivity": float(sensitivity),
        "Specificity": float(specificity),
        "G-Mean": float(np.sqrt(sensitivity * specificity)),
        "NPV": float(npv),
        "Balanced_Accuracy": float(balanced_accuracy_score(y_true, y_pred)),
        "F2": float(fbeta_score(y_true, y_pred, beta=2, zero_division=0)),
        "Youden_J": float(sensitivity + specificity - 1.0),
        "LR_Positive": float(lr_positive),
        "LR_Negative": float(lr_negative),
        "Diagnostic_Odds_Ratio": float(diagnostic_odds_ratio),
        "Prevalence": float(np.mean(y_true)),
        "ROC_AUC": float(roc_auc_score(y_true, probability)),
        # This is average precision (AP), not trapezoidal PR-curve area.
        "Average_Precision": float(average_precision_score(y_true, probability)),
        "Brier": float(brier_score_loss(y_true, probability)),
        "ECE": _expected_calibration_error(y_true, probability),
        "FPR": float(fpr),
        "FNR": float(fnr),
    }


def _add_mean_score_and_rank(summary: pd.DataFrame) -> pd.DataFrame:
    """Apply manuscript Mean Score and its descriptive descending rank by K."""
    comparison_models = BASE_MODELS | {AGE_ONLY_MODEL}
    scored = summary.copy()
    scored["Mean_Score"] = np.nan
    scored["Rank_Score"] = np.nan
    selected = scored["Model"].isin(comparison_models)
    scored.loc[selected, "Mean_Score"] = scored.loc[
        selected, ["Sensitivity", "G-Mean", "ROC_AUC"]
    ].mean(axis=1)
    scored.loc[selected, "Rank_Score"] = scored.loc[selected].groupby("K")[
        "Mean_Score"
    ].rank(method="average", ascending=False, na_option="bottom")
    return scored


def _corrected_interval(values: pd.Series, k: int) -> tuple[float, float, float]:
    """Nadeau-Bengio corrected repeated-CV t interval for fold-level scores."""
    numeric = pd.to_numeric(values, errors="coerce").replace(
        [np.inf, -np.inf], np.nan
    ).dropna().to_numpy(dtype=float)
    mean = float(np.mean(numeric)) if len(numeric) else float("nan")
    if len(numeric) < 2:
        return mean, float("nan"), float("nan")
    variance = float(np.var(numeric, ddof=1))
    correction = (1.0 / len(numeric)) + (1.0 / max(1, k - 1))
    standard_error = float(np.sqrt(correction * variance))
    critical = float(student_t.ppf(0.975, df=len(numeric) - 1))
    lower, upper = mean - critical * standard_error, mean + critical * standard_error
    if values.name in {"MCC", "Youden_J"}:
        lower, upper = max(-1.0, lower), min(1.0, upper)
    elif values.name in METRICS and values.name not in {
        "LR_Positive", "LR_Negative", "Diagnostic_Odds_Ratio"
    }:
        lower, upper = max(0.0, lower), min(1.0, upper)
    return mean, float(lower), float(upper)


def _holm_adjust(p_values: list[float]) -> list[float]:
    if not p_values:
        return []
    order = np.argsort(p_values)
    adjusted = np.ones(len(p_values), dtype=float)
    running_max = 0.0
    total = len(p_values)
    for rank, index in enumerate(order):
        candidate = min(1.0, (total - rank) * p_values[index])
        running_max = max(running_max, candidate)
        adjusted[index] = running_max
    return adjusted.tolist()


def _paired_comparisons(fold_metrics: pd.DataFrame) -> pd.DataFrame:
    rows: list[dict[str, object]] = []
    comparison_models = BASE_MODELS | {AGE_ONLY_MODEL}
    base = fold_metrics[fold_metrics["Model"].isin(comparison_models)]
    for k, k_data in base.groupby("K", sort=True):
        for metric in METRICS:
            for model_a, model_b in combinations(sorted(BASE_MODELS), 2):
                left = k_data.loc[k_data["Model"] == model_a, ["Repeat", "Fold", metric]]
                right = k_data.loc[k_data["Model"] == model_b, ["Repeat", "Fold", metric]]
                paired = left.merge(right, on=["Repeat", "Fold"], suffixes=("_A", "_B"))
                paired = paired.replace([np.inf, -np.inf], np.nan).dropna(
                    subset=[f"{metric}_A", f"{metric}_B"]
                )
                differences = (
                    paired[f"{metric}_A"] - paired[f"{metric}_B"]
                ).to_numpy(dtype=float)
                n = len(differences)
                if n < 2:
                    continue
                mean_difference = float(np.mean(differences))
                variance = float(np.var(differences, ddof=1))
                correction = (1.0 / n) + (1.0 / max(1, int(k) - 1))
                standard_error = float(np.sqrt(correction * variance))
                if standard_error == 0:
                    p_value = 1.0 if mean_difference == 0 else 0.0
                    lower = upper = mean_difference
                else:
                    statistic = mean_difference / standard_error
                    p_value = float(2 * student_t.sf(abs(statistic), df=n - 1))
                    critical = float(student_t.ppf(0.975, df=n - 1))
                    lower = mean_difference - critical * standard_error
                    upper = mean_difference + critical * standard_error
                rows.append(
                    {
                        "Normalization": NORMALIZATION,
                        "K": int(k),
                        "Metric": metric,
                        "Model_A": model_a,
                        "Model_B": model_b,
                        "N_Paired_Folds": n,
                        "Mean_Difference_A_minus_B": mean_difference,
                        "CI95_Lower": float(lower),
                        "CI95_Upper": float(upper),
                        "P_Value": p_value,
                    }
                )
    # Adjust the full family across all compared metrics, model pairs, and K values.
    if rows:
        adjusted = _holm_adjust([float(row["P_Value"]) for row in rows])
        for row, p_adjusted in zip(rows, adjusted):
            row["P_Adjusted_Holm"] = p_adjusted
    return pd.DataFrame(rows)


def _calibration_bins(predictions: pd.DataFrame) -> pd.DataFrame:
    rows: list[dict[str, object]] = []
    for (model, k, repeat), group in predictions.groupby(
        ["Model", "K", "Repeat"], sort=False
    ):
        if "SampleID" in group.columns:
            group = group.groupby("SampleID", as_index=False).agg(
                Actual=("Actual", "first"), Probability=("Probability", "mean")
            )
        group = group.dropna(subset=["Actual", "Probability"]).copy()
        if group.empty:
            continue
        rank = group["Probability"].rank(method="first")
        bin_count = min(10, len(group))
        group["Bin"] = pd.qcut(rank, q=bin_count, labels=False, duplicates="drop")
        for bin_id, bin_data in group.groupby("Bin", sort=True):
            rows.append(
                {
                    "Normalization": NORMALIZATION,
                    "Model": model,
                    "K": int(k),
                    "Repeat": int(repeat),
                    "Bin": int(bin_id) + 1,
                    "N": int(len(bin_data)),
                    "MeanPredictedProbability": float(bin_data["Probability"].mean()),
                    "ObservedFractionPositive": float(bin_data["Actual"].mean()),
                }
            )
    return pd.DataFrame(rows)


def _average_repeat_predictions(predictions: pd.DataFrame) -> pd.DataFrame:
    """Aggregate folds within each repeat, never average across trained repeats."""
    averaged = (
        predictions.groupby(["Model", "K", "Repeat", "SampleID"], as_index=False)
        .agg(
            Actual=("Actual", "first"),
            Probability=("Probability", "mean"),
            DecisionThreshold=("OperatingThreshold", "mean"),
            Predicted=("Predicted", "first"),
        )
    )
    return averaged


def _decision_curve_data(predictions: pd.DataFrame) -> pd.DataFrame:
    """Compute net benefit on repeated-OOF probabilities, plus treat-all/none."""
    rows: list[dict[str, float | int | str]] = []
    threshold_grid = np.arange(0.01, 1.0, 0.01)
    for (model, k, repeat), group in predictions.groupby(
        ["Model", "K", "Repeat"], sort=False
    ):
        per_sample = group.groupby("SampleID", as_index=False).agg(
            Actual=("Actual", "first"), Probability=("Probability", "mean")
        )
        y_true = per_sample["Actual"].to_numpy(dtype=int)
        probability = per_sample["Probability"].to_numpy(dtype=float)
        prevalence = float(np.mean(y_true))
        for threshold in threshold_grid:
            predicted_positive = probability >= threshold
            tp = int(np.sum(predicted_positive & (y_true == 1)))
            fp = int(np.sum(predicted_positive & (y_true == 0)))
            net_benefit = tp / len(y_true) - fp / len(y_true) * threshold / (1 - threshold)
            treat_all = prevalence - (1 - prevalence) * threshold / (1 - threshold)
            rows.extend(
                [
                    {"Normalization": NORMALIZATION, "Model": model, "K": int(k), "Repeat": int(repeat), "Strategy": "Model", "Threshold": threshold, "NetBenefit": net_benefit},
                    {"Normalization": NORMALIZATION, "Model": model, "K": int(k), "Repeat": int(repeat), "Strategy": "Treat all", "Threshold": threshold, "NetBenefit": treat_all},
                    {"Normalization": NORMALIZATION, "Model": model, "K": int(k), "Repeat": int(repeat), "Strategy": "Treat none", "Threshold": threshold, "NetBenefit": 0.0},
                ]
            )
    return pd.DataFrame(rows)


def _leakage_audit() -> pd.DataFrame:
    """Record the validation boundaries and known caveats for this workflow."""
    return pd.DataFrame(
        [
            {
                "Area": "Outer-fold evaluation",
                "Normalization": NORMALIZATION,
                "Status": "PASS",
                "Finding": "Each reported fold prediction is made on its held-out outer fold; tuning, fitting, calibration, and threshold selection use outer-training data only.",
                "Implication": "Outer-fold metrics estimate the complete training procedure without direct outer-label reuse.",
            },
            {
                "Area": "Operating threshold",
                "Normalization": NORMALIZATION,
                "Status": "PASS WITH CAVEAT",
                "Finding": "The G-Mean operating threshold is selected from calibrated inner-OOF probabilities within the outer-training partition. However, the winning hyperparameters were selected using all outer-training labels before those inner OOF scores are generated.",
                "Implication": "No outer-fold leakage; inner threshold scores can be optimistic conditional on hyperparameter selection. Fully nested retuning within every threshold fold would remove this dependence at substantially higher compute cost.",
            },
            {
                "Area": "Probability calibration",
                "Normalization": NORMALIZATION,
                "Status": "PASS WITH CAVEAT",
                "Finding": "Sigmoid calibration folds and calibrator fitting use outer-training rows only; outer validation rows never fit a calibrator. But the selected hyperparameters were chosen using all outer-training labels, including rows later used as calibration holdouts.",
                "Implication": "No outer-fold leakage; inner calibration scores may be optimistic conditional on hyperparameter selection. Fully nested hyperparameter selection inside each calibration fold would remove this dependence at substantially higher compute cost.",
            },
            {
                "Area": "Repeated-OOF aggregation",
                "Normalization": NORMALIZATION,
                "Status": "PASS",
                "Finding": "Repeated-OOF metrics, calibration bins, and decision curves are now calculated separately within each repeat, not from probabilities averaged across models that trained on the same row in other repeats.",
                "Implication": "Each reported repeat-level prediction remains out-of-fold for that repeat.",
            },
            {
                "Area": "Preprocessing and row dependence",
                "Normalization": NORMALIZATION,
                "Status": "REVIEW",
                "Finding": "Global one-hot schema/cohort filters are applied before CV and the identifier is dropped. They do not fit target-informed predictive transforms, but repeated-subject/group structure cannot be assessed from the current input.",
                "Implication": "Results apply to the preprocessed cohort; if multiple rows can belong to one person, use group-aware splitting before making subject-level claims.",
            },
            {
                "Area": "Feature scaling",
                "Status": "PASS",
                "Normalization": NORMALIZATION,
                "Finding": "The no-normalization variant uses raw numeric features; StandardScaler is absent from training, age-only, sensitivity, calibration, and SHAP estimator pipelines.",
                "Implication": "LASSO coefficient magnitudes and absolute cutoffs are in raw feature units and must not be interpreted as standardized coefficients.",
            },
        ]
    )


def main() -> None:
    if not PREDICTIONS_FILE.exists():
        raise FileNotFoundError(f"OOF predictions not found: {PREDICTIONS_FILE}")
    if not PREPROCESSED_FILE.is_file() or not PREPROCESSING_METADATA_FILE.is_file():
        raise FileNotFoundError(
            "No-normalization cohort or metadata is missing; rerun preprocessing "
            "for this variant before evaluation."
        )
    metadata = json.loads(PREPROCESSING_METADATA_FILE.read_text(encoding="utf-8"))
    if metadata.get("Normalization") is not NORMALIZATION:
        raise ValueError("Evaluation requires preprocessing metadata Normalization=False.")
    cohort = pd.read_csv(PREPROCESSED_FILE)
    if "stroke" not in cohort.columns:
        raise ValueError("Preprocessed cohort is missing the 'stroke' target.")

    predictions = pd.read_csv(PREDICTIONS_FILE)
    predictions = validate_oof_predictions(
        predictions,
        cohort["stroke"],
        k_folds=K_FOLDS,
        n_repeats=N_REPEATS,
        random_state=RANDOM_STATE,
        normalization=NORMALIZATION,
        expected_models=build_expected_oof_models(),
    )

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    fold_rows: list[dict[str, object]] = []
    group_cols = ["Model", "K", "Repeat", "Fold"]
    for keys, group in predictions.groupby(group_cols, sort=False):
        metrics = _score_fold(group)
        row = dict(zip(group_cols, keys)) | metrics
        row["Normalization"] = NORMALIZATION
        row["SourceModel"] = (
            str(group["SourceModel"].iloc[0]) if "SourceModel" in group else str(keys[0])
        )
        row["LassoCoefficientThreshold"] = (
            float(group["LassoCoefficientThreshold"].iloc[0])
            if "LassoCoefficientThreshold" in group
            and pd.notna(group["LassoCoefficientThreshold"].iloc[0])
            else np.nan
        )
        fold_rows.append(row)
    fold_metrics = pd.DataFrame(fold_rows)
    fold_metrics.to_csv(FOLD_METRICS_FILE, index=False)

    repeat_rows: list[dict[str, object]] = []
    for keys, group in predictions.groupby(["Model", "K", "Repeat"], sort=False):
        metrics = _score_fold(group)
        repeat_rows.append(
            dict(zip(["Model", "K", "Repeat"], keys))
            | metrics
            | {"Normalization": NORMALIZATION}
        )
    repeat_metrics = pd.DataFrame(repeat_rows)
    repeat_metrics.to_csv(REPEAT_METRICS_FILE, index=False)

    repeated_oof = _average_repeat_predictions(predictions)
    repeated_oof_rows: list[dict[str, object]] = []
    for (model, k, repeat), group in repeated_oof.groupby(
        ["Model", "K", "Repeat"], sort=False
    ):
        repeated_oof_rows.append(
            {
                "Normalization": NORMALIZATION,
                "Model": model,
                "K": int(k),
                "Repeat": int(repeat),
                "RepeatedOOF_Average_Precision": float(
                    average_precision_score(
                        group["Actual"].to_numpy(dtype=int),
                        group["Probability"].to_numpy(dtype=float),
                    )
                ),
            }
            | _score_fold(group)
        )
    repeated_oof_metrics = pd.DataFrame(repeated_oof_rows)
    repeated_oof_metrics.to_csv(REPEATED_OOF_FILE, index=False)

    summary_rows: list[dict[str, object]] = []
    for (model, k), group in fold_metrics.groupby(["Model", "K"], sort=False):
        row: dict[str, object] = {
            "Normalization": NORMALIZATION,
            "Model": model,
            "K": int(k),
            "Repeats": int(group["Repeat"].nunique()),
            "OuterFits": int(len(group)),
            # Confusion counts are averaged over complete repeats, not summed
            # across repeated predictions of the same observations.
            "Mean_TN_Per_Repeat": float(
                repeat_metrics.loc[(repeat_metrics["Model"] == model) & (repeat_metrics["K"] == k), "TN"].mean()
            ),
            "Mean_FP_Per_Repeat": float(
                repeat_metrics.loc[(repeat_metrics["Model"] == model) & (repeat_metrics["K"] == k), "FP"].mean()
            ),
            "Mean_FN_Per_Repeat": float(
                repeat_metrics.loc[(repeat_metrics["Model"] == model) & (repeat_metrics["K"] == k), "FN"].mean()
            ),
            "Mean_TP_Per_Repeat": float(
                repeat_metrics.loc[(repeat_metrics["Model"] == model) & (repeat_metrics["K"] == k), "TP"].mean()
            ),
            "CI_Method": "Nadeau-Bengio corrected repeated-CV t interval",
            "K_Interpretation": (
                "Primary (pre-specified)" if int(k) == PRIMARY_OUTER_K
                else "Sensitivity analysis only; do not select best K post hoc"
            ),
        }
        # Summary confusion counts are means across repeats (not summed duplicate
        # predictions across repeated CV runs); per-repeat exact integers remain
        # available in repeat_metrics.csv.
        row["TN"] = row["Mean_TN_Per_Repeat"]
        row["FP"] = row["Mean_FP_Per_Repeat"]
        row["FN"] = row["Mean_FN_Per_Repeat"]
        row["TP"] = row["Mean_TP_Per_Repeat"]
        for metric in METRICS:
            mean, lower, upper = _corrected_interval(group[metric].rename(metric), int(k))
            row[metric] = mean
            row[f"{metric}_CI95_Lower"] = lower
            row[f"{metric}_CI95_Upper"] = upper
        # Backward-compatible aliases for the existing SHAP and chart consumers.
        row["AUC"] = row["ROC_AUC"]
        repeated_rows = repeated_oof_metrics[
            (repeated_oof_metrics["Model"] == model)
            & (repeated_oof_metrics["K"] == k)
        ]
        row["RepeatedOOF_Brier"] = (
            float(repeated_rows["Brier"].mean())
            if not repeated_rows.empty
            else float("nan")
        )
        row["RepeatedOOF_Average_Precision"] = (
            float(repeated_rows["RepeatedOOF_Average_Precision"].mean())
            if not repeated_rows.empty
            else float("nan")
        )
        fold_predictions = predictions[
            (predictions["Model"] == model) & (predictions["K"] == k)
        ]
        row["OperatingThreshold"] = float(
            fold_predictions["OperatingThreshold"].mean()
        )
        summary_rows.append(row)
    summary = pd.DataFrame(summary_rows).sort_values(["K", "Model"]).reset_index(drop=True)

    if FEATURES_BY_FOLD_FILE.is_file():
        selected_features = pd.read_csv(FEATURES_BY_FOLD_FILE)
        if (
            "Normalization" not in selected_features.columns
            or not selected_features["Normalization"].eq(NORMALIZATION).all()
        ):
            raise ValueError(
                "Evaluation refuses feature-selection artifacts not marked Normalization=False."
            )
        selected_features = selected_features[
            (selected_features["K"] == K_FOLDS)
            & selected_features["UsedForModelFit"].astype(bool)
        ]
        feature_counts = (
            selected_features.groupby(["Model", "K", "Repeat", "Fold"], as_index=False)
            .agg(SelectedFeatureCount=("Feature", "nunique"))
            .groupby(["Model", "K"], as_index=False)
            .agg(MeanSelectedFeatures=("SelectedFeatureCount", "mean"))
        )
        summary = summary.merge(feature_counts, on=["Model", "K"], how="left")
    else:
        summary["MeanSelectedFeatures"] = np.nan

    decision_curve = _decision_curve_data(predictions)
    decision_curve.to_csv(DECISION_CURVE_FILE, index=False)
    model_curves = decision_curve[decision_curve["Strategy"] == "Model"]
    dca_summary = (
        model_curves.groupby(["Normalization", "Model", "K"], as_index=False)
        .agg(MeanNetBenefit=("NetBenefit", "mean"),
             MinimumNetBenefit=("NetBenefit", "min"),
             MaximumNetBenefit=("NetBenefit", "max"))
    )
    dca_summary.to_csv(DECISION_CURVE_SUMMARY_FILE, index=False)
    summary = summary.merge(
        dca_summary, on=["Normalization", "Model", "K"], how="left"
    )

    summary = _add_mean_score_and_rank(summary)
    actual_models = summary[summary["Model"].isin(BASE_MODELS | {AGE_ONLY_MODEL})].copy()
    actual_models.to_csv(SUMMARY_FILE, index=False)
    selection_summary = summary[summary["Model"] == "Nested model-selection procedure"].copy()
    selection_summary.to_csv(NESTED_SELECTION_FILE, index=False)

    paired = _paired_comparisons(fold_metrics)
    paired.to_csv(PAIRED_FILE, index=False)
    _calibration_bins(predictions).to_csv(CALIBRATION_FILE, index=False)
    sensitivity_fold_metrics = fold_metrics[
        fold_metrics["Model"].astype(str).str.startswith(LASSO_SENSITIVITY_PREFIX)
    ].copy()
    sensitivity_rows: list[dict[str, object]] = []
    sensitivity_metrics = [
        "G-Mean", "Sensitivity", "Specificity", "MCC", "F2", "ROC_AUC",
        "Average_Precision", "Brier", "ECE",
    ]
    for (model, k), group in sensitivity_fold_metrics.groupby(
        ["Model", "K"], sort=False
    ):
        sensitivity_row: dict[str, object] = {
            "Normalization": NORMALIZATION,
            "Model": model,
            "SourceModel": str(group["SourceModel"].iloc[0]),
            "K": int(k),
            "CoefficientThreshold": float(
                group["LassoCoefficientThreshold"].iloc[0]
            ),
            "OuterFits": int(len(group)),
            "CI_Method": "Nadeau-Bengio corrected repeated-CV t interval",
        }
        for metric in sensitivity_metrics:
            mean, lower, upper = _corrected_interval(
                group[metric].rename(metric), int(k)
            )
            sensitivity_row[metric] = mean
            sensitivity_row[f"{metric}_CI95_Lower"] = lower
            sensitivity_row[f"{metric}_CI95_Upper"] = upper
        sensitivity_rows.append(sensitivity_row)
    pd.DataFrame(sensitivity_rows).to_csv(
        LASSO_SENSITIVITY_PERFORMANCE_FILE, index=False
    )
    _leakage_audit().to_csv(LEAKAGE_AUDIT_FILE, index=False)

    display_columns = [
        "Model", "TN", "FP", "FN", "TP", "Accuracy", "Precision", "NPV", "Sensitivity", "Specificity",
        "G-Mean", "F1", "F2", "MCC", "Balanced_Accuracy", "Youden_J",
        "ROC_AUC", "Average_Precision", "Brier", "ECE", "FPR", "FNR",
        "LR_Positive", "LR_Negative", "Diagnostic_Odds_Ratio",
        "Prevalence", "MeanNetBenefit", "Mean_Score", "Rank_Score",
        "OperatingThreshold", "MeanSelectedFeatures",
    ]
    terminal_table = actual_models[display_columns].sort_values(
        "Rank_Score", ascending=True
    ).copy()

    print(f"Fold metrics: {FOLD_METRICS_FILE}")
    print(f"Repeat-level confusion matrices/metrics: {REPEAT_METRICS_FILE}")
    print(f"Repeat-specific OOF metrics (no cross-repeat averaging): {REPEATED_OOF_FILE}")
    print(f"Model x K summaries: {SUMMARY_FILE}")
    print(f"Nested model-selection estimate: {NESTED_SELECTION_FILE}")
    print(f"Paired comparisons (Holm-adjusted): {PAIRED_FILE}")
    print(f"Calibration bins: {CALIBRATION_FILE}")
    print(f"Decision-curve data: {DECISION_CURVE_FILE}")
    print(f"Decision-curve summary: {DECISION_CURVE_SUMMARY_FILE}")
    print(f"LASSO cutoff performance sensitivity: {LASSO_SENSITIVITY_PERFORMANCE_FILE}")
    print(f"Leakage audit: {LEAKAGE_AUDIT_FILE}")
    print("Average_Precision is reported as AP, not trapezoidal PR area.")
    print(
        f"Normalization=False | variant={EXPERIMENT_VARIANT} | K={K_FOLDS}; "
        "change cv_config.K_FOLDS for another K."
    )
    print("Outer-fold metrics are not used to declare a final winner; use the nested selection procedure or an independent test set.")
    print("\nHASIL EVALUASI CLASSIFIER — MEAN SCORE TERTINGGI LEBIH BAIK")
    print("Mean Score = (Sensitivity + G-Mean + ROC-AUC) / 3; Rank Score hanya untuk perbandingan deskriptif, bukan pemilihan model final.")
    print(terminal_table.to_string(index=False, float_format=lambda value: f"{value:.4f}"))


if __name__ == "__main__":
    main()
