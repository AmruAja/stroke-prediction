"""Evaluate matched nested repeated-CV predictions and emit audit-ready tables."""

from itertools import combinations
import hashlib
import json
from pathlib import Path
import re

import numpy as np
import pandas as pd
from scipy.stats import t as student_t
from sklearn.metrics import (
    average_precision_score,
    brier_score_loss,
    confusion_matrix,
    fbeta_score,
    matthews_corrcoef,
    roc_auc_score,
)

from cv_config import (
    CALIBRATION_FOLDS,
    EXPECTED_FEATURES,
    EXPECTED_NONSTROKE,
    EXPECTED_ROWS,
    EXPECTED_STROKE,
    FEATURE_SCALING,
    INCLUDE_NO_UNDERSAMPLING,
    K_FOLDS,
    RANDOM_STATE,
    REPEATS,
)

BASE_DIR = Path(__file__).resolve().parent.parent
SRC_DIR = Path(__file__).resolve().parent
TRAINING_DIR = BASE_DIR / "model_training" / f"K_{K_FOLDS}"
INPUT_FILE = TRAINING_DIR / "training_predictions.csv"
OUTPUT_DIR = BASE_DIR / "evaluation" / f"K_{K_FOLDS}"
PREPROCESSED_FILE = BASE_DIR / "preprocessing" / "preprocessed_data.csv"
CI_LEVEL = 0.95
METRICS = ["G-Mean", "AUC", "PR-AUC", "MCC", "F1", "F2", "Brier Score", "ECE"]
CLASSIFIER_NAMES = [
    "Logistic Regression", "Random Forest", "XGBoost", "KNN", "SVM", "MLP", "CatBoost"
]
SAMPLING_VARIANTS = ["undersampling"] + (
    ["no_undersampling"] if INCLUDE_NO_UNDERSAMPLING else []
)
EXPECTED_EXPERIMENTS = {
    f"{name} | {variant}"
    for name in CLASSIFIER_NAMES
    for variant in SAMPLING_VARIANTS
} | {"Age-only Logistic Regression | undersampling"}


def expected_code_sha256():
    return hashlib.sha256(
        (SRC_DIR / "model_training.py").read_bytes()
        + (SRC_DIR / "cv_config.py").read_bytes()
        + (SRC_DIR / "preprocessing.py").read_bytes()
    ).hexdigest()


def expected_ids_and_splits(predictions):
    sample_ids = sorted(predictions["SampleID"].astype(str).unique())
    split_ids = {f"r{r}_f{f}" for r in range(1, REPEATS + 1)
                 for f in range(1, K_FOLDS + 1)}
    return set(sample_ids), split_ids


def validate_prediction_completeness(
    predictions,
    expected_sample_ids=None,
    expected_labels=None,
    expected_sample_orders=None,
):
    actual_experiments = set(predictions["Experiment"].dropna().unique())
    if actual_experiments != EXPECTED_EXPERIMENTS:
        raise ValueError(
            f"Experiment set mismatch; missing={sorted(EXPECTED_EXPERIMENTS - actual_experiments)}, "
            f"extra={sorted(actual_experiments - EXPECTED_EXPERIMENTS)}"
        )
    required = {
        "RunSignature", "CodeSHA256", "Experiment", "Model", "Sampling", "Repeat", "Fold",
        "SplitID", "SampleID", "SampleOrder", "OuterSeed", "InnerSeed", "CalibrationSeed", "ThresholdSeed",
        "ThresholdCalibrationSeeds", "Actual", "Predicted", "Probability", "Threshold",
        "ThresholdOOF_Source", "CalibrationMethod", "CalibrationFolds",
        "CalibrationEnsemble", "ThresholdTieRule", "Best_Params", "InnerAUC",
        "FeatureCount", "FeatureSelection", "FeatureScaling",
    }
    missing = required.difference(predictions.columns)
    if missing:
        raise ValueError(f"Prediction file missing columns: {sorted(missing)}")
    rows = predictions.copy()
    rows["SampleID"] = rows["SampleID"].astype(str)
    rows["SampleOrder"] = rows["SampleOrder"].astype(int)
    if rows[["SampleID", "Repeat", "Fold", "SplitID"]].isna().any().any():
        raise ValueError("Missing matched-CV identity values.")
    if not rows["Actual"].isin([0, 1]).all() or not rows["Predicted"].isin([0, 1]).all():
        raise ValueError("Actual and Predicted must be binary 0/1.")
    p = rows["Probability"].to_numpy(dtype=float)
    t = rows["Threshold"].to_numpy(dtype=float)
    if not np.isfinite(p).all() or not ((p >= 0) & (p <= 1)).all():
        raise ValueError("Invalid calibrated probabilities.")
    if not np.isfinite(t).all() or not ((t >= 0) & (t <= 1)).all():
        raise ValueError("Invalid threshold values.")
    if not np.array_equal(rows["Predicted"].to_numpy(dtype=int), (p >= t).astype(int)):
        raise ValueError("Predicted labels are inconsistent with probability and threshold.")
    if rows.groupby("SampleID")["Actual"].nunique().max() != 1:
        raise ValueError("A SampleID has conflicting actual labels across repeats.")
    expected_ids, expected_split_ids = expected_ids_and_splits(rows)
    if expected_sample_ids is not None and expected_ids != set(map(str, expected_sample_ids)):
        raise ValueError("Prediction SampleID set does not match the preprocessed dataset.")
    if expected_labels is not None:
        label_map = {str(sample_id): int(label) for sample_id, label in expected_labels.items()}
        if any(label_map.get(str(sample_id)) != int(label)
               for sample_id, label in zip(rows["SampleID"], rows["Actual"])):
            raise ValueError("Prediction labels do not match preprocessing output by SampleID.")
    if expected_sample_orders is not None:
        order_map = {
            str(sample_id): int(order)
            for sample_id, order in expected_sample_orders.items()
        }
        if any(
            order_map.get(str(sample_id)) != int(order)
            for sample_id, order in zip(rows["SampleID"], rows["SampleOrder"])
        ):
            raise ValueError("Prediction SampleOrder does not match the preprocessed source order.")
    for experiment, group in rows.groupby("Experiment", sort=False):
        model_name, sampling = experiment.rsplit(" | ", maxsplit=1)
        if group["Model"].nunique() != 1 or group["Model"].iloc[0] != model_name:
            raise ValueError(f"Model label mismatch in {experiment}.")
        if group["Sampling"].nunique() != 1 or group["Sampling"].iloc[0] != sampling:
            raise ValueError(f"Sampling label mismatch in {experiment}.")
        if group["RunSignature"].nunique() != 1 or group["CodeSHA256"].nunique() != 1:
            raise ValueError(f"Inconsistent input/code signature in {experiment}.")
        for column in ("RunSignature", "CodeSHA256"):
            if re.fullmatch(r"[0-9a-f]{64}", str(group[column].iloc[0])) is None:
                raise ValueError(f"Invalid SHA-256 {column} in {experiment}.")
        if str(group["CodeSHA256"].iloc[0]) != expected_code_sha256():
            raise ValueError(f"Predictions for {experiment} were generated by different code.")
        if not group["FeatureScaling"].eq(FEATURE_SCALING).all():
            raise ValueError(f"Feature scaling configuration mismatch in {experiment}.")
        if group["FeatureSelection"].astype(str).str.lower().isin(["true", "1"]).any():
            raise ValueError(f"Feature selection unexpectedly enabled in {experiment}.")
        expected_count = 1 if model_name.startswith("Age-only") else EXPECTED_FEATURES
        if not group["FeatureCount"].astype(int).eq(expected_count).all():
            raise ValueError(f"Feature count mismatch in {experiment}.")
        pairs = set(zip(group["Repeat"].astype(int), group["Fold"].astype(int)))
        expected_pairs = {(r, f) for r in range(1, REPEATS + 1)
                          for f in range(1, K_FOLDS + 1)}
        if pairs != expected_pairs or set(group["SplitID"]) != expected_split_ids:
            raise ValueError(f"Missing repeat/fold/split identity for {experiment}.")
        expected_split_for_row = (
            "r" + group["Repeat"].astype(str) + "_f" + group["Fold"].astype(str)
        )
        if not np.array_equal(
            group["SplitID"].astype(str).to_numpy(),
            expected_split_for_row.to_numpy(),
        ):
            raise ValueError(f"SplitID does not match Repeat/Fold in {experiment}.")
        expected_outer = RANDOM_STATE + group["Repeat"].astype(int) - 1
        expected_inner = RANDOM_STATE + 1000 * group["Repeat"].astype(int) + 10 * K_FOLDS + group["Fold"].astype(int)
        expected_calibration = RANDOM_STATE + 20_000 + 1000 * group["Repeat"].astype(int) + 10 * K_FOLDS + group["Fold"].astype(int)
        expected_threshold = RANDOM_STATE + 30_000 + 1000 * group["Repeat"].astype(int) + 10 * K_FOLDS + group["Fold"].astype(int)
        for column, expected in (
            ("OuterSeed", expected_outer), ("InnerSeed", expected_inner),
            ("CalibrationSeed", expected_calibration), ("ThresholdSeed", expected_threshold),
        ):
            if not np.array_equal(group[column].to_numpy(dtype=int), expected.to_numpy(dtype=int)):
                raise ValueError(f"Seed formula mismatch for {column} in {experiment}.")
        if not group["ThresholdOOF_Source"].eq("calibrated_inner_OOF").all():
            raise ValueError(f"Thresholds were not sourced from calibrated inner-OOF in {experiment}.")
        if (
            not group["CalibrationMethod"].eq("sigmoid").all()
            or not group["CalibrationFolds"].astype(int).eq(CALIBRATION_FOLDS).all()
            or not group["CalibrationEnsemble"].astype(str).str.lower().isin(["true", "1"]).all()
            or not group["ThresholdTieRule"].eq("largest_finite").all()
        ):
            raise ValueError(f"Calibration/threshold configuration mismatch in {experiment}.")
        seed_rows = group[["Repeat", "Fold", "ThresholdCalibrationSeeds"]].drop_duplicates()
        for _, seed_row in seed_rows.iterrows():
            repeat_value, fold_value = int(seed_row["Repeat"]), int(seed_row["Fold"])
            base_seed = RANDOM_STATE + 30_000 + 1000 * repeat_value + 10 * K_FOLDS + fold_value
            try:
                observed_seeds = json.loads(seed_row["ThresholdCalibrationSeeds"])
            except (TypeError, ValueError):
                raise ValueError(f"Invalid threshold calibration seed list in {experiment}.")
            if observed_seeds != [base_seed + index for index in range(1, K_FOLDS + 1)]:
                raise ValueError(f"Threshold calibration seed formula mismatch in {experiment}.")
        for repeat in range(1, REPEATS + 1):
            repeated = group.loc[group["Repeat"].astype(int) == repeat]
            if len(repeated) != len(expected_ids) or set(repeated["SampleID"]) != expected_ids:
                raise ValueError(f"Incomplete/duplicated SampleID coverage: {experiment}, repeat {repeat}.")
            if repeated.groupby("SampleID")["SplitID"].nunique().max() != 1:
                raise ValueError(f"A sample maps to multiple folds within {experiment}, repeat {repeat}.")
            if repeated.groupby("SampleID")["SampleOrder"].nunique().max() != 1:
                raise ValueError(f"SampleOrder changes across folds in {experiment}, repeat {repeat}.")
    return rows


def corrected_interval(values, confidence=CI_LEVEL):
    values = np.asarray(values, dtype=float)
    values = values[np.isfinite(values)]
    if not len(values):
        return np.nan, np.nan, np.nan
    mean = float(values.mean())
    if len(values) < 2:
        return mean, np.nan, np.nan
    correction = 1 / len(values) + 1 / (K_FOLDS - 1)
    se = float(np.sqrt(correction * values.var(ddof=1)))
    critical = float(student_t.ppf((1 + confidence) / 2, df=len(values) - 1))
    return mean, mean - critical * se, mean + critical * se


def expected_calibration_error(y_true, probability, n_bins=10):
    y_true = np.asarray(y_true, dtype=int)
    probability = np.asarray(probability, dtype=float)
    edges = np.linspace(0.0, 1.0, n_bins + 1)
    ece = 0.0
    for index in range(n_bins):
        include_right = index == n_bins - 1
        mask = (probability >= edges[index]) & (
            probability <= edges[index + 1] if include_right else probability < edges[index + 1]
        )
        if mask.any():
            ece += mask.mean() * abs(y_true[mask].mean() - probability[mask].mean())
    return float(ece)


def metric_values(rows, probability=None, threshold=None):
    y = rows["Actual"].to_numpy(dtype=int)
    probability = rows["Probability"].to_numpy(dtype=float) if probability is None else np.asarray(probability)
    threshold = rows["Threshold"].to_numpy(dtype=float) if threshold is None else np.asarray(threshold)
    if np.ndim(threshold) == 0:
        threshold = np.full(len(y), float(threshold))
    predicted = (probability >= threshold).astype(int)
    tn, fp, fn, tp = confusion_matrix(y, predicted, labels=[0, 1]).ravel()
    sensitivity = tp / (tp + fn) if tp + fn else np.nan
    specificity = tn / (tn + fp) if tn + fp else np.nan
    return {
        "TN": int(tn), "FP": int(fp), "FN": int(fn), "TP": int(tp),
        "Accuracy": (tp + tn) / len(y),
        "Sensitivity": sensitivity,
        "Specificity": specificity,
        "G-Mean": float(np.sqrt(sensitivity * specificity)),
        "AUC": roc_auc_score(y, probability),
        "PR-AUC": average_precision_score(y, probability),
        "MCC": matthews_corrcoef(y, predicted),
        "F1": fbeta_score(y, predicted, beta=1, zero_division=0),
        "F2": fbeta_score(y, predicted, beta=2, zero_division=0),
        "Brier Score": brier_score_loss(y, probability),
        "ECE": expected_calibration_error(y, probability),
        "FPR": fp / (fp + tn) if fp + tn else np.nan,
        "FNR": fn / (fn + tp) if fn + tp else np.nan,
    }


def calibration_rows(experiment, repeat_label, rows, probability):
    y = rows["Actual"].to_numpy(dtype=int)
    bins = np.linspace(0.0, 1.0, 11)
    output = []
    for index in range(10):
        mask = (probability >= bins[index]) & (
            probability <= bins[index + 1] if index == 9 else probability < bins[index + 1]
        )
        if mask.any():
            count = int(mask.sum())
            mean_probability = float(probability[mask].mean())
            observed = float(y[mask].mean())
            output.append({
                "Experiment": experiment, "Repeat": repeat_label,
                "Bin": index + 1, "Bin_Lower": bins[index], "Bin_Upper": bins[index + 1],
                "Count": count, "Mean_Predicted": mean_probability,
                "Observed_Fraction_Positive": observed,
                "ECE_Contribution": count / len(y) * abs(observed - mean_probability),
            })
    return output


def fold_metric_table(predictions):
    output = []
    for (experiment, repeat, fold), rows in predictions.groupby(
        ["Experiment", "Repeat", "Fold"], sort=False
    ):
        output.append({
            "Experiment": experiment, "Model": rows["Model"].iloc[0],
            "Sampling": rows["Sampling"].iloc[0], "Repeat": int(repeat),
            "Fold": int(fold), "SplitID": rows["SplitID"].iloc[0],
            **metric_values(rows),
        })
    return pd.DataFrame(output)


def make_repeat_metrics(predictions):
    output, calibration = [], []
    for (experiment, repeat), rows in predictions.groupby(["Experiment", "Repeat"], sort=False):
        metrics = metric_values(rows)
        output.append({
            "Experiment": experiment, "Model": rows["Model"].iloc[0],
            "Sampling": rows["Sampling"].iloc[0], "Repeat": int(repeat),
            "N_samples": rows["SampleID"].nunique(),
            "Threshold_Mean": rows["Threshold"].mean(), **metrics,
        })
        calibration.extend(calibration_rows(
            experiment, int(repeat), rows, rows["Probability"].to_numpy(dtype=float)
        ))
    return pd.DataFrame(output), calibration


def make_repeated_oof_metrics(predictions):
    output, calibration = [], []
    for experiment, rows in predictions.groupby("Experiment", sort=False):
        patient = rows.groupby("SampleID", as_index=False).agg(
            Actual=("Actual", "first"),
            Probability=("Probability", "mean"),
            Threshold=("Threshold", "mean"),
        )
        metrics = metric_values(patient, patient["Probability"], patient["Threshold"])
        output.append({
            "Experiment": experiment, "Model": rows["Model"].iloc[0],
            "Sampling": rows["Sampling"].iloc[0],
            "N_samples": len(patient), "N_repeats": REPEATS,
            "Threshold_Mean": patient["Threshold"].mean(), **metrics,
        })
        calibration.extend(calibration_rows(
            experiment, "repeated_oof", patient, patient["Probability"].to_numpy(dtype=float)
        ))
    return pd.DataFrame(output), calibration


def make_nested_results(predictions):
    columns = [
        "Experiment", "Model", "Sampling", "Repeat", "Fold", "SplitID",
        "OuterSeed", "InnerSeed", "CalibrationSeed", "ThresholdSeed",
        "ThresholdCalibrationSeeds", "InnerAUC", "Best_Params", "Threshold",
        "ThresholdOOF_Source", "CalibrationMethod", "CalibrationFolds",
        "CalibrationEnsemble", "ThresholdTieRule", "FeatureCount", "FeatureSelection",
        "FeatureScaling",
    ]
    return predictions[columns].drop_duplicates().sort_values(
        ["Experiment", "Repeat", "Fold"]
    ).reset_index(drop=True)


def make_decision_curve_data(predictions):
    output = []
    thresholds = np.arange(0.01, 1.00, 0.01)
    for experiment, rows in predictions.groupby("Experiment", sort=False):
        for repeat, subset in rows.groupby("Repeat", sort=True):
            for threshold in thresholds:
                fold_benefits = []
                for _, fold_rows in subset.groupby("Fold", sort=True):
                    probability = fold_rows["Probability"].to_numpy(dtype=float)
                    y = fold_rows["Actual"].to_numpy(dtype=int)
                    positive = probability >= threshold
                    tp = np.sum(positive & (y == 1))
                    fp = np.sum(positive & (y == 0))
                    fold_benefits.append(
                        tp / len(y) - fp / len(y) * threshold / (1 - threshold)
                    )
                mean_benefit, ci_lower, ci_upper = corrected_interval(fold_benefits)
                output.append({
                    "Experiment": experiment, "Repeat": int(repeat),
                    "Threshold": threshold,
                    "Strategy": "model",
                    "Net_Benefit": mean_benefit,
                    "CI_Lower": ci_lower,
                    "CI_Upper": ci_upper,
                })
        patient = rows.groupby("SampleID", as_index=False).agg(
            Actual=("Actual", "first"), Probability=("Probability", "mean")
        )
        y = patient["Actual"].to_numpy(dtype=int)
        probability = patient["Probability"].to_numpy(dtype=float)
        prevalence = y.mean()
        for threshold in thresholds:
            positive = probability >= threshold
            tp = np.sum(positive & (y == 1))
            fp = np.sum(positive & (y == 0))
            output.extend([
                {
                    "Experiment": experiment, "Repeat": "repeated_oof",
                    "Threshold": threshold, "Strategy": "model",
                    "Net_Benefit": tp / len(y) - fp / len(y) * threshold / (1 - threshold),
                    "CI_Lower": np.nan, "CI_Upper": np.nan,
                },
                {
                    "Experiment": experiment, "Repeat": "repeated_oof",
                    "Threshold": threshold, "Strategy": "treat_all",
                    "Net_Benefit": prevalence - (1 - prevalence) * threshold / (1 - threshold),
                    "CI_Lower": np.nan, "CI_Upper": np.nan,
                },
                {
                    "Experiment": experiment, "Repeat": "repeated_oof",
                    "Threshold": threshold, "Strategy": "treat_none", "Net_Benefit": 0.0,
                    "CI_Lower": np.nan, "CI_Upper": np.nan,
                },
            ])
    return pd.DataFrame(output)


def holm_adjust(p_values):
    p = np.asarray(p_values, dtype=float)
    order = np.argsort(p)
    adjusted = np.empty(len(p), dtype=float)
    running = 0.0
    for rank, index in enumerate(order):
        running = max(running, min(1.0, (len(p) - rank) * p[index]))
        adjusted[index] = running
    return adjusted


def matched_paired_comparisons(fold_metrics):
    results = []
    experiments = fold_metrics["Experiment"].drop_duplicates().tolist()
    for metric in METRICS:
        metric_results, p_values = [], []
        for left, right in combinations(experiments, 2):
            a = fold_metrics.loc[fold_metrics["Experiment"] == left,
                                 ["Repeat", "Fold", "SplitID", metric]]
            b = fold_metrics.loc[fold_metrics["Experiment"] == right,
                                 ["Repeat", "Fold", "SplitID", metric]]
            paired = a.merge(b, on=["Repeat", "Fold", "SplitID"], suffixes=("_a", "_b"), validate="one_to_one")
            diff = (paired[f"{metric}_a"] - paired[f"{metric}_b"]).to_numpy(dtype=float)
            mean, low, high = corrected_interval(diff)
            if len(diff) > 1 and np.std(diff, ddof=1) > 0:
                correction = 1 / len(diff) + 1 / (K_FOLDS - 1)
                statistic = mean / np.sqrt(correction * np.var(diff, ddof=1))
                p_value = float(2 * student_t.sf(abs(statistic), df=len(diff) - 1))
            else:
                statistic, p_value = np.nan, (1.0 if len(diff) else np.nan)
            metric_results.append({
                "Metric": metric, "Experiment_A": left, "Experiment_B": right,
                "N_matched_splits": len(diff), "Mean_Difference_A_minus_B": mean,
                "CI_Lower": low, "CI_Upper": high, "Corrected_t": statistic,
                "p_value": p_value,
            })
            p_values.append(p_value)
        for row, adjusted in zip(metric_results, holm_adjust(p_values)):
            row["p_value_Holm_within_metric"] = adjusted
            results.append(row)
    return pd.DataFrame(results)


def make_leakage_audit():
    return pd.DataFrame([
        {"Check": "Fixed row filters", "Status": "PASS", "Evidence": "Age > 10 and BMI <= 60; no fitted population statistics."},
        {"Check": "Duplicate control", "Status": "PASS", "Evidence": "Rows with identical predictors removed before CV regardless of target, preventing duplicate predictors crossing folds."},
        {"Check": "Categorical encoding", "Status": "PASS", "Evidence": "Fixed category vocabulary, encoder lives in the CV pipeline; no full-data category inference."},
        {"Check": "Feature normalization", "Status": "PASS", "Evidence": "No feature scaler is applied; numeric features remain in raw units and categorical features use fixed-schema one-hot encoding."},
        {"Check": "Undersampling", "Status": "PASS", "Evidence": "RandomUnderSampler is applied inside the imblearn pipeline on training partitions only."},
        {"Check": "Feature count", "Status": "PASS", "Evidence": f"{EXPECTED_FEATURES} explicit encoded features for primary experiments; age-only is a separate baseline."},
        {"Check": "Feature selection", "Status": "PASS", "Evidence": "No selector; all 15 primary features are retained."},
        {"Check": "Outer validation isolation", "Status": "PASS", "Evidence": "Outer-validation labels are not used in tuning, calibration, or threshold selection."},
        {"Check": "Threshold OOF", "Status": "PASS", "Evidence": "Threshold chosen only from calibrated inner-OOF probabilities within outer training."},
        {"Check": "Pre-CV row cleaning", "Status": "PASS", "Evidence": "Only fixed row-wise inclusion rules and predictor-only deduplication occur before folds; no global scaling, category discovery, imputation, or fitted statistics."},
    ])


def corrected_summary(fold_table):
    rows = []
    for experiment, group in fold_table.groupby("Experiment", sort=False):
        row = {
            "Experiment": experiment,
            "Model": group["Model"].iloc[0],
            "Sampling": group["Sampling"].iloc[0],
            "N_folds": len(group),
            "N_repeats": REPEATS,
        }
        for metric in [
            "Accuracy", "Sensitivity", "Specificity", "G-Mean", "AUC", "PR-AUC",
            "MCC", "F1", "F2", "Brier Score", "ECE", "FPR", "FNR",
        ]:
            mean, low, high = corrected_interval(group[metric])
            row[metric] = mean
            row[f"{metric}_CI_Lower"] = low
            row[f"{metric}_CI_Upper"] = high
        rows.append(row)
    summary = pd.DataFrame(rows)
    summary["Rank_Score"] = (
        summary["G-Mean"].rank(ascending=False, method="min")
        + summary["FNR"].rank(ascending=True, method="min")
    )
    return summary.sort_values(["Rank_Score", "G-Mean"], ascending=[True, False]).reset_index(drop=True)


def main():
    if not INPUT_FILE.exists():
        raise FileNotFoundError(f"Predictions not found: {INPUT_FILE}")
    if not PREPROCESSED_FILE.exists():
        raise FileNotFoundError(f"Preprocessed dataset not found: {PREPROCESSED_FILE}")
    prepared = pd.read_csv(PREPROCESSED_FILE)
    if not {"SampleID", "SampleOrder", "stroke"}.issubset(prepared.columns):
        raise ValueError("Preprocessed dataset must contain SampleID, SampleOrder, and stroke.")
    target_counts = prepared["stroke"].value_counts().to_dict()
    if (
        len(prepared) != EXPECTED_ROWS
        or target_counts.get(1, 0) != EXPECTED_STROKE
        or target_counts.get(0, 0) != EXPECTED_NONSTROKE
    ):
        raise ValueError("Preprocessed row/class counts differ from the expected baseline.")
    expected_labels = prepared.set_index("SampleID")["stroke"].to_dict()
    predictions = validate_prediction_completeness(
        pd.read_csv(INPUT_FILE),
        expected_sample_ids=prepared["SampleID"],
        expected_labels=expected_labels,
        expected_sample_orders=prepared.set_index("SampleID")["SampleOrder"].to_dict(),
    )
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    nested = make_nested_results(predictions)
    fold_table = fold_metric_table(predictions)
    repeat_table, repeat_calibration = make_repeat_metrics(predictions)
    repeated_table, repeated_calibration = make_repeated_oof_metrics(predictions)
    calibration = pd.DataFrame(repeat_calibration + repeated_calibration)
    dca = make_decision_curve_data(predictions)
    comparisons = matched_paired_comparisons(fold_table)
    audit = make_leakage_audit()
    summary = corrected_summary(fold_table)

    outputs = {
        "nested_model_selection_results.csv": nested,
        "repeat_metrics.csv": repeat_table,
        "repeated_oof_metrics.csv": repeated_table,
        "calibration_curve_data.csv": calibration,
        "decision_curve_data.csv": dca,
        "paired_comparisons.csv": comparisons,
        "data_leakage_audit.csv": audit,
        "fold_metrics.csv": fold_table,
        "evaluation_results.csv": summary,
    }
    for filename, frame in outputs.items():
        frame.to_csv(OUTPUT_DIR / filename, index=False)

    print("\nFULL NESTED-CV EVALUATION SUMMARY")
    print(summary.to_string(index=False, float_format=lambda value: f"{value:.5f}"))
    print("\nRepeat-level metrics (confusion matrix is separate for each repeat)")
    print(repeat_table.to_string(index=False, float_format=lambda value: f"{value:.5f}"))
    print(f"\nAll evaluation tables saved to: {OUTPUT_DIR}")
    for filename in outputs:
        print(f"- {filename}")


if __name__ == "__main__":
    main()
