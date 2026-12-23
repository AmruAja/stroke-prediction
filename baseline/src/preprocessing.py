"""Deterministic row filtering and IDs; learned feature transforms belong in CV."""

import os
from pathlib import Path

import pandas as pd
from cv_config import (
    CATEGORICAL_FEATURES,
    CATEGORICAL_LEVELS,
    EXPECTED_FEATURES,
    EXPECTED_NONSTROKE,
    EXPECTED_ROWS,
    EXPECTED_STROKE,
    NUMERIC_FEATURES,
)

BASE_DIR = Path(__file__).resolve().parent.parent
INPUT_FILE = BASE_DIR / "data" / "dataset.csv"
OUTPUT_DIR = BASE_DIR / "preprocessing"
OUTPUT_FILE = OUTPUT_DIR / "preprocessed_data.csv"
EXCLUSION_AUDIT_FILE = OUTPUT_DIR / "exclusion_audit.csv"
TARGET = "stroke"


def preprocess_frame(frame: pd.DataFrame) -> pd.DataFrame:
    data = frame.copy()
    if TARGET not in data.columns:
        raise ValueError(f"Target column {TARGET!r} is missing.")

    if "id" in data.columns:
        sample_ids = data["id"].copy()
        data = data.drop(columns="id")
    else:
        sample_ids = pd.Series(data.index, index=data.index)
    data.insert(0, "SampleID", sample_ids.to_numpy())
    data.insert(0, "SampleOrder", range(len(data)))
    required_features = set(NUMERIC_FEATURES) | set(CATEGORICAL_FEATURES)
    missing_features = required_features.difference(data.columns)
    if missing_features:
        raise ValueError(f"Required feature columns are missing: {sorted(missing_features)}")

    # Fixed, row-wise inclusion criteria; no dataset statistics are learned.
    data = data.dropna(
        subset=[column for column in data.columns if column not in {"SampleID", "SampleOrder"}]
    )
    if "age" not in data.columns or "bmi" not in data.columns:
        raise ValueError("Required raw columns 'age' and 'bmi' are missing.")
    data = data.loc[(data["age"] > 10) & (data["bmi"] <= 60)].copy()

    # De-duplicate records before CV so identical rows cannot cross folds.
    feature_columns = [
        column for column in data.columns
        if column not in {"SampleID", "SampleOrder", TARGET}
    ]
    data = data.drop_duplicates(subset=feature_columns, keep="first")
    if data["SampleID"].duplicated().any():
        raise ValueError("SampleID must uniquely identify retained observations.")
    if not data["SampleOrder"].is_monotonic_increasing:
        raise ValueError("Preprocessing changed the source sample order.")
    return data.reset_index(drop=True)


def exclusion_audit(frame: pd.DataFrame) -> pd.DataFrame:
    """Report retained/excluded patient counts by sequential rule and class."""
    required = set(NUMERIC_FEATURES) | set(CATEGORICAL_FEATURES) | {TARGET}
    missing_columns = required.difference(frame.columns)
    if missing_columns:
        raise ValueError(f"Required audit columns are missing: {sorted(missing_columns)}")

    current = frame.copy()
    predictor_columns = [
        column for column in current.columns if column not in {"id", TARGET}
    ]
    records = []

    def record(step: str, excluded: pd.DataFrame) -> None:
        for label in (0, 1, "unknown"):
            class_mask = current[TARGET].isna() if label == "unknown" else current[TARGET].eq(label)
            excluded_mask = excluded[TARGET].isna() if label == "unknown" else excluded[TARGET].eq(label)
            records.append({
                "Stage": step,
                "Stroke": label,
                "Input_Count": int(class_mask.sum()),
                "Excluded_Count": int(excluded_mask.sum()),
                "Remaining_Count": int(class_mask.sum() - excluded_mask.sum()),
            })

    records.extend({
        "Stage": "input",
        "Stroke": label,
        "Input_Count": int(
            current[TARGET].isna().sum() if label == "unknown"
            else current[TARGET].eq(label).sum()
        ),
        "Excluded_Count": 0,
        "Remaining_Count": int(
            current[TARGET].isna().sum() if label == "unknown"
            else current[TARGET].eq(label).sum()
        ),
    } for label in (0, 1, "unknown"))

    missing_subset = [column for column in current.columns if column != "id"]
    excluded = current.loc[current[missing_subset].isna().any(axis=1)]
    record("missing_values", excluded)
    current = current.drop(index=excluded.index)

    excluded = current.loc[current["age"] <= 10]
    record("age_le_10", excluded)
    current = current.loc[current["age"] > 10]

    excluded = current.loc[current["bmi"] > 60]
    record("bmi_gt_60", excluded)
    current = current.loc[current["bmi"] <= 60]

    duplicate_mask = current.duplicated(subset=predictor_columns, keep="first")
    excluded = current.loc[duplicate_mask]
    record("duplicate_predictors", excluded)
    return pd.DataFrame(records)


def main() -> None:
    if not INPUT_FILE.exists():
        raise FileNotFoundError(f"Dataset not found: {INPUT_FILE}")
    raw = pd.read_csv(INPUT_FILE)
    audit = exclusion_audit(raw)
    result = preprocess_frame(raw)
    class_counts = result[TARGET].value_counts().to_dict()
    encoded_feature_count = sum(
        1 if name in NUMERIC_FEATURES else len(CATEGORICAL_LEVELS[name]) - 1
        for name in (*NUMERIC_FEATURES, *CATEGORICAL_FEATURES)
    )
    if (
        len(result) != EXPECTED_ROWS
        or class_counts.get(1, 0) != EXPECTED_STROKE
        or class_counts.get(0, 0) != EXPECTED_NONSTROKE
        or encoded_feature_count != EXPECTED_FEATURES
    ):
        raise ValueError(
            "Preprocessing contract mismatch: expected "
            f"{EXPECTED_ROWS:,} rows, {EXPECTED_FEATURES} encoded features, "
            f"{EXPECTED_STROKE} stroke and {EXPECTED_NONSTROKE} nonstroke; got "
            f"{len(result):,} rows, {encoded_feature_count} encoded features, "
            f"{class_counts.get(1, 0)} stroke and {class_counts.get(0, 0)} nonstroke."
        )
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    temp_file = OUTPUT_FILE.with_suffix(OUTPUT_FILE.suffix + ".tmp")
    try:
        result.to_csv(temp_file, index=False)
        os.replace(temp_file, OUTPUT_FILE)
    finally:
        temp_file.unlink(missing_ok=True)
    audit.to_csv(EXCLUSION_AUDIT_FILE, index=False)
    print(f"Rows retained: {len(result):,}")
    print(f"Encoded feature columns for CV: {encoded_feature_count}")
    print(f"Stroke: {class_counts[1]:,}; nonstroke: {class_counts[0]:,}")
    print(f"Saved fold-ready data: {OUTPUT_FILE}")


if __name__ == "__main__":
    main()
