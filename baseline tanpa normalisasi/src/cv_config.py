"""Shared, manually editable settings for the nested stroke-prediction CV."""

import os
import math

# Change K here only; training, evaluation, SHAP and visualization import it.
K_FOLDS = 5
REPEATS = 2
RANDOM_STATE = 42
N_JOBS = 8
PRE_DISPATCH = 8
EXPECTED_FEATURES = 15
FEATURE_SCALING = "none"
EXPECTED_ROWS = 28_928
EXPECTED_STROKE = 548
EXPECTED_NONSTROKE = 28_380

# Optional control run; disabled by default. Set STROKE_CV_NO_UNDERSAMPLING=1 to enable.
INCLUDE_NO_UNDERSAMPLING = os.getenv("STROKE_CV_NO_UNDERSAMPLING", "0").lower() not in {
    "0", "false", "no", "off"
}

# Cache cap is enforced by pruning oldest joblib cache files at fold boundaries.
CACHE_ENABLED = os.getenv("STROKE_CV_CACHE_ENABLED", "1").lower() not in {
    "0", "false", "no", "off"
}
CACHE_MAX_GIB = float(os.getenv("STROKE_CV_CACHE_MAX_GIB", "20"))
if CACHE_ENABLED and (not math.isfinite(CACHE_MAX_GIB) or CACHE_MAX_GIB <= 0):
    raise ValueError("STROKE_CV_CACHE_MAX_GIB must be a positive finite number when cache is enabled.")

CALIBRATION_FOLDS = 3
CALIBRATION_SEED_OFFSET = 20_000
THRESHOLD_SEED_OFFSET = 30_000

CATEGORICAL_FEATURES = (
    "gender",
    "ever_married",
    "work_type",
    "Residence_type",
    "smoking_status",
)
NUMERIC_FEATURES = (
    "age",
    "hypertension",
    "heart_disease",
    "avg_glucose_level",
    "bmi",
)
CATEGORICAL_LEVELS = {
    "gender": ("Female", "Male", "Other"),
    "ever_married": ("No", "Yes"),
    "work_type": (
        "Govt_job", "Never_worked", "Private", "Self-employed", "children"
    ),
    "Residence_type": ("Rural", "Urban"),
    "smoking_status": ("formerly smoked", "never smoked", "smokes"),
}


def outer_seed(repeat: int) -> int:
    return RANDOM_STATE + repeat - 1


def inner_seed(repeat: int, fold: int) -> int:
    return RANDOM_STATE + 1000 * repeat + 10 * K_FOLDS + fold


def calibration_seed(repeat: int, fold: int) -> int:
    return RANDOM_STATE + CALIBRATION_SEED_OFFSET + 1000 * repeat + 10 * K_FOLDS + fold


def threshold_seed(repeat: int, fold: int) -> int:
    return RANDOM_STATE + THRESHOLD_SEED_OFFSET + 1000 * repeat + 10 * K_FOLDS + fold
