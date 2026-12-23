"""Leakage-safe nested repeated CV for the stroke-prediction baseline."""

import gc
import hashlib
import importlib.metadata
import inspect
import json
import os
import re
import shutil
import time
import warnings
from pathlib import Path

os.environ["OMP_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"
os.environ["OPENBLAS_NUM_THREADS"] = "1"
os.environ["NUMEXPR_NUM_THREADS"] = "1"
os.environ.setdefault("LOKY_MAX_CPU_COUNT", str(max(1, (os.cpu_count() or 1) - 1)))

import numpy as np
import pandas as pd
from catboost import CatBoostClassifier
from imblearn.pipeline import Pipeline
from imblearn.under_sampling import RandomUnderSampler
from joblib import Memory
from sklearn.base import clone
from sklearn.calibration import CalibratedClassifierCV
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import GridSearchCV, ParameterGrid, StratifiedKFold
from sklearn.neural_network import MLPClassifier
from sklearn.neighbors import KNeighborsClassifier
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.svm import SVC
from xgboost import XGBClassifier

from cv_config import (
    CALIBRATION_FOLDS,
    CACHE_ENABLED,
    CACHE_MAX_GIB,
    CATEGORICAL_FEATURES,
    CATEGORICAL_LEVELS,
    EXPECTED_FEATURES,
    EXPECTED_NONSTROKE,
    EXPECTED_ROWS,
    EXPECTED_STROKE,
    INCLUDE_NO_UNDERSAMPLING,
    K_FOLDS,
    N_JOBS,
    NUMERIC_FEATURES,
    PRE_DISPATCH,
    RANDOM_STATE,
    REPEATS,
    calibration_seed,
    inner_seed,
    outer_seed,
    threshold_seed,
)

warnings.filterwarnings("ignore")

BASE_DIR = Path(__file__).resolve().parent.parent
SRC_DIR = Path(__file__).resolve().parent
INPUT_FILE = BASE_DIR / "preprocessing" / "preprocessed_data.csv"
OUTPUT_DIR = BASE_DIR / "model_training" / f"K_{K_FOLDS}"
CACHE_DIR = OUTPUT_DIR / "joblib_cache"
CACHE_RUNTIME_ENABLED = CACHE_ENABLED
CODE_SHA256 = hashlib.sha256(
    Path(__file__).read_bytes()
    + (SRC_DIR / "cv_config.py").read_bytes()
    + (SRC_DIR / "preprocessing.py").read_bytes()
).hexdigest()
TARGET = "stroke"
ID_COLUMN = "SampleID"

# These hashes identify the exact pre-resume baseline source used to create
# the existing K=2 artifacts in this workspace. They are accepted only after
# all data, grid, split, seed, and prediction-shard checks pass.
LEGACY_BASELINE_CODE_SHA256 = {
    "142030da935fdc7567b03f1d568e130045c5f1b3eff2a393cb072421a401a80e"
}
LEGACY_CACHE_PROFILE = (True, 20.0)
METHODOLOGY_REVISION = "nested-repeated-stratified-cv-baseline-v1"


def scientific_library_versions():
    packages = (
        "scikit-learn", "imbalanced-learn", "numpy", "scipy", "pandas",
        "joblib", "catboost", "xgboost",
    )
    return {name: importlib.metadata.version(name) for name in packages}


def scientific_code_signature():
    functions = (
        build_models, expected_splits, make_preprocessor, make_pipeline,
        gmean_threshold, make_calibrated, calibrated_inner_oof,
    )
    source = "\n".join(inspect.getsource(function) for function in functions)
    return hashlib.sha256(source.encode("utf-8")).hexdigest()


def build_models():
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
            verbose=False, random_seed=RANDOM_STATE, thread_count=1
        ),
    }
    grids = {
        "Logistic Regression": {
            "model__C": [0.01, 0.1, 1, 10, 100],
            "model__penalty": ["l1", "l2"],
        },
        "Random Forest": {
            "model__criterion": ["gini", "entropy"],
            "model__min_samples_leaf": [1, 2, 3, 4, 5],
            "model__min_samples_split": [2, 3, 4, 5, 6, 7],
            "model__n_estimators": [10, 15, 20, 25, 27, 30],
        },
        "XGBoost": {
            "model__max_depth": [1, 2, 3, 4, 5, 6, 7, 8, 9, 10],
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
    return models, grids


def raw_feature_names(data):
    return [
        name for name in (*NUMERIC_FEATURES, *CATEGORICAL_FEATURES)
        if name in data.columns
    ]


def make_preprocessor(feature_names):
    numeric = [name for name in feature_names if name in NUMERIC_FEATURES]
    categorical = [name for name in feature_names if name in CATEGORICAL_FEATURES]
    transformers = []
    if numeric:
        transformers.append(("numeric", "passthrough", numeric))
    if categorical:
        levels = [list(CATEGORICAL_LEVELS[name]) for name in categorical]
        encoder = OneHotEncoder(
            categories=levels,
            drop="first",
            handle_unknown="ignore",
            sparse_output=False,
        )
        transformers.append(("categorical", encoder, categorical))
    return ColumnTransformer(
        transformers,
        remainder="drop",
        verbose_feature_names_out=False,
    )


def make_pipeline(model, undersample, feature_names, memory=None):
    steps = [
        ("preprocess", make_preprocessor(feature_names)),
        ("scaler", StandardScaler()),
    ]
    if undersample:
        steps.append(("sampler", RandomUnderSampler(random_state=RANDOM_STATE)))
    steps.append(("model", clone(model)))
    return Pipeline(steps, memory=memory)


def gmean_threshold(y_true, probabilities):
    """Maximize G-Mean; exact ties select the largest finite threshold."""
    from sklearn.metrics import roc_curve

    fpr, tpr, thresholds = roc_curve(y_true, probabilities)
    finite = np.isfinite(thresholds)
    if not finite.any():
        return 0.5
    gmeans = np.sqrt(tpr[finite] * (1.0 - fpr[finite]))
    best_score = np.max(gmeans)
    tied = thresholds[finite][gmeans == best_score]
    return float(np.max(tied))


def experiment_slug(name):
    return re.sub(r"[^a-zA-Z0-9_-]+", "_", name).strip("_").lower()


def write_json(payload, path):
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_suffix(path.suffix + f".{os.getpid()}.{time.time_ns()}.tmp")
    try:
        temp.write_text(json.dumps(payload, indent=2, sort_keys=True), encoding="utf-8")
        os.replace(temp, path)
    finally:
        temp.unlink(missing_ok=True)


def write_csv(frame, path):
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_suffix(path.suffix + f".{os.getpid()}.{time.time_ns()}.tmp")
    try:
        frame.to_csv(temp, index=False)
        os.replace(temp, path)
    finally:
        temp.unlink(missing_ok=True)


def disable_cache_after_filesystem_error(error):
    global CACHE_RUNTIME_ENABLED
    CACHE_RUNTIME_ENABLED = False
    print(
        "WARNING: Joblib cache access failed; disabling cache for the rest of this run "
        f"without touching checkpoints. Cause: {error}",
        flush=True,
    )


def cache_size_bytes(path):
    if not path.exists():
        return 0
    try:
        return sum(file.stat().st_size for file in path.rglob("*") if file.is_file())
    except OSError as error:
        disable_cache_after_filesystem_error(error)
        return None


def enforce_cache_limit(path):
    """Prune oldest cached files until shared cache is within the configured cap."""
    if not CACHE_RUNTIME_ENABLED or CACHE_MAX_GIB <= 0 or not path.exists():
        return
    limit = int(CACHE_MAX_GIB * 1024**3)
    try:
        files = [file for file in path.rglob("*") if file.is_file()]
        total = sum(file.stat().st_size for file in files)
    except OSError as error:
        disable_cache_after_filesystem_error(error)
        return
    if total <= limit:
        return
    for file in sorted(files, key=lambda item: item.stat().st_mtime):
        try:
            total -= file.stat().st_size
            file.unlink(missing_ok=True)
        except OSError:
            continue
        if total <= limit:
            break
    try:
        directories = sorted(
            (item for item in path.rglob("*") if item.is_dir()),
            key=lambda item: len(item.parts),
            reverse=True,
        )
    except OSError as error:
        disable_cache_after_filesystem_error(error)
        return
    for directory in directories:
        try:
            directory.rmdir()
        except OSError:
            pass
    remaining = cache_size_bytes(path)
    if remaining is None:
        return
    if remaining > limit:
        raise RuntimeError(
            f"Joblib cache remains above configured cap: "
            f"{remaining / 1024**3:.2f} GiB > {CACHE_MAX_GIB:.2f} GiB."
        )


def data_signature(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def code_signature():
    return hashlib.sha256(
        Path(__file__).read_bytes()
        + (SRC_DIR / "cv_config.py").read_bytes()
        + (SRC_DIR / "preprocessing.py").read_bytes()
    ).hexdigest()


def load_data():
    if not INPUT_FILE.exists():
        raise FileNotFoundError(f"Preprocessed dataset missing: {INPUT_FILE}")
    data = pd.read_csv(INPUT_FILE)
    if TARGET not in data or ID_COLUMN not in data:
        raise ValueError(f"Preprocessed data must contain {TARGET!r} and {ID_COLUMN!r}.")
    features = raw_feature_names(data)
    encoded_feature_count = sum(
        1 if name in NUMERIC_FEATURES else len(CATEGORICAL_LEVELS[name]) - 1
        for name in features
    )
    if encoded_feature_count != EXPECTED_FEATURES:
        raise ValueError("Fixed preprocessing schema does not produce exactly 15 features.")
    if data[ID_COLUMN].isna().any() or data[ID_COLUMN].duplicated().any():
        raise ValueError("SampleID values must be present and unique.")
    if "SampleOrder" not in data.columns:
        raise ValueError("Preprocessed data must contain the stable 'SampleOrder' column.")
    sample_order = data["SampleOrder"].astype(int).reset_index(drop=True)
    if sample_order.duplicated().any() or not sample_order.is_monotonic_increasing:
        raise ValueError("SampleOrder must be unique and preserve preprocessing order.")
    y = data[TARGET].astype(int).reset_index(drop=True)
    X = data[features].reset_index(drop=True)
    sample_ids = data[ID_COLUMN].reset_index(drop=True)
    class_counts = y.value_counts().to_dict()
    if (
        len(data) != EXPECTED_ROWS
        or class_counts.get(1, 0) != EXPECTED_STROKE
        or class_counts.get(0, 0) != EXPECTED_NONSTROKE
    ):
        raise ValueError(
            "Preprocessed row/class counts differ from the expected baseline "
            f"({EXPECTED_ROWS} rows; {EXPECTED_STROKE} stroke; "
            f"{EXPECTED_NONSTROKE} nonstroke): rows={len(data)}, counts={class_counts}."
        )
    if y.nunique() != 2 or y.value_counts().min() < K_FOLDS:
        raise ValueError("Both classes need at least K_FOLDS observations.")
    return X, y, sample_ids, sample_order, features


def expected_splits(X, y):
    splits = []
    for repeat in range(1, REPEATS + 1):
        outer = StratifiedKFold(
            n_splits=K_FOLDS, shuffle=True, random_state=outer_seed(repeat)
        )
        for fold, (train_idx, validation_idx) in enumerate(outer.split(X, y), start=1):
            splits.append(
                {
                    "repeat": repeat,
                    "fold": fold,
                    "train_idx": train_idx,
                    "validation_idx": validation_idx,
                    "outer_seed": outer_seed(repeat),
                    "inner_seed": inner_seed(repeat, fold),
                    "calibration_seed": calibration_seed(repeat, fold),
                    "threshold_seed": threshold_seed(repeat, fold),
                    "split_id": f"r{repeat}_f{fold}",
                }
            )
    return splits


def signature_for(path, feature_names, model_name, variant, grid, model):
    payload = {
        "data_sha256": data_signature(path),
        "methodology_revision": METHODOLOGY_REVISION,
        "scientific_code_sha256": scientific_code_signature(),
        "features": list(feature_names),
        "model": model_name,
        "variant": variant,
        "grid": repr(grid),
        "estimator": repr(model.get_params(deep=True)),
        "K": K_FOLDS,
        "repeats": REPEATS,
        "seed": RANDOM_STATE,
        "calibration": ["sigmoid", CALIBRATION_FOLDS, True],
        "threshold": ["calibrated_inner_OOF_gmean", K_FOLDS, "largest_finite"],
        "scaler": "StandardScaler_in_CV_pipeline",
        "feature_selection": False,
        "library_versions": scientific_library_versions(),
        "no_undersampling": INCLUDE_NO_UNDERSAMPLING,
    }
    return hashlib.sha256(json.dumps(payload, sort_keys=True).encode()).hexdigest()


def legacy_signatures_for(path, feature_names, model_name, variant, grid, model):
    """Reconstruct only the known pre-manifest signature format."""
    if variant != "undersampling" or INCLUDE_NO_UNDERSAMPLING:
        return set()
    signatures = set()
    for legacy_code_sha256 in LEGACY_BASELINE_CODE_SHA256:
        payload = {
            "data_sha256": data_signature(path),
            "code_sha256": legacy_code_sha256,
            "features": list(feature_names),
            "model": model_name,
            "variant": variant,
            "grid": repr(grid),
            "estimator": repr(model.get_params(deep=True)),
            "K": K_FOLDS,
            "repeats": REPEATS,
            "seed": RANDOM_STATE,
            "cache": list(LEGACY_CACHE_PROFILE),
            "no_undersampling": False,
        }
        signatures.add(hashlib.sha256(json.dumps(payload, sort_keys=True).encode()).hexdigest())
    return signatures


def archive_checkpoint(path):
    """Retain an incompatible artifact before a replacement is written."""
    if not path.exists():
        return
    archive_dir = path.parent.parent / "rejected_checkpoint_archive"
    archive_dir.mkdir(parents=True, exist_ok=True)
    destination = archive_dir / f"{path.parent.name}_{path.name}_{time.time_ns()}.bak"
    shutil.copy2(path, destination)
    print(f"ARCHIVED incompatible checkpoint: {destination}", flush=True)


def json_parameter_value(value):
    if isinstance(value, tuple):
        return [json_parameter_value(item) for item in value]
    if isinstance(value, list):
        return [json_parameter_value(item) for item in value]
    return value


def load_compatible_tuning(path, signatures, split, grid):
    if not path.exists():
        return None
    try:
        candidate = json.loads(path.read_text(encoding="utf-8"))
        if (
            candidate.get("signature") not in signatures
            or not isinstance(candidate.get("code_sha256"), str)
            or re.fullmatch(r"[0-9a-f]{64}", candidate["code_sha256"]) is None
            or candidate.get("methodology_sha256") != scientific_code_signature()
            or candidate.get("library_versions") != scientific_library_versions()
            or candidate.get("status") != "tuned"
            or candidate.get("split_id") != split["split_id"]
            or candidate.get("repeat") != split["repeat"]
            or candidate.get("fold") != split["fold"]
            or candidate.get("outer_seed") != split["outer_seed"]
            or candidate.get("inner_seed") != split["inner_seed"]
            or not np.isfinite(float(candidate.get("inner_auc", np.nan)))
            or set(candidate.get("best_params", {}))
            != {key.removeprefix("model__") for key in grid}
        ):
            return None
        valid_params = {
            json.dumps(
                {
                    key.removeprefix("model__"): json_parameter_value(value)
                    for key, value in params.items()
                },
                sort_keys=True,
            )
            for params in ParameterGrid(grid)
        }
        if json.dumps(candidate["best_params"], sort_keys=True) not in valid_params:
            return None
        return candidate
    except (OSError, ValueError, TypeError, AttributeError, KeyError):
        return None


def is_compatible_complete_checkpoint(marker, signatures, expected_folds):
    code_hash = marker.get("code_sha256")
    is_legacy = code_hash in LEGACY_BASELINE_CODE_SHA256
    return bool(
        marker.get("status") == "complete"
        and marker.get("signature") in signatures
        and isinstance(code_hash, str)
        and re.fullmatch(r"[0-9a-f]{64}", code_hash) is not None
        and (
            is_legacy
            or (
                marker.get("methodology_sha256") == scientific_code_signature()
                and marker.get("library_versions") == scientific_library_versions()
            )
        )
        and marker.get("expected_folds") == expected_folds
        and marker.get("validated_folds") == expected_folds
    )


def validate_fold_checkpoint(
    path, signature, experiment, split, y, sample_ids, sample_order, grid=None
):
    if not path.exists():
        return False
    try:
        rows = pd.read_csv(path)
        required = {
            "RunSignature", "CodeSHA256", "Experiment", "Repeat", "Fold", "SplitID",
            "SampleID", "SampleOrder", "OuterSeed", "InnerSeed", "CalibrationSeed", "ThresholdSeed",
            "ThresholdCalibrationSeeds", "ThresholdOOF_Source", "Actual", "Predicted",
            "CalibrationMethod", "CalibrationFolds", "CalibrationEnsemble",
            "ThresholdTieRule", "Probability", "Threshold", "Best_Params", "InnerAUC",
        }
        if rows.empty or not required.issubset(rows.columns):
            return False
        allowed_signatures = {signature} if isinstance(signature, str) else set(signature)
        code_hashes = set(rows["CodeSHA256"].astype(str))
        is_legacy = code_hashes.issubset(LEGACY_BASELINE_CODE_SHA256)
        if not is_legacy and (
            "MethodologySHA256" not in rows.columns
            or not rows["MethodologySHA256"].eq(scientific_code_signature()).all()
        ):
            return False
        checks = [
            rows["RunSignature"].isin(allowed_signatures).all(),
            rows["CodeSHA256"].astype(str).map(
                lambda value: re.fullmatch(r"[0-9a-f]{64}", value) is not None
            ).all(),
            rows["Experiment"].eq(experiment).all(),
            rows["Repeat"].eq(split["repeat"]).all(),
            rows["Fold"].eq(split["fold"]).all(),
            rows["SplitID"].eq(split["split_id"]).all(),
            rows["OuterSeed"].eq(split["outer_seed"]).all(),
            rows["InnerSeed"].eq(split["inner_seed"]).all(),
            rows["CalibrationSeed"].eq(split["calibration_seed"]).all(),
            rows["ThresholdSeed"].eq(split["threshold_seed"]).all(),
            rows["ThresholdOOF_Source"].eq("calibrated_inner_OOF").all(),
            rows["CalibrationMethod"].eq("sigmoid").all(),
            rows["CalibrationFolds"].eq(CALIBRATION_FOLDS).all(),
            rows["CalibrationEnsemble"].astype(str).str.lower().isin(["true", "1"]).all(),
            rows["ThresholdTieRule"].eq("largest_finite").all(),
            rows["ThresholdCalibrationSeeds"].eq(
                json.dumps([split["threshold_seed"] + i for i in range(1, K_FOLDS + 1)])
            ).all(),
        ]
        if not all(checks):
            return False
        if not is_legacy:
            if "LibraryVersions" not in rows.columns:
                return False
            expected_versions = json.dumps(scientific_library_versions(), sort_keys=True)
            if not rows["LibraryVersions"].eq(expected_versions).all():
                return False
        if grid is not None:
            valid_params = {
                json.dumps(
                    {
                        key.removeprefix("model__"): json_parameter_value(value)
                        for key, value in candidate.items()
                    },
                    sort_keys=True,
                )
                for candidate in ParameterGrid(grid)
            }
            observed_params = rows["Best_Params"].map(
                lambda value: json.dumps(json.loads(value), sort_keys=True)
            )
            if not observed_params.isin(valid_params).all():
                return False
            if not np.isfinite(rows["InnerAUC"].to_numpy(dtype=float)).all():
                return False
        expected_positions = split["validation_idx"]
        expected_ids = sample_ids.iloc[expected_positions].astype(str).to_numpy()
        expected_order = sample_order.iloc[expected_positions].to_numpy(dtype=int)
        ids = rows["SampleID"].astype(str).to_numpy()
        if len(ids) != len(expected_ids) or not np.array_equal(np.sort(ids), np.sort(expected_ids)):
            return False
        if rows["SampleID"].astype(str).duplicated().any():
            return False
        expected_y = y.iloc[expected_positions].to_numpy(dtype=int)
        actual_by_id = dict(zip(rows["SampleID"].astype(str), rows["Actual"].astype(int)))
        expected_by_id = dict(zip(expected_ids, expected_y))
        if actual_by_id != expected_by_id:
            return False
        expected_order_by_id = dict(zip(expected_ids, expected_order))
        actual_order_by_id = dict(
            zip(rows["SampleID"].astype(str), rows["SampleOrder"].astype(int))
        )
        if actual_order_by_id != expected_order_by_id:
            return False
        probabilities = rows["Probability"].to_numpy(dtype=float)
        thresholds = rows["Threshold"].to_numpy(dtype=float)
        predicted = rows["Predicted"].to_numpy(dtype=int)
        return bool(
            rows["Predicted"].isin([0, 1]).all()
            and np.isfinite(probabilities).all()
            and ((probabilities >= 0) & (probabilities <= 1)).all()
            and np.isfinite(thresholds).all()
            and ((thresholds >= 0) & (thresholds <= 1)).all()
            and rows["Threshold"].nunique() == 1
            and np.array_equal(predicted, (probabilities >= thresholds).astype(int))
            and rows["Best_Params"].notna().all()
            and np.isfinite(rows["InnerAUC"].to_numpy(dtype=float)).all()
        )
    except (OSError, ValueError, KeyError, TypeError, pd.errors.ParserError):
        return False


def make_calibrated(base_pipeline, seed):
    calibration = StratifiedKFold(
        n_splits=CALIBRATION_FOLDS, shuffle=True, random_state=seed
    )
    # Fit clone receives the CV-local preprocessing pipeline; ensemble retains
    # the three independently calibrated fold estimators.
    return CalibratedClassifierCV(
        estimator=clone(base_pipeline), method="sigmoid", cv=calibration, ensemble=True
    )


def calibrated_inner_oof(X_train, y_train, base_pipeline, seed):
    """Calibrated OOF scores, using a distinct calibration seed per inner fold."""
    threshold_cv = StratifiedKFold(n_splits=K_FOLDS, shuffle=True, random_state=seed)
    oof = np.full(len(y_train), np.nan, dtype=float)
    fold_seeds = []
    for inner_fold, (fit_idx, held_idx) in enumerate(
        threshold_cv.split(X_train, y_train), start=1
    ):
        fold_calibration_seed = seed + inner_fold
        calibrated = make_calibrated(base_pipeline, fold_calibration_seed)
        calibrated.fit(X_train.iloc[fit_idx], y_train.iloc[fit_idx])
        oof[held_idx] = calibrated.predict_proba(X_train.iloc[held_idx])[:, 1]
        fold_seeds.append(fold_calibration_seed)
        del calibrated
        gc.collect()
        enforce_cache_limit(CACHE_DIR)
    if not np.isfinite(oof).all():
        raise RuntimeError("Calibrated inner-OOF probabilities are incomplete.")
    return oof, fold_seeds


def run_classifier(
    model_name, model, grid, feature_names, variant, X, y,
    sample_ids, sample_order, splits,
):
    experiment = f"{model_name} | {variant}"
    variant_dir = OUTPUT_DIR / variant
    model_dir = variant_dir / "checkpoints" / experiment_slug(model_name)
    tuned_dir = model_dir / "tuned"
    prediction_dir = model_dir / "predictions"
    tuned_dir.mkdir(parents=True, exist_ok=True)
    prediction_dir.mkdir(parents=True, exist_ok=True)
    signature = signature_for(INPUT_FILE, feature_names, model_name, variant, grid, model)
    compatible_signatures = {signature} | legacy_signatures_for(
        INPUT_FILE, feature_names, model_name, variant, grid, model
    )
    complete_file = model_dir / "complete.json"

    all_shards_valid = all(
        validate_fold_checkpoint(
            prediction_dir / f"{split['split_id']}.csv",
            compatible_signatures, experiment, split, y, sample_ids, sample_order,
            grid,
        )
        for split in splits
    )
    if complete_file.exists():
        try:
            complete = json.loads(complete_file.read_text(encoding="utf-8"))
            if (
                all_shards_valid
                and is_compatible_complete_checkpoint(
                    complete, compatible_signatures, len(splits)
                )
            ):
                print(f"RESUMED complete classifier: {experiment}; SKIPPED all {len(splits)} folds", flush=True)
                return pd.concat(
                    [pd.read_csv(prediction_dir / f"{s['split_id']}.csv") for s in splits],
                    ignore_index=True,
                )
        except (OSError, ValueError, AttributeError, TypeError):
            pass
        if complete_file.exists():
            archive_checkpoint(complete_file)

    cache = Memory(location=str(CACHE_DIR), verbose=0) if CACHE_RUNTIME_ENABLED else None
    X_model = X.loc[:, feature_names]
    for split_number, split in enumerate(splits, start=1):
        repeat, fold = split["repeat"], split["fold"]
        prediction_path = prediction_dir / f"{split['split_id']}.csv"
        if validate_fold_checkpoint(
            prediction_path, compatible_signatures, experiment, split, y,
            sample_ids, sample_order, grid,
        ):
            print(
                f"SKIPPED valid fold: {experiment} {split['split_id']} "
                f"({split_number}/{len(splits)})",
                flush=True,
            )
            continue
        if prediction_path.exists():
            archive_checkpoint(prediction_path)
        split_started = time.perf_counter()
        print(
            f"{experiment}: {split['split_id']} started; "
            f"repeat={repeat}/{REPEATS}, fold={fold}/{K_FOLDS}",
            flush=True,
        )

        train_idx = split["train_idx"]
        validation_idx = split["validation_idx"]
        X_train, y_train = X_model.iloc[train_idx], y.iloc[train_idx]
        X_validation, y_validation = X_model.iloc[validation_idx], y.iloc[validation_idx]
        tuned_path = tuned_dir / f"{split['split_id']}.json"
        tuned = load_compatible_tuning(tuned_path, compatible_signatures, split, grid)

        if tuned is None:
            if tuned_path.exists():
                archive_checkpoint(tuned_path)
            print(
                f"TUNING: {experiment} {split['split_id']} ({split_number}/{len(splits)})",
                flush=True,
            )
            inner_cv = StratifiedKFold(
                n_splits=K_FOLDS, shuffle=True, random_state=split["inner_seed"]
            )
            search = GridSearchCV(
                make_pipeline(model, variant == "undersampling", feature_names, cache),
                grid,
                cv=inner_cv,
                scoring="roc_auc",
                n_jobs=N_JOBS,
                pre_dispatch=PRE_DISPATCH,
                refit=False,
                return_train_score=False,
                error_score="raise",
            )
            search.fit(X_train, y_train)
            params = {
                key.removeprefix("model__"): (
                    list(value) if isinstance(value, tuple) else value
                )
                for key, value in search.best_params_.items()
            }
            tuned = {
                "status": "tuned",
                "signature": signature,
                "code_sha256": code_signature(),
                "methodology_sha256": scientific_code_signature(),
                "library_versions": scientific_library_versions(),
                "split_id": split["split_id"],
                "repeat": repeat,
                "fold": fold,
                "outer_seed": split["outer_seed"],
                "inner_seed": split["inner_seed"],
                "best_params": params,
                "inner_auc": float(search.best_score_),
            }
            write_json(tuned, tuned_path)
            print(
                f"TUNED: {experiment} {split['split_id']} inner ROC-AUC="
                f"{search.best_score_:.5f}; params={params}",
                flush=True,
            )
            del search
            gc.collect()
            enforce_cache_limit(CACHE_DIR)
            if not CACHE_RUNTIME_ENABLED:
                cache = None
        else:
            print(
                f"RESUMED TUNED: {experiment} {split['split_id']} "
                f"({split_number}/{len(splits)}); params={tuned['best_params']}",
                flush=True,
            )

        base_pipeline = make_pipeline(
            model, variant == "undersampling", feature_names, cache
        )
        base_pipeline.set_params(
            **{f"model__{key}": tuple(value) if isinstance(value, list) else value
               for key, value in tuned["best_params"].items()}
        )
        calibration_seed_value = split["calibration_seed"]
        calibrated_oof, oof_calibration_seeds = calibrated_inner_oof(
            X_train,
            y_train,
            base_pipeline,
            split["threshold_seed"],
        )
        threshold = gmean_threshold(y_train, calibrated_oof)

        final_calibrated = make_calibrated(base_pipeline, calibration_seed_value)
        final_calibrated.fit(X_train, y_train)
        probability = final_calibrated.predict_proba(X_validation)[:, 1]
        predicted = (probability >= threshold).astype(int)
        output = pd.DataFrame(
            {
                "RunSignature": signature,
                "CodeSHA256": code_signature(),
                "MethodologySHA256": scientific_code_signature(),
                "LibraryVersions": json.dumps(scientific_library_versions(), sort_keys=True),
                "Experiment": experiment,
                "Model": model_name,
                "Sampling": variant,
                "Repeat": repeat,
                "Fold": fold,
                "SplitID": split["split_id"],
                "SampleID": sample_ids.iloc[validation_idx].to_numpy(),
                "SampleOrder": sample_order.iloc[validation_idx].to_numpy(),
                "OuterSeed": split["outer_seed"],
                "InnerSeed": split["inner_seed"],
                "CalibrationSeed": calibration_seed_value,
                "ThresholdSeed": split["threshold_seed"],
                "ThresholdCalibrationSeeds": json.dumps(oof_calibration_seeds),
                "CalibrationMethod": "sigmoid",
                "CalibrationFolds": CALIBRATION_FOLDS,
                "CalibrationEnsemble": True,
                "ThresholdTieRule": "largest_finite",
                "Actual": y_validation.to_numpy(),
                "Predicted": predicted,
                "Probability": probability,
                "Threshold": threshold,
                "Best_Params": json.dumps(tuned["best_params"], sort_keys=True),
                "InnerAUC": tuned["inner_auc"],
                "ThresholdOOF_Source": "calibrated_inner_OOF",
                "FeatureCount": EXPECTED_FEATURES if len(feature_names) > 1 else 1,
                "FeatureSelection": False,
            }
        )
        write_csv(output, prediction_path)
        del final_calibrated, base_pipeline, calibrated_oof
        gc.collect()
        enforce_cache_limit(CACHE_DIR)
        if not CACHE_RUNTIME_ENABLED:
            cache = None
        elapsed = time.perf_counter() - split_started
        minutes, seconds = divmod(int(elapsed), 60)
        print(
            f"SAVED: {experiment} {split['split_id']} ({split_number}/{len(splits)}); "
            f"inner AUC={tuned['inner_auc']:.4f}; threshold={threshold:.6f}; "
            f"elapsed={elapsed:.1f}s ({minutes}m {seconds:02d}s)",
            flush=True,
        )

    validated = all(
        validate_fold_checkpoint(
            prediction_dir / f"{split['split_id']}.csv",
            compatible_signatures, experiment, split, y, sample_ids, sample_order,
            grid,
        )
        for split in splits
    )
    if not validated:
        raise RuntimeError(f"Fold prediction validation failed: {experiment}")
    write_json(
        {
            "status": "complete",
            "signature": signature,
            "code_sha256": code_signature(),
            "methodology_sha256": scientific_code_signature(),
            "library_versions": scientific_library_versions(),
            "experiment": experiment,
            "expected_folds": len(splits),
            "validated_folds": len(splits),
        },
        complete_file,
    )
    return pd.concat(
        [pd.read_csv(prediction_dir / f"{split['split_id']}.csv") for split in splits],
        ignore_index=True,
    )


def validate_prediction_coverage(
    predictions, sample_ids, sample_order, expected_experiments
):
    if set(predictions["Experiment"].unique()) != set(expected_experiments):
        raise ValueError("Missing or unexpected experiment(s) in combined predictions.")
    expected_ids = set(sample_ids.astype(str))
    expected_order_by_id = dict(zip(sample_ids.astype(str), sample_order.astype(int)))
    expected_splits = {f"r{r}_f{f}" for r in range(1, REPEATS + 1)
                       for f in range(1, K_FOLDS + 1)}
    for experiment, rows in predictions.groupby("Experiment", sort=False):
        if set(rows["SplitID"]) != expected_splits:
            raise ValueError(f"Missing split ID(s) for {experiment}.")
        for repeat in range(1, REPEATS + 1):
            subset = rows.loc[rows["Repeat"] == repeat]
            ids = subset["SampleID"].astype(str)
            if len(ids) != len(sample_ids) or ids.nunique() != len(sample_ids) or set(ids) != expected_ids:
                raise ValueError(f"Incomplete/duplicate SampleID coverage: {experiment}, repeat {repeat}.")
            observed_order = dict(
                zip(subset["SampleID"].astype(str), subset["SampleOrder"].astype(int))
            )
            if observed_order != expected_order_by_id:
                raise ValueError(f"SampleID/SampleOrder mapping changed: {experiment}, repeat {repeat}.")


def main():
    X, y, sample_ids, sample_order, features = load_data()
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    enforce_cache_limit(CACHE_DIR)
    models, grids = build_models()
    splits = expected_splits(X, y)
    variants = ["undersampling"]
    if INCLUDE_NO_UNDERSAMPLING:
        variants.append("no_undersampling")
    runs = []
    expected_experiments = []
    started = time.perf_counter()

    print("NESTED REPEATED STRATIFIED CV CONFIGURATION")
    print(
        f"K={K_FOLDS}; outer repeats={REPEATS}; outer seed=42+repeat-1; "
        "inner=StratifiedKFold(5, one repeat); "
        "inner seed=42+1000*repeat+10*K+fold"
    )
    print(
        "Calibration=sigmoid/3-fold/ensemble=True; "
        "seed=42+20000+1000*r+10*K+f"
    )
    print(
        "Threshold=G-Mean on calibrated inner-OOF; "
        "seed=42+30000+1000*r+10*K+f; calibration seed adds inner-fold index; "
        "ties choose largest finite threshold"
    )
    print(
        f"seed={RANDOM_STATE}; N_JOBS={N_JOBS}; PRE_DISPATCH={PRE_DISPATCH}; "
        f"cache={'on' if CACHE_RUNTIME_ENABLED else 'off'} (max {CACHE_MAX_GIB:.2f} GiB); "
        f"no-undersampling run={'on' if INCLUDE_NO_UNDERSAMPLING else 'off'}"
    )
    print(f"Primary features ({len(features)}; no selection): {features}")
    print("Classifier candidate counts:")
    total_candidates = 0
    for model_name, grid in grids.items():
        candidate_count = len(list(ParameterGrid(grid)))
        total_candidates += candidate_count
        print(f"  {model_name}: {candidate_count}")
    print(f"Seven-classifier grid candidates: {total_candidates:,}")
    print("  Age-only Logistic Regression: 10")
    experiment_count = len(models) * len(variants) + 1
    print(f"Experiments scheduled: {experiment_count}")

    experiment_index = 0
    for variant in variants:
        for model_name, model in models.items():
            experiment_index += 1
            experiment = f"{model_name} | {variant}"
            print(
                f"PROGRESS classifier {experiment_index}/{experiment_count}: {experiment}",
                flush=True,
            )
            expected_experiments.append(experiment)
            runs.append(
                run_classifier(
                    model_name, model, grids[model_name], features, variant,
                    X, y, sample_ids, sample_order, splits,
                )
            )
        if variant == "undersampling":
            # The requested age-only comparator uses the same scaler and balancing.
            age_experiment = f"Age-only Logistic Regression | {variant}"
            experiment_index += 1
            print(
                f"PROGRESS classifier {experiment_index}/{experiment_count}: {age_experiment}",
                flush=True,
            )
            expected_experiments.append(age_experiment)
            age_grid = {
                "model__C": [0.01, 0.1, 1, 10, 100],
                "model__penalty": ["l1", "l2"],
            }
            runs.append(
                run_classifier(
                    "Age-only Logistic Regression",
                    models["Logistic Regression"],
                    age_grid,
                    ["age"],
                    variant,
                    X,
                    y,
                    sample_ids,
                    sample_order,
                    splits,
                )
            )

    predictions = pd.concat(runs, ignore_index=True)
    validate_prediction_coverage(
        predictions, sample_ids, sample_order, expected_experiments
    )
    predictions = predictions.sort_values(
        ["Experiment", "Repeat", "Fold", "SampleOrder"]
    ).reset_index(drop=True)
    artifact_code_hashes = sorted(predictions["CodeSHA256"].astype(str).unique())
    current_artifacts_present = code_signature() in artifact_code_hashes
    write_csv(predictions, OUTPUT_DIR / "training_predictions.csv")
    params = predictions[
        ["Experiment", "Model", "Sampling", "Repeat", "Fold", "SplitID",
         "OuterSeed", "InnerSeed", "CalibrationSeed", "ThresholdSeed",
         "ThresholdCalibrationSeeds", "Best_Params", "InnerAUC", "Threshold"]
    ].drop_duplicates()
    write_csv(params, OUTPUT_DIR / "best_params_per_fold.csv")
    cache_bytes_after_run = cache_size_bytes(CACHE_DIR)
    write_json(
        {
            "status": "complete",
            "K": K_FOLDS,
            "repeats": REPEATS,
            "experiments": expected_experiments,
            "sample_count": len(y),
            "features": features,
            "feature_selection": False,
            "normalization": True,
            "scenario": "Baseline",
            "methodology_revision": METHODOLOGY_REVISION,
            "methodology_sha256": scientific_code_signature(),
            "library_versions": (
                scientific_library_versions() if current_artifacts_present else None
            ),
            "current_environment_library_versions": scientific_library_versions(),
            "artifact_code_sha256": artifact_code_hashes,
            "legacy_artifact_versions_unrecorded": bool(
                any(value in LEGACY_BASELINE_CODE_SHA256 for value in artifact_code_hashes)
            ),
            "cache_enabled": CACHE_RUNTIME_ENABLED,
            "cache_max_gib": CACHE_MAX_GIB,
            "cache_bytes_after_run": cache_bytes_after_run,
            "code_sha256": code_signature(),
        },
        OUTPUT_DIR / "run_metadata.json",
    )
    print(f"Validated out-of-fold predictions: {OUTPUT_DIR / 'training_predictions.csv'}")
    print(f"Runtime minutes: {(time.perf_counter() - started) / 60:.1f}")


if __name__ == "__main__":
    main()
