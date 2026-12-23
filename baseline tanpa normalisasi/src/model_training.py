"""Leakage-safe nested repeated CV for the stroke-prediction baseline."""

import gc
import hashlib
import json
import os
import re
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
from sklearn.preprocessing import OneHotEncoder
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
    FEATURE_SCALING,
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
CODE_SHA256 = hashlib.sha256(
    Path(__file__).read_bytes()
    + (SRC_DIR / "cv_config.py").read_bytes()
    + (SRC_DIR / "preprocessing.py").read_bytes()
).hexdigest()
TARGET = "stroke"
ID_COLUMN = "SampleID"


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
            verbose=False,
            random_seed=RANDOM_STATE,
            thread_count=1,
            train_dir=str(OUTPUT_DIR / "catboost_info"),
            allow_writing_files=False,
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
    steps = [("preprocess", make_preprocessor(feature_names))]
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
    temp = path.with_suffix(path.suffix + ".tmp")
    temp.write_text(json.dumps(payload, indent=2, sort_keys=True), encoding="utf-8")
    os.replace(temp, path)


def write_csv(frame, path):
    temp = path.with_suffix(path.suffix + ".tmp")
    frame.to_csv(temp, index=False)
    os.replace(temp, path)


def cache_size_bytes(path):
    return sum(file.stat().st_size for file in path.rglob("*") if file.is_file()) if path.exists() else 0


def enforce_cache_limit(path):
    """Prune oldest cached files until shared cache is within the configured cap."""
    if not CACHE_ENABLED or CACHE_MAX_GIB <= 0 or not path.exists():
        return
    limit = int(CACHE_MAX_GIB * 1024**3)
    files = [file for file in path.rglob("*") if file.is_file()]
    total = sum(file.stat().st_size for file in files)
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
    for directory in sorted(
        (item for item in path.rglob("*") if item.is_dir()),
        key=lambda item: len(item.parts),
        reverse=True,
    ):
        try:
            directory.rmdir()
        except OSError:
            pass
    remaining = cache_size_bytes(path)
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
        "code_sha256": code_signature(),
        "features": list(feature_names),
        "model": model_name,
        "variant": variant,
        "grid": repr(grid),
        "estimator": repr(model.get_params(deep=True)),
        "K": K_FOLDS,
        "repeats": REPEATS,
        "seed": RANDOM_STATE,
        "cache": [CACHE_ENABLED, CACHE_MAX_GIB],
        "no_undersampling": INCLUDE_NO_UNDERSAMPLING,
        "feature_scaling": FEATURE_SCALING,
    }
    return hashlib.sha256(json.dumps(payload, sort_keys=True).encode()).hexdigest()


def validate_fold_checkpoint(
    path, signature, experiment, split, y, sample_ids, sample_order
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
            "ThresholdTieRule", "FeatureScaling", "Probability", "Threshold",
            "Best_Params", "InnerAUC",
        }
        if rows.empty or not required.issubset(rows.columns):
            return False
        checks = [
            rows["RunSignature"].eq(signature).all(),
            rows["CodeSHA256"].eq(code_signature()).all(),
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
            rows["FeatureScaling"].eq(FEATURE_SCALING).all(),
            rows["ThresholdCalibrationSeeds"].eq(
                json.dumps([split["threshold_seed"] + i for i in range(1, K_FOLDS + 1)])
            ).all(),
        ]
        if not all(checks):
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
    complete_file = model_dir / "complete.json"

    all_shards_valid = all(
        validate_fold_checkpoint(
            prediction_dir / f"{split['split_id']}.csv",
            signature, experiment, split, y, sample_ids, sample_order,
        )
        for split in splits
    )
    if complete_file.exists():
        try:
            complete = json.loads(complete_file.read_text(encoding="utf-8"))
            if (
                all_shards_valid
                and complete.get("status") == "complete"
                and complete.get("signature") == signature
                and complete.get("code_sha256") == code_signature()
                and complete.get("feature_scaling") == FEATURE_SCALING
                and complete.get("expected_folds") == len(splits)
            ):
                return pd.concat(
                    [pd.read_csv(prediction_dir / f"{s['split_id']}.csv") for s in splits],
                    ignore_index=True,
                )
        except (OSError, ValueError, AttributeError, TypeError):
            pass
        complete_file.unlink(missing_ok=True)

    cache = Memory(location=str(CACHE_DIR), verbose=0) if CACHE_ENABLED else None
    X_model = X.loc[:, feature_names]
    for split in splits:
        repeat, fold = split["repeat"], split["fold"]
        prediction_path = prediction_dir / f"{split['split_id']}.csv"
        if validate_fold_checkpoint(
            prediction_path, signature, experiment, split, y, sample_ids, sample_order
        ):
            continue
        prediction_path.unlink(missing_ok=True)

        train_idx = split["train_idx"]
        validation_idx = split["validation_idx"]
        X_train, y_train = X_model.iloc[train_idx], y.iloc[train_idx]
        X_validation, y_validation = X_model.iloc[validation_idx], y.iloc[validation_idx]
        tuned_path = tuned_dir / f"{split['split_id']}.json"
        tuned = None
        if tuned_path.exists():
            try:
                candidate = json.loads(tuned_path.read_text(encoding="utf-8"))
                if (
                    candidate.get("signature") == signature
                    and candidate.get("code_sha256") == code_signature()
                    and candidate.get("status") == "tuned"
                    and candidate.get("feature_scaling") == FEATURE_SCALING
                    and candidate.get("split_id") == split["split_id"]
                    and set(candidate.get("best_params", {}))
                    == {key.removeprefix("model__") for key in grid}
                ):
                    tuned = candidate
            except (OSError, ValueError, TypeError, AttributeError):
                tuned = None

        if tuned is None:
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
                "feature_scaling": FEATURE_SCALING,
                "signature": signature,
                "code_sha256": code_signature(),
                "split_id": split["split_id"],
                "repeat": repeat,
                "fold": fold,
                "outer_seed": split["outer_seed"],
                "inner_seed": split["inner_seed"],
                "best_params": params,
                "inner_auc": float(search.best_score_),
            }
            write_json(tuned, tuned_path)
            del search
            gc.collect()
            enforce_cache_limit(CACHE_DIR)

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
                "FeatureScaling": FEATURE_SCALING,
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
        print(
            f"{experiment}: {split['split_id']} saved; "
            f"inner AUC={tuned['inner_auc']:.4f}; threshold={threshold:.6f}"
        )

    validated = all(
        validate_fold_checkpoint(
            prediction_dir / f"{split['split_id']}.csv",
            signature, experiment, split, y, sample_ids, sample_order,
        )
        for split in splits
    )
    if not validated:
        raise RuntimeError(f"Fold prediction validation failed: {experiment}")
    write_json(
        {
            "status": "complete",
            "feature_scaling": FEATURE_SCALING,
            "signature": signature,
            "code_sha256": code_signature(),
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
    print("Feature scaling=none; numeric features remain raw; fixed-schema one-hot encoding is retained")
    print(f"Project output/cache directory: {OUTPUT_DIR}")
    print(
        "CatBoost train directory: "
        f"{OUTPUT_DIR / 'catboost_info'} (file logging disabled during parallel CV)"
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
        f"cache={'on' if CACHE_ENABLED else 'off'} (max {CACHE_MAX_GIB:.2f} GiB); "
        f"no-undersampling run={'on' if INCLUDE_NO_UNDERSAMPLING else 'off'}"
    )
    print(f"Primary features ({len(features)}; no selection): {features}")
    print("Classifier candidate counts:")
    for model_name, grid in grids.items():
        print(f"  {model_name}: {len(list(ParameterGrid(grid)))}")
    print("  Age-only Logistic Regression: 10")
    print(f"Experiments scheduled: {len(models) * len(variants) + 1}")

    for variant in variants:
        for model_name, model in models.items():
            experiment = f"{model_name} | {variant}"
            expected_experiments.append(experiment)
            runs.append(
                run_classifier(
                    model_name, model, grids[model_name], features, variant,
                    X, y, sample_ids, sample_order, splits,
                )
            )
        if variant == "undersampling":
            # The age-only comparator uses the same no-scaling pipeline and balancing.
            age_experiment = f"Age-only Logistic Regression | {variant}"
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
    write_csv(predictions, OUTPUT_DIR / "training_predictions.csv")
    params = predictions[
        ["Experiment", "Model", "Sampling", "Repeat", "Fold", "SplitID",
         "OuterSeed", "InnerSeed", "CalibrationSeed", "ThresholdSeed",
         "ThresholdCalibrationSeeds", "Best_Params", "InnerAUC", "Threshold",
         "FeatureScaling"]
    ].drop_duplicates()
    write_csv(params, OUTPUT_DIR / "best_params_per_fold.csv")
    write_json(
        {
            "status": "complete",
            "K": K_FOLDS,
            "repeats": REPEATS,
            "experiments": expected_experiments,
            "sample_count": len(y),
            "features": features,
            "feature_selection": False,
            "cache_enabled": CACHE_ENABLED,
            "cache_max_gib": CACHE_MAX_GIB,
            "cache_bytes_after_run": cache_size_bytes(CACHE_DIR),
            "feature_scaling": FEATURE_SCALING,
            "normalization": "none",
            "Normalization": False,
            "catboost_train_dir": str(OUTPUT_DIR / "catboost_info"),
            "catboost_file_writing": False,
            "code_sha256": code_signature(),
        },
        OUTPUT_DIR / "run_metadata.json",
    )
    print(f"Validated out-of-fold predictions: {OUTPUT_DIR / 'training_predictions.csv'}")
    print(f"Runtime minutes: {(time.perf_counter() - started) / 60:.1f}")


if __name__ == "__main__":
    main()
