from pathlib import Path

import numpy as np
import pandas as pd
import shap
from catboost import CatBoostClassifier
from imblearn.under_sampling import RandomUnderSampler


RANDOM_STATE = 42
CUMULATIVE_IMPORTANCE_THRESHOLD = 0.95
CATBOOST_ITERATIONS = 500

PROJECT_DIR = Path(__file__).resolve().parent.parent
INPUT_FILE = PROJECT_DIR / "normalization" / "normalized_data.csv"
OUTPUT_DIR = PROJECT_DIR / "feature_selection"
RESULTS_FILE = OUTPUT_DIR / "feature_selection_results.csv"
SELECTED_FEATURES_FILE = OUTPUT_DIR / "selected_features.csv"
SELECTED_DATA_FILE = OUTPUT_DIR / "selected_data.csv"
TARGET_COLUMN = "stroke"


def select_features(X: pd.DataFrame, y: pd.Series) -> pd.DataFrame:
    """Rank features by mean absolute SHAP and keep 95% cumulative importance."""
    if X.empty or X.shape[1] == 0:
        raise ValueError("Tidak ada fitur untuk seleksi SHAP.")
    if X.columns.has_duplicates:
        raise ValueError("Nama kolom fitur harus unik.")
    if not X.select_dtypes(include="number").columns.equals(X.columns):
        raise ValueError("Semua fitur harus numerik sebelum seleksi SHAP.")
    if X.isna().any().any() or y.isna().any():
        raise ValueError("Data fitur dan target tidak boleh mengandung missing value.")
    if y.nunique() != 2:
        raise ValueError("Seleksi SHAP ini memerlukan target biner dengan dua kelas.")
    if not np.isfinite(X.to_numpy(dtype=float)).all():
        raise ValueError("Data fitur tidak boleh mengandung nilai tak hingga.")

    X_balanced, y_balanced = RandomUnderSampler(
        random_state=RANDOM_STATE,
    ).fit_resample(X, y)
    model = CatBoostClassifier(
        iterations=CATBOOST_ITERATIONS,
        depth=6,
        learning_rate=0.05,
        random_seed=RANDOM_STATE,
        thread_count=1,
        verbose=False,
        allow_writing_files=False,
    )
    model.fit(X_balanced, y_balanced)

    raw_shap_values = shap.TreeExplainer(model).shap_values(X)
    if isinstance(raw_shap_values, list):
        raw_shap_values = raw_shap_values[-1]
    elif hasattr(raw_shap_values, "values"):
        raw_shap_values = raw_shap_values.values

    shap_values = np.asarray(raw_shap_values)
    if shap_values.ndim == 3:
        if shap_values.shape == (len(X), X.shape[1], 2):
            shap_values = shap_values[:, :, 1]
        elif shap_values.shape == (2, len(X), X.shape[1]):
            shap_values = shap_values[1]
    if shap_values.shape != (len(X), X.shape[1]):
        raise ValueError(
            "Bentuk nilai SHAP tidak sesuai: "
            f"{shap_values.shape}; diharapkan {(len(X), X.shape[1])}."
        )

    results = pd.DataFrame(
        {
            "feature": X.columns,
            "mean_abs_shap": np.abs(shap_values).mean(axis=0),
        }
    ).sort_values("mean_abs_shap", ascending=False, kind="stable")
    total_importance = results["mean_abs_shap"].sum()
    if not np.isfinite(total_importance) or total_importance <= 0:
        raise ValueError("Nilai SHAP tidak menunjukkan fitur yang informatif.")

    results["rank"] = np.arange(1, len(results) + 1)
    results["importance_share"] = results["mean_abs_shap"] / total_importance
    results["cumulative_importance"] = results["importance_share"].cumsum()
    cutoff_rank = int(
        results.loc[
            results["cumulative_importance"] >= CUMULATIVE_IMPORTANCE_THRESHOLD,
            "rank",
        ].iloc[0]
    )
    results["selected"] = results["rank"] <= cutoff_rank
    return results


def main() -> None:
    """Load normalized data, select features, and save reproducible outputs."""
    if not INPUT_FILE.exists():
        raise FileNotFoundError(
            f"Data normalisasi tidak ditemukan: {INPUT_FILE}. "
            "Jalankan preprocessing.py dan normalization.py terlebih dahulu."
        )

    data = pd.read_csv(INPUT_FILE)
    if TARGET_COLUMN not in data.columns:
        raise ValueError(f"Kolom target {TARGET_COLUMN!r} tidak ditemukan.")

    X = data.drop(columns=[TARGET_COLUMN])
    y = data[TARGET_COLUMN]
    results = select_features(X, y)
    selected_features = results.loc[results["selected"], "feature"].tolist()

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    results.to_csv(RESULTS_FILE, index=False)
    pd.DataFrame({"feature": selected_features}).to_csv(
        SELECTED_FEATURES_FILE,
        index=False,
    )
    selected_data = X.loc[:, selected_features].copy()
    selected_data[TARGET_COLUMN] = y.to_numpy()
    selected_data.to_csv(SELECTED_DATA_FILE, index=False)

    print("=" * 70)
    print("SELEKSI FITUR SHAP FEATURE IMPORTANCE")
    print("=" * 70)
    print(f"Jumlah fitur awal   : {len(X.columns)}")
    print(f"Jumlah fitur terpilih: {len(selected_features)}")
    print(
        "Ambang kumulatif    : "
        f"{CUMULATIVE_IMPORTANCE_THRESHOLD:.0%} MeanAbsSHAP"
    )
    print("Fitur terpilih (daftar tetap untuk semua outer fold):")
    for feature in selected_features:
        print(f"  - {feature}")
    print(f"\nRincian seleksi disimpan: {RESULTS_FILE}")
    print(f"Daftar fitur disimpan  : {SELECTED_FEATURES_FILE}")
    print(f"Dataset untuk training: {SELECTED_DATA_FILE}")
    print(
        "Catatan: CatBoost dilatih pada data yang diseimbangkan dengan "
        "undersampling. Seleksi dilakukan sekali pada seluruh data, sehingga "
        "skor outer-CV bukan estimasi bebas kebocoran seleksi."
    )


if __name__ == "__main__":
    main()
