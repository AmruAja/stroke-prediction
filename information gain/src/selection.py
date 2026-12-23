from pathlib import Path

import pandas as pd
from sklearn.feature_selection import mutual_info_classif


RANDOM_STATE = 42
N_NEIGHBORS = 3
N_SELECTED_FEATURES = 7

PROJECT_DIR = Path(__file__).resolve().parent.parent
INPUT_FILE = PROJECT_DIR / "normalization" / "normalized_data.csv"
OUTPUT_DIR = PROJECT_DIR / "feature_selection"
RESULTS_FILE = OUTPUT_DIR / "feature_selection_results.csv"
SELECTED_FEATURES_FILE = OUTPUT_DIR / "selected_features.csv"
SELECTED_DATA_FILE = OUTPUT_DIR / "selected_data.csv"
TARGET_COLUMN = "stroke"


def select_features(X: pd.DataFrame, y: pd.Series) -> tuple[pd.DataFrame, float]:
    """Rank features by mutual information and select the top-ranked features."""
    if X.empty or X.shape[1] == 0:
        raise ValueError("Tidak ada fitur untuk seleksi information gain.")
    if X.columns.has_duplicates:
        raise ValueError("Nama kolom fitur harus unik.")
    if not X.select_dtypes(include="number").columns.equals(X.columns):
        raise ValueError("Semua fitur harus numerik sebelum seleksi information gain.")
    if X.isna().any().any() or y.isna().any():
        raise ValueError("Data fitur dan target tidak boleh mengandung missing value.")
    if y.nunique() != 2:
        raise ValueError(
            "Seleksi information gain ini memerlukan target biner dengan dua kelas."
        )

    # Binary/one-hot columns remain discrete even though normalization stores floats.
    discrete_features = X.nunique(dropna=False).le(2).to_numpy()
    information_gain = mutual_info_classif(
        X,
        y,
        discrete_features=discrete_features,
        n_neighbors=N_NEIGHBORS,
        random_state=RANDOM_STATE,
    )
    n_selected = min(N_SELECTED_FEATURES, X.shape[1])
    top_indices = pd.Series(information_gain).rank(
        method="first",
        ascending=False,
    ).le(n_selected).to_numpy()
    threshold = float(information_gain[top_indices].min())
    selected = top_indices

    results = pd.DataFrame(
        {
            "feature": X.columns,
            "information_gain": information_gain,
            "selected": selected,
        }
    )
    results["rank"] = results["information_gain"].rank(
        method="first",
        ascending=False,
    ).astype(int)
    return results, threshold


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
    results, threshold = select_features(X, y)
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
    print("SELEKSI FITUR INFORMATION GAIN")
    print("=" * 70)
    print(f"Jumlah fitur awal   : {len(X.columns)}")
    print(f"Jumlah fitur terpilih: {len(selected_features)}")
    print(f"Ambang IG (peringkat ke-{len(selected_features)}): {threshold:.6f}")
    print("Fitur terpilih (daftar tetap untuk semua outer fold):")
    for feature in selected_features:
        print(f"  - {feature}")
    print(f"\nRincian seleksi disimpan: {RESULTS_FILE}")
    print(f"Daftar fitur disimpan  : {SELECTED_FEATURES_FILE}")
    print(f"Dataset untuk training: {SELECTED_DATA_FILE}")
    print(
        "Catatan: seleksi sekali pada seluruh data membuat fitur konsisten, "
        "tetapi skor outer-CV bukan estimasi bebas kebocoran seleksi."
    )


if __name__ == "__main__":
    main()
