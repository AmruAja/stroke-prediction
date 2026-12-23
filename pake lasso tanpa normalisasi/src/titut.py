import os
import subprocess
import sys
from pathlib import Path

from cv_config import K_FOLDS


BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
BASE_DIR_PATH = Path(BASE_DIR)
SRC_DIR = BASE_DIR_PATH / "src"

PIPELINE = [
    ("PREPROCESSING", "preprocessing.py"),
    ("EDA", "eda.py"),
    ("MODEL TRAINING", "model_training.py"),
    ("EVALUATION", "evaluation.py"),
    ("VISUALIZATION", "visualization.py"),
]

print("=" * 70)
print("STROKE PREDICTION")
print("FULL PIPELINE")
print("=" * 70)

print(f"Project directory : {BASE_DIR}")
print(f"Python            : {sys.executable}")
print(f"Outer/inner CV K  : {K_FOLDS}")
print(
    f"No-normalization output : model_training/no_normalization/K_{K_FOLDS}, "
    f"evaluation/no_normalization/K_{K_FOLDS}, "
    f"visualization/no_normalization/K_{K_FOLDS}"
)

print("\nUrutan proses:")

for i, (name, script) in enumerate(PIPELINE, start=1):
    print(f"{i}. {name:<30} -> {script}")



for number, (step_name, script_name) in enumerate(
    PIPELINE,
    start=1
):

    print("\n")
    print("=" * 70)
    print(
        f"TAHAP {number}/{len(PIPELINE)} : "
        f"{step_name}"
    )
    print("=" * 70)

    script_path = SRC_DIR / script_name

    print(f"Script : {script_path}")

    if not script_path.exists():

        print("\nERROR!")
        print(
            f"File tidak ditemukan:\n"
            f"{script_path}"
        )

        print("\nPipeline dihentikan.")

        sys.exit(1)

    try:

        result = subprocess.run(
            [
                sys.executable,
                str(script_path)
            ],
            cwd=BASE_DIR
        )

    except Exception as error:

        print("\nERROR saat menjalankan proses:")
        print(error)

        print("\nPipeline dihentikan.")

        sys.exit(1)

    if result.returncode != 0:

        print("\n")
        print("=" * 70)
        print(f"TAHAP {step_name} GAGAL")
        print("=" * 70)

        print(
            f"Exit code : {result.returncode}"
        )

        print(
            "\nPerbaiki error pada tahap ini "
            "sebelum melanjutkan."
        )

        sys.exit(result.returncode)

    print("\n")
    print("-" * 70)
    print(f"TAHAP {step_name} BERHASIL")
    print("-" * 70)



print("\n")
print("=" * 70)
print("SELURUH PIPELINE SELESAI")
print("=" * 70)

print("\nAlur penelitian:")

print(
    "Preprocessing"
    " -> EDA"
    f" -> Model Training (nested repeated CV: K={K_FOLDS}; Normalization=False; LASSO inside folds)"
    " -> Evaluation"
    " -> Visualization"
)

print(
    "Catatan: evaluasi nested-CV memakai preprocessed_data.csv; "
    "LASSO, kalibrasi, dan operating threshold memakai data training fold tanpa normalisasi; "
    "pembanding age-only dan sensitivitas cutoff dilaporkan terpisah. SHAP dijalankan terpisah."
)

print("\nOutput utama:")

print(
    "1. eda/no_normalization/analisis eksplorasi data"
)

print(
    "2. preprocessing/no_normalization/preprocessed_data.csv + preprocessing_metadata.json"
)

print(
    "3. preprocessing/no_normalization/preprocessing_audit.csv"
)

print(
    f"4. model_training/no_normalization/K_{K_FOLDS}/training_predictions.csv (OOF per model/repeat/fold)"
)

print(
    f"5. model_training/no_normalization/K_{K_FOLDS}/feature diagnostics and checkpoints/cache"
)

print(
    f"6. evaluation/no_normalization/K_{K_FOLDS}/evaluation_results.csv, paired_comparisons.csv, nested_model_selection_results.csv, repeat_metrics.csv, repeated_oof_metrics.csv"
)

print(
    f"7. evaluation/no_normalization/K_{K_FOLDS}/lasso_threshold_sensitivity_performance.csv, data_leakage_audit.csv"
)

print(
    f"8. visualization/no_normalization/K_{K_FOLDS}/* (ROC, Precision-Recall, calibration, metrik dan confusion matrix)"
)

print("SHAP terpisah: jalankan src/shap_analysis.py setelah training dan evaluasi selesai.")

print("\nProgram selesai.")
