import os
import subprocess
import sys
from pathlib import Path


BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
BASE_DIR_PATH = Path(BASE_DIR)
SRC_DIR = BASE_DIR_PATH / "src"

PIPELINE = [
    ("PREPROCESSING", "preprocessing.py"),
    ("EDA", "eda.py"),
    ("NORMALIZATION", "normalization.py"),
    ("FEATURE SELECTION - INFORMATION GAIN", "selection.py"),
    ("MODEL TRAINING", "model_training.py"),
    ("EVALUATION", "evaluation.py"),
    ("SHAP ANALYSIS", "shap_analysis.py"),
    ("VISUALIZATION", "visualization.py"),
]

print("=" * 70)
print("STROKE PREDICTION")
print("FULL PIPELINE")
print("=" * 70)

print(f"Project directory : {BASE_DIR}")
print(f"Python            : {sys.executable}")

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
    " -> Normalisasi"
    " -> Seleksi Fitur Information Gain"
    " -> Model Training"
    " -> Evaluation"
    " -> SHAP"
    " -> Visualization"
)

print("\nOutput utama:")

print(
    "1. eda/analisis eksplorasi data"
)

print(
    "2. preprocessing/preprocessed_data.csv"
)

print(
    "3. normalization/normalized_data.csv"
)

print(
    "4. feature_selection/selected_features.csv"
)

print(
    "5. feature_selection/selected_data.csv"
)

print(
    "6. model_training/training_predictions.csv"
)

print(
    "7. evaluation/evaluation_results.csv"
)

print(
    "8. visualization/*.png"
)

print("\nProgram selesai.")
