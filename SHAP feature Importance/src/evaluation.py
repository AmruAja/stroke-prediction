import os
import numpy as np
import pandas as pd

from sklearn.metrics import (
    confusion_matrix,
    roc_auc_score
)



BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

PREDICTION_CANDIDATES = [
    os.path.join(BASE_DIR, "model_training", "training_predictions.csv"),
    os.path.join(BASE_DIR, "model_training_baseline_15_features", "training_predictions.csv"),
]

INPUT_FILE = next(
    (path for path in PREDICTION_CANDIDATES if os.path.exists(path)),
    PREDICTION_CANDIDATES[0]
)

if not os.path.exists(INPUT_FILE):
    raise FileNotFoundError(
        "Tidak ada file training_predictions.csv yang ditemukan. "
        f"Cari di: {PREDICTION_CANDIDATES}"
    )

TRAINING_DIR = os.path.dirname(INPUT_FILE)
TRAINING_DIR_NAME = os.path.basename(TRAINING_DIR)

if TRAINING_DIR_NAME == "model_training":
    OUTPUT_DIR = os.path.join(BASE_DIR, "evaluation")
elif TRAINING_DIR_NAME.startswith("model_training"):
    OUTPUT_DIR = os.path.join(
        BASE_DIR,
        "evaluation" + TRAINING_DIR_NAME[len("model_training"):]
    )
else:
    OUTPUT_DIR = os.path.join(BASE_DIR, "evaluation")

OUTPUT_FILE = os.path.join(
    OUTPUT_DIR,
    "evaluation_results.csv"
)



print("=" * 70)
print("EVALUATION - STROKE PREDICTION")
print("=" * 70)

print("\n[1] Membaca hasil prediksi model...")

df = pd.read_csv(INPUT_FILE)

print(f"Jumlah prediksi : {len(df)}")
print(f"Jumlah model    : {df['Model'].nunique()}")

print("\nModel yang dievaluasi:")
for model_name in df["Model"].unique():
    print(f"- {model_name}")



results = []

for model_name, model_predictions in df.groupby("Model", sort=False):
    y_true = model_predictions["Actual"].to_numpy()
    y_pred = model_predictions["Predicted"].to_numpy()
    y_score = model_predictions["Probability"].to_numpy()

    tn, fp, fn, tp = confusion_matrix(
        y_true,
        y_pred,
        labels=[0, 1]
    ).ravel()
    sensitivity = tp / (tp + fn)
    specificity = tn / (tn + fp)

    results.append({
        "Model": model_name,
        "TN": tn,
        "FP": fp,
        "FN": fn,
        "TP": tp,
        "Accuracy": (tp + tn) / len(model_predictions),
        "Sensitivity": sensitivity,
        "Specificity": specificity,
        "G-Mean": np.sqrt(sensitivity * specificity),
        "AUC": roc_auc_score(y_true, y_score),
        "FPR": fp / (fp + tn),
        "FNR": fn / (fn + tp),
    })

evaluation_results = pd.DataFrame(results)

evaluation_results["Rank_Score"] = (
    evaluation_results["G-Mean"].rank(ascending=False, method="min")
    + evaluation_results["FNR"].rank(ascending=True, method="min")
)
evaluation_results = evaluation_results.sort_values(
    ["Rank_Score", "G-Mean"], ascending=[True, False]
).reset_index(drop=True)



print("\n" + "=" * 70)
print("[2] Menyimpan hasil evaluasi...")
print("=" * 70)

os.makedirs(
    OUTPUT_DIR,
    exist_ok=True
)

evaluation_results.to_csv(
    OUTPUT_FILE,
    index=False
)

print("\nFile berhasil disimpan:")
print(OUTPUT_FILE)



print("\n" + "=" * 70)
print("HASIL EVALUASI SELURUH MODEL")
print("=" * 70)

print(
    evaluation_results.to_string(
        index=False,
        float_format=lambda x: f"{x:.4f}"
    )
)



best_model = evaluation_results.iloc[0]

print("\n" + "=" * 70)
print("MODEL TERBAIK DALAM MENDETEKSI STROKE")
print("=" * 70)

print(f"Model       : {best_model['Model']}")
print(f"G-Mean      : {best_model['G-Mean']:.4f}")
print(f"Sensitivity : {best_model['Sensitivity']:.4f}")
print(f"Specificity : {best_model['Specificity']:.4f}")
print(f"AUC         : {best_model['AUC']:.4f}")
print(f"Accuracy    : {best_model['Accuracy']:.4f}")
print(f"FPR         : {best_model['FPR']:.4f}")
print(f"FNR         : {best_model['FNR']:.4f}")

print(
    "\nKesimpulan:"
    f" {best_model['Model']} merupakan model terbaik "
    "berdasarkan peringkat gabungan G-Mean dan FNR."
)



worst_model = evaluation_results.iloc[-1]

print("\n" + "=" * 70)
print("MODEL TERBURUK DALAM MENDETEKSI STROKE")
print("=" * 70)

print(f"Model       : {worst_model['Model']}")
print(f"G-Mean      : {worst_model['G-Mean']:.4f}")
print(f"Sensitivity : {worst_model['Sensitivity']:.4f}")
print(f"Specificity : {worst_model['Specificity']:.4f}")
print(f"AUC         : {worst_model['AUC']:.4f}")
print(f"Accuracy    : {worst_model['Accuracy']:.4f}")
print(f"FPR         : {worst_model['FPR']:.4f}")
print(f"FNR         : {worst_model['FNR']:.4f}")

print(
    "\nKesimpulan:"
    f" {worst_model['Model']} merupakan model dengan "
    "peringkat terburuk berdasarkan gabungan G-Mean dan FNR."
)



print("\n" + "=" * 70)
print("RINGKASAN AKHIR")
print("=" * 70)

print(
    f"Model terbaik  : {best_model['Model']} "
    f"(G-Mean = {best_model['G-Mean']:.4f})"
)

print(
    f"Model terburuk : {worst_model['Model']} "
    f"(G-Mean = {worst_model['G-Mean']:.4f})"
)

print(
    "\nPenentuan model terbaik dan terburuk "
    "didasarkan pada peringkat gabungan G-Mean dan FNR."
)

print("\n" + "=" * 70)
print("EVALUATION SELESAI")
print("=" * 70)
