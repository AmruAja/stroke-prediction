import os
import pandas as pd
from sklearn.preprocessing import StandardScaler



BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

INPUT_FILE = os.path.join(
    BASE_DIR,
    "preprocessing",
    "preprocessed_data.csv"
)

OUTPUT_DIR = os.path.join(
    BASE_DIR,
    "normalization"
)

OUTPUT_FILE = os.path.join(
    OUTPUT_DIR,
    "normalized_data.csv"
)



print("=" * 60)
print("NORMALIZATION DATASET STROKE")
print("=" * 60)

print("\n[1] Membaca hasil preprocessing...")

df = pd.read_csv(INPUT_FILE)

print(f"Jumlah data   : {df.shape[0]}")
print(f"Jumlah kolom  : {df.shape[1]}")



print("\n[2] Memisahkan fitur dan target...")

if "stroke" not in df.columns:
    raise ValueError("Kolom 'stroke' tidak ditemukan!")

X = df.drop(columns=["stroke"])
y = df["stroke"]

print(f"Jumlah fitur  : {X.shape[1]}")
print(f"Target        : stroke")



print("\n[3] Melakukan StandardScaler...")

scaler = StandardScaler()

X_scaled = scaler.fit_transform(X)

X_scaled = pd.DataFrame(
    X_scaled,
    columns=X.columns,
    index=X.index
)



print("\n[4] Menggabungkan fitur hasil normalisasi dengan target...")

normalized_df = X_scaled.copy()

normalized_df["stroke"] = y.values



print("\n[5] Mengecek hasil normalisasi...")

print("\nContoh data:")
print(normalized_df.head())

print("\nMean fitur:")
print(normalized_df.drop(columns=["stroke"]).mean().round(4))

print("\nStandard deviation fitur:")
print(normalized_df.drop(columns=["stroke"]).std().round(4))



print("\n[6] Menyimpan hasil normalization...")

os.makedirs(OUTPUT_DIR, exist_ok=True)

normalized_df.to_csv(
    OUTPUT_FILE,
    index=False
)

print(f"\nFile berhasil disimpan:")
print(OUTPUT_FILE)



print("\n" + "=" * 60)
print("NORMALIZATION SELESAI")
print("=" * 60)
