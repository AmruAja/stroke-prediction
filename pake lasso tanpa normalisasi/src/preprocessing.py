import json
import os
import pandas as pd



BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

INPUT_FILE = os.path.join(BASE_DIR, "data", "dataset.csv")

NORMALIZATION = False
OUTPUT_DIR = os.path.join(BASE_DIR, "preprocessing", "no_normalization")
OUTPUT_FILE = os.path.join(OUTPUT_DIR, "preprocessed_data.csv")
METADATA_FILE = os.path.join(OUTPUT_DIR, "preprocessing_metadata.json")



print("=" * 60)
print("PREPROCESSING DATASET STROKE")
print("=" * 60)

print("\n[1] Membaca dataset...")

df = pd.read_csv(INPUT_FILE)
initial_rows = len(df)
if "stroke" not in df.columns:
    raise ValueError("Kolom target 'stroke' tidak ditemukan!")


def class_counts(frame):
    counts = frame["stroke"].value_counts()
    return {0: int(counts.get(0, 0)), 1: int(counts.get(1, 0))}


def record_stage(stage, rule, before, after):
    before_counts = class_counts(before)
    after_counts = class_counts(after)
    row_audit.append({
        "Stage": stage,
        "Rule": rule,
        "Rows_Before": len(before),
        "Rows_After": len(after),
        "Rows_Removed": len(before) - len(after),
        "Class0_Before": before_counts[0],
        "Class0_After": after_counts[0],
        "Class0_Removed": before_counts[0] - after_counts[0],
        "Class1_Before": before_counts[1],
        "Class1_After": after_counts[1],
        "Class1_Removed": before_counts[1] - after_counts[1],
    })


row_audit = []
record_stage("raw", "Dataset sumber sebelum preprocessing", df, df)

print(f"Jumlah data awal : {df.shape[0]}")
print(f"Jumlah kolom     : {df.shape[1]}")

print("\nKolom dataset:")
print(df.columns.tolist())



print("\n[2] Menghapus kolom yang tidak diperlukan...")

if "id" in df.columns:
    df = df.drop(columns=["id"])
    print("- Kolom 'id' dihapus")
print("\n[3] Mengecek missing value...")

print(df.isnull().sum())



print("\n[4] Menghapus baris kosong dan outlier...")

stage_before = df.copy()
df = df.dropna()
rows_removed = len(stage_before) - len(df)
record_stage(
    "drop_missing_rows",
    "Menghapus baris yang memiliki minimal satu nilai kosong",
    stage_before,
    df,
)
print(f"- Baris kosong dihapus: {rows_removed}")

stage_before = df.copy()
df = df[df["age"] > 10]
age_removed = len(stage_before) - len(df)
record_stage("age_filter", "Mempertahankan age > 10", stage_before, df)

stage_before = df.copy()
df = df[df["bmi"] <= 60]
bmi_removed = len(stage_before) - len(df)
record_stage("bmi_filter", "Mempertahankan bmi <= 60", stage_before, df)
print(f"- Baris dihapus oleh filter usia: {age_removed}")
print(f"- Baris dihapus oleh filter BMI : {bmi_removed}")



print("\n[5] Melakukan encoding data kategorik...")

categorical_columns = [
    "gender",
    "ever_married",
    "work_type",
    "Residence_type",
    "smoking_status"
]

categorical_columns = [
    col for col in categorical_columns
    if col in df.columns
]

print("Kolom kategorik:")
print(categorical_columns)

df = pd.get_dummies(
    df,
    columns=categorical_columns,
    drop_first=True,
    dtype=int
)



print("\n[6] Mengecek target...")

print("\nDistribusi target:")
print(df["stroke"].value_counts())


print("\nDistribusi target (%):")
print(
    df["stroke"]
    .value_counts(normalize=True)
    .mul(100)
    .round(2)
)



print("\n[7] Mengecek tipe data...")

print(df.dtypes)


bool_columns = df.select_dtypes(include=["bool"]).columns

if len(bool_columns) > 0:
    df[bool_columns] = df[bool_columns].astype(int)
    print(f"\n- {len(bool_columns)} kolom boolean diubah menjadi integer")



print("\n[8] Mengecek data duplikat...")

stage_before = df.copy()
duplicate_count = df.duplicated().sum()

print(f"Jumlah data duplikat: {duplicate_count}")

if duplicate_count > 0:
    df = df.drop_duplicates()
    print("- Data duplikat dihapus")
record_stage(
    "drop_duplicates",
    "Menghapus baris duplikat persis pada seluruh kolom setelah encoding",
    stage_before,
    df,
)



print("\n[9] Kondisi data setelah preprocessing")

print(f"Jumlah baris   : {df.shape[0]}")
print(f"Jumlah kolom   : {df.shape[1]}")

print("\nMissing value:")
print(df.isnull().sum())

print("\n5 data pertama:")
print(df.head())



print("\n[10] Menyimpan hasil preprocessing...")

os.makedirs(OUTPUT_DIR, exist_ok=True)

df.to_csv(OUTPUT_FILE, index=False)

audit_df = pd.DataFrame(row_audit)
audit_df.to_csv(os.path.join(OUTPUT_DIR, "preprocessing_audit.csv"), index=False)
with open(METADATA_FILE, "w", encoding="utf-8") as metadata_file:
    json.dump(
        {
            "Normalization": NORMALIZATION,
            "FeatureScaling": "none",
            "InputFile": os.path.relpath(INPUT_FILE, BASE_DIR),
        },
        metadata_file,
        indent=2,
    )
total_removed = initial_rows - len(df)
print(f"Audit jumlah baris disimpan: {os.path.join(OUTPUT_DIR, 'preprocessing_audit.csv')}")
print(f"Metadata preprocessing disimpan: {METADATA_FILE}")
print(f"Total baris dihapus selama preprocessing: {total_removed} dari {initial_rows}")

print(f"\nFile berhasil disimpan:")
print(OUTPUT_FILE)

print("\n" + "=" * 60)
print("PREPROCESSING SELESAI")
print("=" * 60)
