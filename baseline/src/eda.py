import os
import pandas as pd
import matplotlib.pyplot as plt
from pathlib import Path



BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
BASE_DIR_PATH = Path(BASE_DIR)

INPUT_PATH = BASE_DIR_PATH / "preprocessing" / "preprocessed_data.csv"

EDA_DIR = BASE_DIR_PATH / "eda"
FIGURE_DIR = EDA_DIR / "figures"

EDA_DIR.mkdir(parents=True, exist_ok=True)
FIGURE_DIR.mkdir(parents=True, exist_ok=True)



df = pd.read_csv(INPUT_PATH)
identifier_columns = [
    column for column in ("SampleID", "SampleOrder") if column in df.columns
]
if identifier_columns:
    df = df.drop(columns=identifier_columns)

print("=" * 60)
print("EXPLORATORY DATA ANALYSIS (EDA)")
print("=" * 60)

print(f"Jumlah data  : {df.shape[0]} baris")
print(f"Jumlah fitur : {df.shape[1]} kolom")



print("\n" + "=" * 60)
print("INFORMASI DATASET")
print("=" * 60)

print(df.info())



print("\n" + "=" * 60)
print("STATISTIK DESKRIPTIF")
print("=" * 60)

summary_statistics = df.describe()

print(summary_statistics)

summary_statistics.to_csv(
    EDA_DIR / "summary_statistics.csv"
)



print("\n" + "=" * 60)
print("DISTRIBUSI TARGET")
print("=" * 60)

target_distribution = df["stroke"].value_counts().sort_index()

print(target_distribution)

target_percentage = (
    df["stroke"]
    .value_counts(normalize=True)
    .sort_index()
    .mul(100)
)

print("\nPersentase target:")
print(target_percentage)

target_table = pd.DataFrame({
    "count": target_distribution,
    "percentage": target_percentage
})

target_table.to_csv(
    EDA_DIR / "target_distribution.csv"
)



plt.figure(figsize=(7, 5))

target_distribution.plot(
    kind="bar"
)

plt.title("Distribusi Target Stroke")
plt.xlabel("Stroke")
plt.ylabel("Jumlah Data")
plt.xticks(
    ticks=[0, 1],
    labels=["No Stroke (0)", "Stroke (1)"],
    rotation=0
)

plt.tight_layout()

plt.savefig(
    FIGURE_DIR / "target_distribution.png",
    dpi=300
)

plt.close()



plt.figure(figsize=(8, 5))

plt.hist(
    df["age"],
    bins=30
)

plt.title("Distribusi Usia")
plt.xlabel("Age")
plt.ylabel("Frekuensi")

plt.tight_layout()

plt.savefig(
    FIGURE_DIR / "age_distribution.png",
    dpi=300
)

plt.close()



plt.figure(figsize=(8, 5))

plt.hist(
    df["bmi"],
    bins=30
)

plt.title("Distribusi BMI")
plt.xlabel("BMI")
plt.ylabel("Frekuensi")

plt.tight_layout()

plt.savefig(
    FIGURE_DIR / "bmi_distribution.png",
    dpi=300
)

plt.close()



plt.figure(figsize=(8, 5))

plt.hist(
    df["avg_glucose_level"],
    bins=30
)

plt.title("Distribusi Average Glucose Level")
plt.xlabel("Average Glucose Level")
plt.ylabel("Frekuensi")

plt.tight_layout()

plt.savefig(
    FIGURE_DIR / "glucose_distribution.png",
    dpi=300
)

plt.close()



categorical_columns = [
    column for column in
    ("gender", "ever_married", "work_type", "Residence_type", "smoking_status")
    if column in df.columns
]
categorical_rows = []
for column in categorical_columns:
    grouped = df.groupby([column, "stroke"], dropna=False).size()
    totals = df[column].value_counts(dropna=False)
    for category, count in totals.items():
        for stroke_label in (0, 1):
            class_count = int(grouped.get((category, stroke_label), 0))
            categorical_rows.append({
                "feature": column,
                "category": "<missing>" if pd.isna(category) else str(category),
                "stroke": stroke_label,
                "count": class_count,
                "category_count": int(count),
                "percentage_within_feature": float(count / len(df) * 100),
                "percentage_within_category": float(
                    class_count / count * 100 if count else 0.0
                ),
            })

categorical_table = pd.DataFrame(categorical_rows)

categorical_table.to_csv(
    EDA_DIR / "categorical_distribution.csv",
    index=False
)



correlation_matrix = df.corr(numeric_only=True)

print("\n" + "=" * 60)
print("KORELASI TERHADAP TARGET STROKE")
print("=" * 60)

print(
    correlation_matrix["stroke"]
    .sort_values(ascending=False)
)


correlation_matrix.to_csv(
    EDA_DIR / "correlation_matrix.csv"
)



plt.figure(figsize=(12, 10))

plt.imshow(
    correlation_matrix,
    aspect="auto"
)

plt.colorbar()

plt.xticks(
    range(len(correlation_matrix.columns)),
    correlation_matrix.columns,
    rotation=90
)

plt.yticks(
    range(len(correlation_matrix.columns)),
    correlation_matrix.columns
)

plt.title("Correlation Matrix")

plt.tight_layout()

plt.savefig(
    FIGURE_DIR / "correlation_matrix.png",
    dpi=300
)

plt.close()



print("\n" + "=" * 60)
print("EDA SELESAI")
print("=" * 60)

print(f"Data yang dianalisis : {df.shape[0]} baris")
print(f"Jumlah variabel      : {df.shape[1]} kolom")

print("\nHasil EDA disimpan di:")
print(EDA_DIR)

print("\nVisualisasi disimpan di:")
print(FIGURE_DIR)
