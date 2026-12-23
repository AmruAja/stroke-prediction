import os
import pandas as pd
from pathlib import Path



BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
BASE_DIR_PATH = Path(BASE_DIR)
DATA_PATH = BASE_DIR_PATH / "data" / "dataset.csv"



df = pd.read_csv(DATA_PATH)



print("=" * 60)
print("INFORMASI DATASET")
print("=" * 60)

print(f"Lokasi dataset : {DATA_PATH}")
print(f"Jumlah baris   : {df.shape[0]}")
print(f"Jumlah kolom   : {df.shape[1]}")



print("\n" + "=" * 60)
print("5 DATA PERTAMA")
print("=" * 60)

print(df.head())



print("\n" + "=" * 60)
print("NAMA KOLOM")
print("=" * 60)

for i, column in enumerate(df.columns, start=1):
    print(f"{i}. {column}")



print("\n" + "=" * 60)
print("TIPE DATA")
print("=" * 60)

print(df.dtypes)



print("\n" + "=" * 60)
print("MISSING VALUE")
print("=" * 60)

missing = df.isnull().sum()

print(missing)



print("\n" + "=" * 60)
print("DISTRIBUSI TARGET: stroke")
print("=" * 60)

print(df["stroke"].value_counts())



print("\n" + "=" * 60)
print("PERSENTASE TARGET: stroke")
print("=" * 60)

stroke_percentage = df["stroke"].value_counts(normalize=True) * 100

print(stroke_percentage)



print("\n" + "=" * 60)
print("INFO DATASET")
print("=" * 60)

df.info()
