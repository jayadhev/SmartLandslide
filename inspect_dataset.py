
import pandas as pd
import os

print("=" * 55)
print("       SMARTLANDSLIDE - DATASET ANALYSIS")
print("=" * 55)

# Locate dataset
file_path = "dataset/landslides.csv"

if not os.path.exists(file_path):
    file_path = "landslides.csv"

if not os.path.exists(file_path):
    print("ERROR: landslides.csv not found!")
    print("Place it inside the dataset folder.")
    raise SystemExit

# Load dataset
print("\nLoading NASA Landslide Dataset...")

df = pd.read_csv(file_path, low_memory=False)

# Dataset information
print("\n1. DATASET DIMENSIONS")
print("Total Records:", df.shape[0])
print("Total Columns:", df.shape[1])

print("\n2. COLUMN NAMES")
for column in df.columns:
    print("-", column)

print("\n3. FIRST FIVE RECORDS")
print(df.head().to_string())

print("\n4. DATA TYPES")
print(df.dtypes)

print("\n5. MISSING VALUES")
print(df.isnull().sum())

print("\n6. DATASET SUMMARY")
print(df.describe(include="all").to_string())

print("\n" + "=" * 55)
print("       DATASET ANALYSIS COMPLETED")
print("=" * 55)
