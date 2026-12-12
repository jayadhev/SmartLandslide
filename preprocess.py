
import pandas as pd
import os

print("=" * 55)
print("       SMARTLANDSLIDE DATA PREPROCESSING")
print("=" * 55)

# Load NASA dataset
file_path = "dataset/landslides.csv"

if not os.path.exists(file_path):
    raise FileNotFoundError("NASA dataset not found!")

df = pd.read_csv(file_path, low_memory=False)

print("\nOriginal dataset:", df.shape)

# 1. Remove duplicate event IDs
df = df.drop_duplicates(subset="event_id")

# 2. Convert event date
df["event_date"] = pd.to_datetime(
    df["event_date"],
    format="mixed",
    errors="coerce"
)

# 3. Convert coordinates to numeric
df["latitude"] = pd.to_numeric(
    df["latitude"], errors="coerce"
)

df["longitude"] = pd.to_numeric(
    df["longitude"], errors="coerce"
)

# 4. Remove records without valid coordinates
df = df.dropna(subset=["latitude", "longitude"])

df = df[
    df["latitude"].between(-90, 90)
    & df["longitude"].between(-180, 180)
].copy()

# 5. Clean categorical columns
categorical_columns = [
    "country_name",
    "landslide_trigger",
    "landslide_size",
    "landslide_category",
    "landslide_setting"
]

for column in categorical_columns:
    df[column] = (
        df[column]
        .fillna("Unknown")
        .astype(str)
        .str.strip()
    )

# 6. Save cleaned global dataset
os.makedirs("dataset/processed", exist_ok=True)

df.to_csv(
    "dataset/processed/cleaned_landslides.csv",
    index=False
)

# 7. Extract Indian records
india_df = df[
    df["country_name"].str.lower() == "india"
].copy()

india_df.to_csv(
    "dataset/processed/india_landslides.csv",
    index=False
)

# 8. Display analysis
print("\nCLEANED DATASET")
print("Total records:", len(df))
print("Total columns:", len(df.columns))

print("\nINDIAN LANDSLIDE RECORDS")
print("India records:", len(india_df))

print("\nTOP 10 COUNTRIES")
print(df["country_name"].value_counts().head(10))

print("\nLANDSLIDE TRIGGERS")
print(df["landslide_trigger"].value_counts().head(10))

print("\nLANDSLIDE SIZES")
print(df["landslide_size"].value_counts())

print("\nMISSING VALUES")
print(df.isnull().sum())

print("\nSaved files:")
print("1. dataset/processed/cleaned_landslides.csv")
print("2. dataset/processed/india_landslides.csv")

print("\nPREPROCESSING COMPLETED!")
