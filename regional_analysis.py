
import pandas as pd

print("=" * 60)
print(" SMARTLANDSLIDE - REGIONAL DATA VERIFICATION")
print("=" * 60)

df = pd.read_csv(
    "dataset/processed/smartlandslide_master.csv"
)

def classify_region(row):

    lat = row["latitude"]
    lon = row["longitude"]

    if lat >= 21 and lon >= 88:
        return "Northeastern Region"

    elif lat >= 27 and lon < 88:
        return "Himalayan Region"

    elif 8 <= lat <= 21 and 72 <= lon <= 78:
        return "Western Ghats Region"

    elif 8 <= lat <= 22 and 78 <= lon <= 86:
        return "Eastern Ghats Region"

    else:
        return "Other Regions"


df["geographical_region"] = df.apply(
    classify_region,
    axis=1
)

# Correct unique grid-cell calculation
summary = df.groupby("geographical_region").agg(
    event_count=("event_id", "count"),
    min_latitude=("latitude", "min"),
    max_latitude=("latitude", "max"),
    min_longitude=("longitude", "min"),
    max_longitude=("longitude", "max")
)

# Count unique latitude-longitude grid pairs
grid_counts = (
    df.drop_duplicates(
        ["geographical_region",
         "grid_latitude",
         "grid_longitude"]
    )
    .groupby("geographical_region")
    .size()
)

summary["unique_grid_cells"] = grid_counts

summary["percentage"] = (
    summary["event_count"] / len(df) * 100
).round(2)

print("\nVERIFIED REGIONAL SUMMARY")
print(summary.to_string())

# Regional trigger distribution
print("\nTRIGGERS BY REGION")
print(
    pd.crosstab(
        df["geographical_region"],
        df["landslide_trigger"]
    ).to_string()
)

# Save verified diagnostic dataset
df.to_csv(
    "dataset/processed/smartlandslide_regional.csv",
    index=False
)

summary.to_csv(
    "dataset/processed/regional_summary.csv"
)

print("\nFiles saved successfully!")
print("REGIONAL VERIFICATION COMPLETED!")
