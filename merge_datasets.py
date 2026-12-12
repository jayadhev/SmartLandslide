
import os
import pandas as pd

# ==========================================
# SMARTLANDSLIDE - MASTER DATASET INTEGRATION
# ==========================================

BASE = "dataset/processed"

WEATHER = f"{BASE}/landslide_weather_all.csv"
ELEVATION = f"{BASE}/landslide_copernicus_all.csv"
SLOPE = f"{BASE}/landslide_slope_all.csv"

OUTPUT = f"{BASE}/smartlandslide_master.csv"

print("=" * 60)
print("SMARTLANDSLIDE MASTER DATASET INTEGRATION")
print("=" * 60)

# Load datasets
weather = pd.read_csv(WEATHER)
elevation = pd.read_csv(ELEVATION)
slope = pd.read_csv(SLOPE)

datasets = {
    "Weather": weather,
    "Elevation": elevation,
    "Slope": slope
}

# ==========================================
# 1. BASIC VALIDATION
# ==========================================

for name, data in datasets.items():

    print(f"\n{name} dataset")
    print("Records:", len(data))
    print("Unique events:", data["event_id"].nunique())
    print("Duplicate IDs:", data["event_id"].duplicated().sum())

    if data["event_id"].isna().any():
        raise ValueError(f"{name}: Missing event IDs")

    if data["event_id"].duplicated().any():
        raise ValueError(f"{name}: Duplicate event IDs")

# ==========================================
# 2. EVENT ID VALIDATION
# ==========================================

weather_ids = set(weather["event_id"])
elevation_ids = set(elevation["event_id"])
slope_ids = set(slope["event_id"])

if not (
    weather_ids == elevation_ids == slope_ids
):
    raise ValueError("Event ID mismatch between datasets")

print("\nEVENT ID VALIDATION: PASSED")

# ==========================================
# 3. COORDINATE VALIDATION
# ==========================================

check = weather[
    ["event_id", "latitude", "longitude"]
].merge(
    elevation[
        ["event_id", "latitude", "longitude"]
    ],
    on="event_id",
    suffixes=("_weather", "_elevation"),
    validate="one_to_one"
)

lat_diff = (
    check["latitude_weather"] -
    check["latitude_elevation"]
).abs()

lon_diff = (
    check["longitude_weather"] -
    check["longitude_elevation"]
).abs()

if lat_diff.max() > 0.000001 or lon_diff.max() > 0.000001:
    raise ValueError("Coordinate mismatch detected")

print("COORDINATE VALIDATION: PASSED")

# ==========================================
# 4. ELEVATION VALIDATION
# ==========================================

elev_check = elevation[
    ["event_id", "elevation_m"]
].merge(
    slope[["event_id", "center_m"]],
    on="event_id",
    validate="one_to_one"
)

elev_diff = (
    elev_check["elevation_m"] -
    elev_check["center_m"]
).abs()

if elev_diff.max() > 0.001:
    raise ValueError("Centre elevation mismatch detected")

print("CENTRE ELEVATION VALIDATION: PASSED")

# ==========================================
# 5. PREPARE TERRAIN FEATURES
# ==========================================

terrain_columns = [
    "event_id",
    "slope_degrees",
    "northwest_m",
    "north_m",
    "northeast_m",
    "west_m",
    "center_m",
    "east_m",
    "southwest_m",
    "south_m",
    "southeast_m",
    "terrain_source",
    "slope_method"
]

terrain = slope[terrain_columns].copy()

# ==========================================
# 6. MERGE THREE DATASETS
# ==========================================

master = weather.merge(
    elevation[
        [
            "event_id",
            "elevation_m",
            "elevation_dataset"
        ]
    ],
    on="event_id",
    how="inner",
    validate="one_to_one"
)

master = master.merge(
    terrain,
    on="event_id",
    how="inner",
    validate="one_to_one"
)

# ==========================================
# 7. FINAL VALIDATION
# ==========================================

print("\n" + "=" * 60)
print("MASTER DATASET VALIDATION")
print("=" * 60)

print("Total records:", len(master))
print("Unique events:", master["event_id"].nunique())
print("Total columns:", len(master.columns))

print("\nMissing values:")
print(master.isnull().sum().to_string())

print("\nDuplicate records:", master["event_id"].duplicated().sum())

if len(master) != len(weather):
    raise ValueError("Master dataset record count mismatch")

if master["event_id"].nunique() != len(master):
    raise ValueError("Duplicate event IDs in master dataset")

if master.isnull().any().any():
    print("\nWARNING: Missing values detected")

# ==========================================
# 8. SAVE MASTER DATASET
# ==========================================

master.to_csv(OUTPUT, index=False)

print("\n" + "=" * 60)
print("MASTER DATASET SAVED")
print("=" * 60)

print("Output:", OUTPUT)
print("Records:", len(master))
print("Features:", len(master.columns))

print("\nSample records:")
print(master.head(5).to_string(index=False))

print("\nSTATUS: MASTER DATASET INTEGRATION COMPLETE!")
