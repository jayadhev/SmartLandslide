
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib.collections import PolyCollection
import urllib.request
import json
import os

print("=" * 55)
print("       SMARTLANDSLIDE INDIA HOTSPOT MAPPING")
print("=" * 55)

# 1. Load master dataset
df = pd.read_csv(
    "dataset/processed/smartlandslide_master.csv"
)

print("Total landslide events:", len(df))

# 2. Prepare output directory
os.makedirs("dataset/raw", exist_ok=True)
os.makedirs("dataset/processed", exist_ok=True)

# 3. Download India state boundaries from GitHub
boundary_file = "dataset/raw/india_states.geojson"

url = (
    "https://raw.githubusercontent.com/"
    "sajanraj/india-geojson/master/INDIA_STATES.geojson"
)

if not os.path.exists(boundary_file):

    print("\nDownloading India state boundaries...")

    request = urllib.request.Request(
        url,
        headers={
            "User-Agent": "SmartLandslide-Research/1.0"
        }
    )

    try:
        with urllib.request.urlopen(
            request, timeout=60
        ) as response:

            data = response.read()

        with open(boundary_file, "wb") as f:
            f.write(data)

        print("Boundary download successful!")

    except Exception as e:
        print("\nBOUNDARY DOWNLOAD FAILED:", e)
        print("Please check your internet connection.")
        raise

# 4. Read GeoJSON
print("\nReading geographical boundaries...")

with open(boundary_file, encoding="utf-8") as f:
    geojson = json.load(f)

polygons = []

for feature in geojson["features"]:

    geometry = feature.get("geometry")

    if geometry is None:
        continue

    if geometry["type"] == "Polygon":

        polygons.append(
            geometry["coordinates"][0]
        )

    elif geometry["type"] == "MultiPolygon":

        for polygon in geometry["coordinates"]:

            polygons.append(polygon[0])

print("Boundary polygons:", len(polygons))

# 5. Count landslide events per grid cell
grid = (
    df.groupby(
        ["grid_latitude", "grid_longitude"]
    )
    .size()
    .reset_index(name="event_count")
)

print("Unique grid cells:", len(grid))

# 6. Create geographical map
fig, ax = plt.subplots(figsize=(13, 11))

# Draw India state boundaries
boundary = PolyCollection(
    polygons,
    facecolors="lightgray",
    edgecolors="black",
    linewidths=0.5,
    alpha=0.7,
    zorder=1
)

ax.add_collection(boundary)

# Plot landslide hotspots
scatter = ax.scatter(
    grid["grid_longitude"],
    grid["grid_latitude"],
    s=grid["event_count"] * 9,
    c=grid["event_count"],
    cmap="YlOrRd",
    alpha=0.9,
    edgecolors="black",
    linewidths=0.4,
    zorder=2
)

# Colour legend
cbar = plt.colorbar(scatter, ax=ax)

cbar.set_label(
    "Number of landslide events per grid cell"
)

# Map limits
ax.set_xlim(67, 98)
ax.set_ylim(5, 38)

# Labels
ax.set_xlabel("Longitude (degrees)")
ax.set_ylabel("Latitude (degrees)")

ax.set_title(
    "SmartLandslide - India Landslide Hotspot Map",
    fontsize=15,
    fontweight="bold"
)

ax.grid(alpha=0.3)

ax.set_aspect("equal", adjustable="box")

plt.tight_layout()

# 7. Save map
output_file = (
    "dataset/processed/"
    "india_landslide_hotspot_map.png"
)

plt.savefig(
    output_file,
    dpi=300,
    bbox_inches="tight"
)

print("\nMAP SAVED SUCCESSFULLY!")
print("Output:", output_file)
print("Total events:", len(df))
print("Unique grid cells:", len(grid))

# 8. Display map
plt.show()

print("\nSMARTLANDSLIDE MAPPING COMPLETED!")
