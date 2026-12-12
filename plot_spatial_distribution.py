
import pandas as pd
import matplotlib.pyplot as plt

df = pd.read_csv(
    "dataset/processed/smartlandslide_master.csv"
)

grid = (
    df.groupby(["grid_latitude", "grid_longitude"])
    .size()
    .reset_index(name="event_count")
)

plt.figure(figsize=(12, 8))

scatter = plt.scatter(
    grid["grid_longitude"],
    grid["grid_latitude"],
    s=grid["event_count"] * 8,
    c=grid["event_count"],
    cmap="YlOrRd",
    alpha=0.8,
    edgecolors="black"
)

plt.colorbar(scatter, label="Landslide events")
plt.xlabel("Longitude")
plt.ylabel("Latitude")
plt.title("SmartLandslide - Geographic Hotspot Distribution")
plt.grid(alpha=0.3)
plt.tight_layout()

plt.savefig(
    "dataset/processed/landslide_hotspot_map.png",
    dpi=300
)

plt.show()

print("HOTSPOT MAP GENERATED SUCCESSFULLY!")
print("Total events:", len(df))
print("Unique grid cells:", len(grid))
