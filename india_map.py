
import pandas as pd
import folium
from folium.plugins import HeatMap
import os
import html

print("=" * 55)
print("       SMARTLANDSLIDE INDIA MAP")
print("=" * 55)

# 1. Load the Indian landslide dataset
file_path = "dataset/processed/india_landslides.csv"

if not os.path.exists(file_path):
    raise FileNotFoundError(
        "Indian landslide dataset not found!"
    )

print("\nLoading dataset...")

df = pd.read_csv(file_path)

# 2. Validate latitude and longitude
df["latitude"] = pd.to_numeric(
    df["latitude"], errors="coerce"
)

df["longitude"] = pd.to_numeric(
    df["longitude"], errors="coerce"
)

df = df.dropna(
    subset=["latitude", "longitude"]
).copy()

df = df[
    df["latitude"].between(-90, 90)
    & df["longitude"].between(-180, 180)
].copy()

print("Total Indian landslide records:", len(df))

# 3. Create map
landslide_map = folium.Map(
    location=[22.5, 79.0],
    zoom_start=5,
    tiles=None
)

# 4. Add Esri map background
folium.TileLayer(
    tiles=(
        "https://server.arcgisonline.com/"
        "ArcGIS/rest/services/World_Street_Map/"
        "MapServer/tile/{z}/{y}/{x}"
    ),
    attr="Tiles © Esri",
    name="Esri World Street Map",
    overlay=False,
    control=True
).add_to(landslide_map)

# 5. Add historical landslide markers
print("\nAdding landslide markers...")

for _, row in df.iterrows():

    location = html.escape(
        str(row.get("location_description", "Unknown"))
    )

    event_date = html.escape(
        str(row.get("event_date", "Unknown"))
    )

    trigger = html.escape(
        str(row.get("landslide_trigger", "Unknown"))
    )

    size = html.escape(
        str(row.get("landslide_size", "Unknown"))
    )

    popup_html = f"""
    <div style="width:230px">
        <h4>Historical Landslide</h4>
        <b>Location:</b> {location}<br>
        <b>Date:</b> {event_date}<br>
        <b>Trigger:</b> {trigger}<br>
        <b>Size:</b> {size}<br>
        <b>Latitude:</b> {row['latitude']}<br>
        <b>Longitude:</b> {row['longitude']}
    </div>
    """

    folium.CircleMarker(
        location=[
            row["latitude"],
            row["longitude"]
        ],
        radius=4,
        popup=folium.Popup(
            popup_html,
            max_width=300
        ),
        tooltip="Historical landslide",
        color="red",
        fill=True,
        fill_color="red",
        fill_opacity=0.7
    ).add_to(landslide_map)

# 6. Add landslide heatmap
print("Generating heatmap...")

heat_data = df[
    ["latitude", "longitude"]
].values.tolist()

if heat_data:
    HeatMap(
        heat_data,
        radius=15,
        blur=20,
        min_opacity=0.4,
        name="Landslide Heatmap"
    ).add_to(landslide_map)

# 7. Add layer control
folium.LayerControl(
    collapsed=False
).add_to(landslide_map)

# 8. Adjust map boundaries
if not df.empty:

    landslide_map.fit_bounds([
        [
            df["latitude"].min(),
            df["longitude"].min()
        ],
        [
            df["latitude"].max(),
            df["longitude"].max()
        ]
    ])

# 9. Save map
output_file = "india_landslide_map.html"

landslide_map.save(output_file)

# 10. Display results
print("\n" + "=" * 55)
print("       MAP CREATED SUCCESSFULLY!")
print("=" * 55)

print("Total mapped events:", len(df))
print("Output file:", output_file)

print("\nOpen the map using your browser.")
