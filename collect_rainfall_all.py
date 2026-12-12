
import pandas as pd
import requests
import time
import os
import json
import numpy as np

print("=" * 65)
print(" SMARTLANDSLIDE - FULL INDIA WEATHER DATA COLLECTION")
print("=" * 65)

INPUT_FILE = "dataset/processed/india_landslides.csv"
OUTPUT_FILE = "dataset/processed/landslide_weather_all.csv"
CACHE_DIR = "dataset/power_cache"

os.makedirs(CACHE_DIR, exist_ok=True)

# Load dataset
df = pd.read_csv(INPUT_FILE)

df["event_date"] = pd.to_datetime(
    df["event_date"],
    format="mixed",
    errors="coerce"
)

df["latitude"] = pd.to_numeric(
    df["latitude"], errors="coerce"
)

df["longitude"] = pd.to_numeric(
    df["longitude"], errors="coerce"
)

# Keep valid events
events = df.dropna(
    subset=["event_date", "latitude", "longitude"]
).copy()

events = events[
    (events["event_date"].dt.year >= 1981)
    & events["latitude"].between(-90, 90)
    & events["longitude"].between(-180, 180)
].copy()

events = events.drop_duplicates(
    subset=["event_id"]
)

events["event_day"] = events["event_date"].dt.normalize()

# Approximate NASA POWER grid cell (0.5 degree)
events["grid_lat"] = (
    (events["latitude"] * 2).round() / 2
)

events["grid_lon"] = (
    (events["longitude"] * 2).round() / 2
)

groups = events.groupby(["grid_lat", "grid_lon"])

print("\nEligible landslide events:", len(events))
print("Unique approximate grid cells:", len(groups))

url = (
    "https://power.larc.nasa.gov/"
    "api/temporal/daily/point"
)

session = requests.Session()
results = []

# Process one grid cell at a time
for cell_number, ((grid_lat, grid_lon), group) in enumerate(
    groups, 1
):

    cache_name = (
        f"lat_{grid_lat:.1f}_lon_{grid_lon:.1f}.json"
    )

    cache_path = os.path.join(
        CACHE_DIR, cache_name
    )

    start_date = (
        group["event_day"].min()
        - pd.Timedelta(days=7)
    )

    end_date = group["event_day"].max()

    print(
        f"\nCell {cell_number}/{len(groups)}"
        f" | Latitude: {grid_lat}"
        f" | Longitude: {grid_lon}"
        f" | Events: {len(group)}"
    )

    weather_df = None

    # Reuse cached API response if available
    if os.path.exists(cache_path):

        try:
            with open(cache_path, "r") as file:
                data = json.load(file)

            print("Using cached weather data.")

        except Exception:
            print("Cache invalid. Downloading again.")
            os.remove(cache_path)
            data = None

    else:
        data = None

    # Download only if cache is unavailable
    if data is None:

        params = {
            "parameters": "PRECTOTCORR,T2M,RH2M",
            "community": "AG",
            "latitude": float(grid_lat),
            "longitude": float(grid_lon),
            "start": start_date.strftime("%Y%m%d"),
            "end": end_date.strftime("%Y%m%d"),
            "format": "JSON",
            "time-standard": "UTC"
        }

        for attempt in range(1, 4):

            try:
                response = session.get(
                    url,
                    params=params,
                    timeout=120
                )

                response.raise_for_status()

                data = response.json()

                # Check expected response structure
                weather = data["properties"]["parameter"]

                with open(cache_path, "w") as file:
                    json.dump(data, file)

                print("NASA POWER download successful.")
                break

            except Exception as error:

                print(
                    f"Attempt {attempt} failed: {error}"
                )

                data = None
                time.sleep(5)

        time.sleep(2)

    if data is None:
        print("Skipping this grid cell.")
        continue

    # Convert API response into DataFrame
    try:
        weather = data["properties"]["parameter"]

        weather_df = pd.DataFrame(weather)

        weather_df.index = pd.to_datetime(
            weather_df.index,
            format="%Y%m%d"
        )

        weather_df = weather_df.apply(
            pd.to_numeric,
            errors="coerce"
        ).replace(-999, np.nan)

    except Exception as error:
        print("Could not process cell:", error)
        continue

    # Match weather data to each historical event
    for _, event in group.iterrows():

        event_day = event["event_day"]
        window_start = event_day - pd.Timedelta(days=7)

        window = weather_df.loc[
            window_start:event_day
        ]

        event_weather = weather_df.loc[
            weather_df.index == event_day
        ]

        rainfall = window["PRECTOTCORR"]

        def event_value(column):
            if event_weather.empty:
                return np.nan
            return event_weather[column].iloc[0]

        results.append({

            "event_id": event["event_id"],

            "event_date": event["event_date"],

            "latitude": event["latitude"],

            "longitude": event["longitude"],

            "grid_latitude": grid_lat,

            "grid_longitude": grid_lon,

            "landslide_trigger": event.get(
                "landslide_trigger"
            ),

            "landslide_size": event.get(
                "landslide_size"
            ),

            "rainfall_8day_total_mm": rainfall.sum(
                min_count=1
            ),

            "rainfall_8day_max_mm": rainfall.max(),

            "event_day_rainfall_mm": event_value(
                "PRECTOTCORR"
            ),

            "event_day_temperature_c": event_value(
                "T2M"
            ),

            "event_day_humidity_percent": event_value(
                "RH2M"
            )
        })

    # Save progress after every grid cell
    result_df = pd.DataFrame(results)

    result_df.to_csv(
        OUTPUT_FILE,
        index=False
    )

    print(
        "Events collected so far:",
        len(result_df)
    )

# Final report
print("\n" + "=" * 65)
print(" FULL WEATHER COLLECTION COMPLETED")
print("=" * 65)

if os.path.exists(OUTPUT_FILE):

    final_df = pd.read_csv(OUTPUT_FILE)

    print("Eligible events:", len(events))
    print("Collected events:", len(final_df))
    print("Uncollected events:", len(events) - len(final_df))

    print("\nMissing weather values:")
    print(
        final_df[
            [
                "rainfall_8day_total_mm",
                "rainfall_8day_max_mm",
                "event_day_rainfall_mm",
                "event_day_temperature_c",
                "event_day_humidity_percent"
            ]
        ].isnull().sum()
    )

    print("\nSaved:", OUTPUT_FILE)

print("\nPROCESS FINISHED!")
