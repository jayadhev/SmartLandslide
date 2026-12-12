
import pandas as pd
import requests
import os

INPUT = "dataset/processed/landslide_weather_all.csv"
OUTPUT = "dataset/processed/test_openmeteo_elevation_10.csv"

df = pd.read_csv(INPUT)
sample = df.head(10).copy()

latitudes = ",".join(
    str(x) for x in sample["latitude"]
)

longitudes = ",".join(
    str(x) for x in sample["longitude"]
)

url = "https://api.open-meteo.com/v1/elevation"

params = {
    "latitude": latitudes,
    "longitude": longitudes
}

print("Requesting Copernicus elevation data...")

response = requests.get(
    url,
    params=params,
    timeout=120
)

response.raise_for_status()

results = response.json()["elevation"]

if len(results) != len(sample):
    raise ValueError("Elevation result count mismatch")

sample["elevation_m"] = results
sample["elevation_dataset"] = "Copernicus GLO-90"

os.makedirs("dataset/processed", exist_ok=True)

sample.to_csv(OUTPUT, index=False)

print("\nOPEN-METEO ELEVATION RESULTS")

print(
    sample[
        ["event_id", "latitude", "longitude", "elevation_m"]
    ].to_string(index=False)
)

print("\nTotal records:", len(sample))
print("Missing elevations:", sample["elevation_m"].isna().sum())

print("\nElevation statistics:")
print(sample["elevation_m"].describe())

print("\nSaved:", OUTPUT)
print("OPEN-METEO TEST COMPLETED!")
