
import pandas as pd
import requests

print("=" * 55)
print(" SMARTLANDSLIDE - ELEVATION DATA TEST")
print("=" * 55)

file_path = "dataset/processed/landslide_weather_all.csv"

df = pd.read_csv(file_path)

# Select 10 events
sample = df.head(10).copy()

locations = [
    {
        "latitude": float(row.latitude),
        "longitude": float(row.longitude)
    }
    for row in sample.itertuples()
]

url = "https://api.open-elevation.com/api/v1/lookup"

payload = {
    "locations": locations,
    "dataset": "srtm-250m"
}

print("\nRequesting elevation data...")

response = requests.post(
    url,
    json=payload,
    timeout=120
)

response.raise_for_status()

results = response.json()["results"]

if len(results) != len(sample):
    raise ValueError("Elevation result count mismatch.")

sample["elevation_m"] = [
    result["elevation"] for result in results
]

print("\nELEVATION RESULTS")
print(
    sample[
        ["event_id", "latitude", "longitude", "elevation_m"]
    ].to_string(index=False)
)

sample.to_csv(
    "dataset/processed/test_elevation_10.csv",
    index=False
)

print("\nSaved: dataset/processed/test_elevation_10.csv")
print("ELEVATION TEST COMPLETED!")
