
import pandas as pd
import requests
import os

print("=" * 55)
print(" SMARTLANDSLIDE - NASA RAINFALL DATA TEST")
print("=" * 55)

# Load Indian landslide records
file_path = "dataset/processed/india_landslides.csv"

df = pd.read_csv(file_path)

# Parse dates and coordinates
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

# Select one valid historical event
valid = df.dropna(
    subset=["event_date", "latitude", "longitude"]
)

valid = valid[
    valid["event_date"].dt.year >= 1981
]

if valid.empty:
    raise ValueError("No valid event found after 1981.")

event = valid.iloc[0]

event_date = event["event_date"]
latitude = float(event["latitude"])
longitude = float(event["longitude"])

# Collect rainfall for 7 days before and including event date
start_date = event_date - pd.Timedelta(days=7)

start = start_date.strftime("%Y%m%d")
end = event_date.strftime("%Y%m%d")

print("\nSelected landslide event:")
print("Date:", event_date.date())
print("Latitude:", latitude)
print("Longitude:", longitude)

# NASA POWER Daily API
url = (
    "https://power.larc.nasa.gov/"
    "api/temporal/daily/point"
)

params = {
    "parameters": "PRECTOTCORR,T2M,RH2M",
    "community": "AG",
    "longitude": longitude,
    "latitude": latitude,
    "start": start,
    "end": end,
    "format": "JSON",
    "time-standard": "UTC"
}

print("\nConnecting to NASA POWER...")

response = requests.get(
    url,
    params=params,
    timeout=90
)

response.raise_for_status()

data = response.json()

# Extract weather measurements
weather = data["properties"]["parameter"]

weather_df = pd.DataFrame(weather)

weather_df.index.name = "date"
weather_df = weather_df.reset_index()

weather_df["date"] = pd.to_datetime(
    weather_df["date"],
    format="%Y%m%d"
)

# Replace NASA missing-data values
weather_df = weather_df.replace(-999, pd.NA)

print("\nRAINFALL AND WEATHER DATA")
print(weather_df.to_string(index=False))

# Save test data
os.makedirs("dataset/processed", exist_ok=True)

output = "dataset/processed/test_rainfall_data.csv"

weather_df.to_csv(output, index=False)

print("\nData saved successfully!")
print("File:", output)

print("\nNASA POWER DATA COLLECTION COMPLETED!")
