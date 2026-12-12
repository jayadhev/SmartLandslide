
import pandas as pd
import requests
import time
import os

print("=" * 60)
print(" SMARTLANDSLIDE - MULTIPLE EVENT WEATHER COLLECTION")
print("=" * 60)

input_file = "dataset/processed/india_landslides.csv"
output_file = "dataset/processed/landslide_weather_10.csv"

df = pd.read_csv(input_file)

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

# Select 10 valid events from 1981 onwards
events = df.dropna(
    subset=["event_date", "latitude", "longitude"]
)

events = events[
    events["event_date"].dt.year >= 1981
].head(10)

if events.empty:
    raise ValueError("No suitable events found.")

url = (
    "https://power.larc.nasa.gov/"
    "api/temporal/daily/point"
)

results = []

for index, (_, event) in enumerate(events.iterrows(), 1):

    date = event["event_date"]
    lat = float(event["latitude"])
    lon = float(event["longitude"])

    start_date = date - pd.Timedelta(days=7)

    params = {
        "parameters": "PRECTOTCORR,T2M,RH2M",
        "community": "AG",
        "longitude": lon,
        "latitude": lat,
        "start": start_date.strftime("%Y%m%d"),
        "end": date.strftime("%Y%m%d"),
        "format": "JSON",
        "time-standard": "UTC"
    }

    print(
        f"\nProcessing event {index}/10: "
        f"{date.date()}"
    )

    try:
        response = requests.get(
            url,
            params=params,
            timeout=90
        )

        response.raise_for_status()

        weather = response.json()[
            "properties"
        ]["parameter"]

        weather_df = pd.DataFrame(weather)

        # Convert date index to datetime
        weather_df.index = pd.to_datetime(
            weather_df.index,
            format="%Y%m%d"
        )

        for column in weather_df.columns:
            weather_df[column] = pd.to_numeric(
                weather_df[column],
                errors="coerce"
            )

            weather_df[column] = (
                weather_df[column].replace(-999, float("nan"))
            )

        rainfall = weather_df["PRECTOTCORR"]

        event_day = weather_df.loc[
            weather_df.index == date.normalize()
        ]

        results.append({
            "event_id": event.get("event_id"),
            "event_date": date,
            "latitude": lat,
            "longitude": lon,
            "landslide_trigger": event.get("landslide_trigger"),
            "landslide_size": event.get("landslide_size"),
            "rainfall_8day_total_mm": rainfall.sum(min_count=1),
            "rainfall_8day_max_mm": rainfall.max(),
            "event_day_rainfall_mm": (
                event_day["PRECTOTCORR"].iloc[0]
                if not event_day.empty else float("nan")
            ),
            "event_day_temperature_c": (
                event_day["T2M"].iloc[0]
                if not event_day.empty else float("nan")
            ),
            "event_day_humidity_percent": (
                event_day["RH2M"].iloc[0]
                if not event_day.empty else float("nan")
            )
        })

        print("Successfully collected weather data.")

    except Exception as error:
        print("Failed:", error)

    time.sleep(1)

# Save collected results
os.makedirs("dataset/processed", exist_ok=True)

result_df = pd.DataFrame(results)

result_df.to_csv(output_file, index=False)

print("\n" + "=" * 60)
print("WEATHER COLLECTION COMPLETED")
print("=" * 60)

print("Successful events:", len(result_df))
print("Failed events:", len(events) - len(result_df))
print("Saved file:", output_file)

if not result_df.empty:
    print("\nCollected dataset:")
    print(result_df.to_string(index=False))
