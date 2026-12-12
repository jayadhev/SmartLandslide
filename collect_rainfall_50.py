
import pandas as pd
import requests
import time
import os

print("=" * 60)
print(" SMARTLANDSLIDE - 50 EVENT WEATHER COLLECTION")
print("=" * 60)

input_file = "dataset/processed/india_landslides.csv"
output_file = "dataset/processed/landslide_weather_50.csv"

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

events = df.dropna(
    subset=["event_date", "latitude", "longitude"]
).copy()

events = events[
    (events["event_date"].dt.year >= 1981)
    & events["latitude"].between(-90, 90)
    & events["longitude"].between(-180, 180)
].head(50)

if events.empty:
    raise ValueError("No valid events found.")

url = (
    "https://power.larc.nasa.gov/"
    "api/temporal/daily/point"
)

results = []

session = requests.Session()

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
        f"\nProcessing {index}/{len(events)}"
        f" | Event ID: {event.get('event_id')}"
    )

    success = False

    for attempt in range(1, 4):

        try:
            response = session.get(
                url,
                params=params,
                timeout=90
            )

            response.raise_for_status()

            weather = response.json()[
                "properties"
            ]["parameter"]

            weather_df = pd.DataFrame(weather)

            weather_df.index = pd.to_datetime(
                weather_df.index,
                format="%Y%m%d"
            )

            weather_df = weather_df.apply(
                pd.to_numeric, errors="coerce"
            ).replace(-999, float("nan"))

            rainfall = weather_df["PRECTOTCORR"]

            event_day = weather_df.loc[
                weather_df.index == date.normalize()
            ]

            def event_value(column):
                if event_day.empty:
                    return float("nan")
                return event_day[column].iloc[0]

            results.append({
                "event_id": event.get("event_id"),
                "event_date": date,
                "latitude": lat,
                "longitude": lon,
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

            print("SUCCESS")
            success = True
            break

        except Exception as error:
            print(
                f"Attempt {attempt} failed: {error}"
            )
            time.sleep(3)

    if not success:
        print("Skipping this event after 3 attempts.")

    time.sleep(1)

# Save results
os.makedirs("dataset/processed", exist_ok=True)

result_df = pd.DataFrame(results)

result_df.to_csv(
    output_file,
    index=False
)

print("\n" + "=" * 60)
print("50 EVENT COLLECTION FINISHED")
print("=" * 60)

print("Requested events:", len(events))
print("Successful events:", len(result_df))
print("Failed events:", len(events) - len(result_df))
print("Saved:", output_file)

if not result_df.empty:
    print("\nFirst 10 records:")
    print(result_df.head(10).to_string(index=False))
