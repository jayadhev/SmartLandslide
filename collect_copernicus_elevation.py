
import pandas as pd
import requests
import os
import time
import math

INPUT = "dataset/processed/landslide_weather_all.csv"

OUTPUT = "dataset/processed/landslide_copernicus_all.csv"

URL = "https://api.open-meteo.com/v1/elevation"

BATCH_SIZE = 100
MAX_RETRIES = 4

os.makedirs("dataset/processed", exist_ok=True)

df = pd.read_csv(INPUT)

print("=" * 55)
print("SMARTLANDSLIDE COPERNICUS ELEVATION COLLECTION")
print("=" * 55)

# Load previous progress
collected = {}

if os.path.exists(OUTPUT):
    old = pd.read_csv(OUTPUT)

    for _, row in old.iterrows():
        if pd.notna(row["elevation_m"]):
            collected[str(row["event_id"])] = float(
                row["elevation_m"]
            )

print("Total events:", len(df))
print("Already collected:", len(collected))

session = requests.Session()

# Prepare pending records
pending = []

for _, row in df.iterrows():

    event_id = str(row["event_id"])

    if event_id not in collected:
        pending.append(row)

print("Remaining:", len(pending))

failed = False

for start in range(0, len(pending), BATCH_SIZE):

    batch = pending[start:start + BATCH_SIZE]

    latitudes = ",".join(
        str(float(row["latitude"])) for row in batch
    )

    longitudes = ",".join(
        str(float(row["longitude"])) for row in batch
    )

    params = {
        "latitude": latitudes,
        "longitude": longitudes
    }

    print(
        f"\nBatch {start // BATCH_SIZE + 1}"
        f" | Records: {len(batch)}"
    )

    success = False

    for attempt in range(1, MAX_RETRIES + 1):

        try:

            response = session.get(
                URL,
                params=params,
                timeout=120
            )

            response.raise_for_status()

            results = response.json()["elevation"]

            if len(results) != len(batch):
                raise ValueError("Result count mismatch")

            if any(
                value is None or not math.isfinite(float(value))
                for value in results
            ):
                raise ValueError("Invalid elevation values")

            for row, elevation in zip(batch, results):

                event_id = str(row["event_id"])

                collected[event_id] = float(elevation)

            success = True

            print("SUCCESS:", len(results), "elevations")

            break

        except Exception as e:

            wait = 15 * (2 ** (attempt - 1))

            print(
                f"Attempt {attempt}/{MAX_RETRIES} failed:",
                str(e)
            )

            if attempt < MAX_RETRIES:
                print("Waiting", wait, "seconds...")
                time.sleep(wait)

    # Save after every successful batch
    if success:

        output_df = pd.DataFrame([
            {
                "event_id": str(row["event_id"]),
                "latitude": float(row["latitude"]),
                "longitude": float(row["longitude"]),
                "elevation_m": collected[str(row["event_id"])],
                "elevation_dataset": "Copernicus GLO-90"
            }
            for _, row in df.iterrows()
            if str(row["event_id"]) in collected
        ])

        output_df.to_csv(OUTPUT, index=False)

        print("Progress saved:", len(collected))

    else:

        print("Batch failed after all retries.")
        print("Stopping safely. Run again later to resume.")
        failed = True
        break

    time.sleep(5)

session.close()

print("\n" + "=" * 55)
print("COLLECTION SUMMARY")
print("=" * 55)

print("Total events:", len(df))
print("Successful elevations:", len(collected))
print("Remaining:", len(df) - len(collected))

print("Output:", OUTPUT)

if failed:
    print("STATUS: PARTIAL - RESUME LATER")
elif len(collected) == len(df):
    print("STATUS: COMPLETE")
else:
    print("STATUS: INCOMPLETE")
