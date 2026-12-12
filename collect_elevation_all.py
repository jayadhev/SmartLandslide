
import pandas as pd
import requests
import os
import time

INPUT = "dataset/processed/landslide_weather_all.csv"
OUTPUT = "dataset/processed/landslide_elevation_all.csv"

URL = "https://api.open-elevation.com/api/v1/lookup"

BATCH_SIZE = 25
MAX_RETRIES = 3

print("=" * 55)
print("SMARTLANDSLIDE FULL ELEVATION COLLECTION")
print("=" * 55)

df = pd.read_csv(INPUT)

# Resume previously collected elevations
existing = {}

if os.path.exists(OUTPUT):
    old = pd.read_csv(OUTPUT)

    if "elevation_m" in old.columns:
        for _, row in old.iterrows():
            if pd.notna(row["elevation_m"]):
                existing[str(row["event_id"])] = (
                    float(row["elevation_m"]),
                    row.get("elevation_dataset", "")
                )

df["event_key"] = df["event_id"].astype(str)

df["elevation_m"] = df["event_key"].map(
    lambda x: existing.get(x, (None, ""))[0]
)

df["elevation_dataset"] = df["event_key"].map(
    lambda x: existing.get(x, (None, ""))[1]
)

pending = df.index[df["elevation_m"].isna()].tolist()

print("Total events:", len(df))
print("Already collected:", len(df) - len(pending))
print("Remaining:", len(pending))

session = requests.Session()

for start in range(0, len(pending), BATCH_SIZE):

    indices = pending[start:start + BATCH_SIZE]

    locations = [
        {
            "latitude": float(df.loc[i, "latitude"]),
            "longitude": float(df.loc[i, "longitude"])
        }
        for i in indices
    ]

    payload = {
        "locations": locations,
        "dataset": "srtm-250m"
    }

    success = False

    print(
        f"\nBatch {start // BATCH_SIZE + 1}"
        f" | Records: {len(indices)}"
    )

    for attempt in range(1, MAX_RETRIES + 1):

        try:
            response = session.post(
                URL,
                json=payload,
                timeout=120
            )

            response.raise_for_status()

            results = response.json()["results"]

            if len(results) != len(indices):
                raise ValueError("Result count mismatch")

            elevations = [
                result["elevation"] for result in results
            ]

            if any(value is None for value in elevations):
                raise ValueError("Missing elevation result")

            datasets = [
                result.get("dataset", "")
                for result in results
            ]

            df.loc[indices, "elevation_m"] = elevations
            df.loc[indices, "elevation_dataset"] = datasets

            success = True

            print("SUCCESS:", len(indices), "elevations")

            break

        except Exception as e:
            print(
                f"Attempt {attempt}/{MAX_RETRIES} failed:",
                str(e)
            )

            time.sleep(3 * attempt)

    # Save progress after each batch
    df.drop(columns=["event_key"]).to_csv(
        OUTPUT,
        index=False
    )

    if not success:
        print("Batch skipped. It can be retried later.")

    time.sleep(1.5)

session.close()

print("\n" + "=" * 55)
print("ELEVATION COLLECTION SUMMARY")
print("=" * 55)

print("Total events:", len(df))
print("Successful elevations:", df["elevation_m"].notna().sum())
print("Missing elevations:", df["elevation_m"].isna().sum())

print("\nElevation statistics:")
print(df["elevation_m"].describe())

print("\nSaved:", OUTPUT)
print("\nCOLLECTION FINISHED!")
