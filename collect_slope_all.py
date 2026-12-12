	
import pandas as pd
import requests
import math
import time
import os

INPUT = "dataset/processed/landslide_weather_all.csv"
OUTPUT = "dataset/processed/landslide_slope_all.csv"

API = "https://api.open-meteo.com/v1/elevation"

DISTANCE_M = 90
METERS_PER_DEGREE = 111320
BATCH_SIZE = 10
WAIT_BETWEEN_BATCHES = 15

df = pd.read_csv(INPUT)

print("=" * 55)
print("SMARTLANDSLIDE SLOPE COLLECTION")
print("=" * 55)

# Load previously completed records if available
if os.path.exists(OUTPUT):
    saved = pd.read_csv(OUTPUT)
    saved = saved.drop_duplicates(subset=["event_id"], keep="last")
    completed_ids = set(saved["event_id"].astype(str))
    print("Previously completed:", len(completed_ids))
else:
    saved = pd.DataFrame()
    completed_ids = set()

pending = df[
    ~df["event_id"].astype(str).isin(completed_ids)
].copy()

print("Total events:", len(df))
print("Remaining events:", len(pending))

if len(pending) == 0:
    print("\nAll slope records are already collected!")
    raise SystemExit

session = requests.Session()

def get_elevations(locations):

    params = {
        "latitude": ",".join(
            str(p["latitude"]) for p in locations
        ),
        "longitude": ",".join(
            str(p["longitude"]) for p in locations
        )
    }

    for attempt in range(1, 6):

        try:
            response = session.get(
                API,
                params=params,
                timeout=180
            )

            response.raise_for_status()

            elevations = response.json()["elevation"]

            if len(elevations) != len(locations):
                raise ValueError("Elevation count mismatch")

            if any(
                z is None or not math.isfinite(float(z))
                for z in elevations
            ):
                raise ValueError("Invalid elevation values")

            return [float(z) for z in elevations]

        except Exception as e:

            print("Request attempt", attempt, "failed:", e)

            if attempt == 5:
                raise

            wait = 30 * (2 ** (attempt - 1))

            # Respect Retry-After when supplied
            if getattr(e, "response", None) is not None:
                retry_after = e.response.headers.get("Retry-After")
                if retry_after:
                    try:
                        wait = max(wait, int(retry_after))
                    except ValueError:
                        pass

            print("Waiting", wait, "seconds...")
            time.sleep(wait)


for start in range(0, len(pending), BATCH_SIZE):

    batch = pending.iloc[start:start + BATCH_SIZE]

    locations = []

    # Generate 3x3 terrain points for each event
    for row in batch.itertuples():

        lat = float(row.latitude)
        lon = float(row.longitude)

        dlat = DISTANCE_M / METERS_PER_DEGREE
        dlon = DISTANCE_M / (
            METERS_PER_DEGREE * math.cos(math.radians(lat))
        )

        for dy in [1, 0, -1]:
            for dx in [-1, 0, 1]:

                locations.append({
                    "latitude": lat + dy * dlat,
                    "longitude": lon + dx * dlon
                })

    print("\nProcessing events:", len(batch))
    print("Terrain points:", len(locations))

    elevations = get_elevations(locations)

    output = []

    for i, row in enumerate(batch.itertuples()):

        z = elevations[i * 9:(i + 1) * 9]

        z1, z2, z3 = z[0], z[1], z[2]
        z4, z5, z6 = z[3], z[4], z[5]
        z7, z8, z9 = z[6], z[7], z[8]

        dx = DISTANCE_M
        dy = DISTANCE_M

        # Horn's 3x3 slope calculation
        dzdx = (
            (z3 + 2*z6 + z9) -
            (z1 + 2*z4 + z7)
        ) / (8 * dx)

        dzdy = (
            (z7 + 2*z8 + z9) -
            (z1 + 2*z2 + z3)
        ) / (8 * dy)

        slope = math.degrees(
            math.atan(math.sqrt(dzdx**2 + dzdy**2))
        )

        output.append({
            "event_id": row.event_id,
            "latitude": float(row.latitude),
            "longitude": float(row.longitude),
            "elevation_m": z5,
            "slope_degrees": slope,
            "northwest_m": z1,
            "north_m": z2,
            "northeast_m": z3,
            "west_m": z4,
            "center_m": z5,
            "east_m": z6,
            "southwest_m": z7,
            "south_m": z8,
            "southeast_m": z9,
            "terrain_source": "Copernicus GLO-90 via Open-Meteo",
            "slope_method": "Horn 3x3"
        })

    new_data = pd.DataFrame(output)

    if saved.empty:
        saved = new_data
    else:
        saved = pd.concat(
            [saved, new_data],
            ignore_index=True
        )

    saved = saved.drop_duplicates(
        subset=["event_id"],
        keep="last"
    )

    saved.to_csv(OUTPUT, index=False)

    print("Saved records:", len(saved))
    print("Remaining:", len(df) - len(saved))

    if start + BATCH_SIZE < len(pending):
        print("Waiting before next batch...")
        time.sleep(WAIT_BETWEEN_BATCHES)


# Final verification
final_df = pd.read_csv(OUTPUT)

print("\n" + "=" * 55)
print("SLOPE COLLECTION SUMMARY")
print("=" * 55)

print("Total records:", len(final_df))
print("Unique events:", final_df["event_id"].nunique())
print("Missing slopes:", final_df["slope_degrees"].isna().sum())

print("\nSlope statistics:")
print(final_df["slope_degrees"].describe())

print("\nSaved:", OUTPUT)

if (
    len(final_df) == len(df)
    and final_df["event_id"].nunique() == len(df)
    and final_df["slope_degrees"].notna().all()
):
    print("\nSTATUS: SLOPE COLLECTION COMPLETE!")
else:
    print("\nSTATUS: INCOMPLETE - CHECK THE OUTPUT")

session.close()
