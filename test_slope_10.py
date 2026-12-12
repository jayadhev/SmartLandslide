
import pandas as pd
import requests
import math
import time

INPUT = "dataset/processed/landslide_weather_all.csv"
OUTPUT = "dataset/processed/test_slope_10.csv"

API = "https://api.open-meteo.com/v1/elevation"

df = pd.read_csv(INPUT)
sample = df.head(10).copy()

# Approximate GLO-90 neighbourhood spacing
DISTANCE_M = 90
METERS_PER_DEGREE = 111320

locations = []

for row in sample.itertuples():

    lat = float(row.latitude)
    lon = float(row.longitude)

    dlat = DISTANCE_M / METERS_PER_DEGREE
    dlon = DISTANCE_M / (
        METERS_PER_DEGREE * math.cos(math.radians(lat))
    )

    # North-to-south, west-to-east 3x3 window
    for dy in [1, 0, -1]:
        for dx in [-1, 0, 1]:

            locations.append({
                "latitude": lat + dy * dlat,
                "longitude": lon + dx * dlon
            })

print("Total events:", len(sample))
print("Terrain points:", len(locations))
print("Requesting neighbouring elevations...")

params = {
    "latitude": ",".join(
        str(p["latitude"]) for p in locations
    ),
    "longitude": ",".join(
        str(p["longitude"]) for p in locations
    )
}

results = None

for attempt in range(1, 5):

    try:
        response = requests.get(
            API,
            params=params,
            timeout=120
        )

        response.raise_for_status()

        results = response.json()["elevation"]

        if len(results) != len(locations):
            raise ValueError("Elevation count mismatch")

        if any(
            z is None or not math.isfinite(float(z))
            for z in results
        ):
            raise ValueError("Invalid elevation values")

        break

    except Exception as e:

        print(f"Attempt {attempt} failed:", e)

        if attempt == 4:
            raise

        wait = 20 * (2 ** (attempt - 1))
        print("Waiting", wait, "seconds...")
        time.sleep(wait)

output = []

for i, row in enumerate(sample.itertuples()):

    z = [
        float(v) for v in results[i * 9:(i + 1) * 9]
    ]

    # 3x3 elevation window
    z1, z2, z3 = z[0], z[1], z[2]
    z4, z5, z6 = z[3], z[4], z[5]
    z7, z8, z9 = z[6], z[7], z[8]

    lat = float(row.latitude)

    dx = DISTANCE_M
    dy = DISTANCE_M

    # Horn's 3x3 slope method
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
        "latitude": lat,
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

result_df = pd.DataFrame(output)

result_df.to_csv(OUTPUT, index=False)

print("\nSLOPE TEST RESULTS")

print(
    result_df[
        ["event_id", "elevation_m", "slope_degrees"]
    ].to_string(index=False)
)

print("\nSlope statistics:")
print(result_df["slope_degrees"].describe())

print("\nMissing slopes:",
      result_df["slope_degrees"].isna().sum())

print("\nSaved:", OUTPUT)
print("SLOPE TEST COMPLETED!")
