import os
from pathlib import Path

import folium
import pandas as pd
import plotly.express as px
import streamlit as st
from folium.plugins import HeatMap
from streamlit_folium import st_folium


# ============================================================
# SMARTLANDSLIDE - INTEGRATED RESEARCH DASHBOARD
# ============================================================

st.set_page_config(
    page_title="SmartLandslide | India",
    page_icon="🌍",
    layout="wide",
    initial_sidebar_state="expanded",
)

BASE_DIR = Path(__file__).resolve().parent
PROCESSED_DIR = BASE_DIR / "dataset" / "processed"

st.markdown(
    """
    <style>
    .main-title {
        font-size: 2.25rem;
        font-weight: 800;
        margin-bottom: 0;
    }
    .sub-title {
        color: #64748b;
        font-size: 1rem;
        margin-top: 0.25rem;
    }
    div[data-testid="stMetric"] {
        background: rgba(128, 128, 128, 0.07);
        border: 1px solid rgba(128, 128, 128, 0.15);
        padding: 12px;
        border-radius: 12px;
    }
    </style>
    """,
    unsafe_allow_html=True,
)

# ------------------------------------------------------------
# DATA LOADING
# ------------------------------------------------------------

@st.cache_data(show_spinner=False)
def read_csv_safely(path_string):
    """Read a CSV without changing the source file."""
    path = Path(path_string)
    try:
        return pd.read_csv(path, low_memory=False)
    except UnicodeDecodeError:
        return pd.read_csv(path, encoding="latin-1", low_memory=False)


def find_existing_file(candidates):
    for relative_path in candidates:
        candidate = BASE_DIR / relative_path
        if candidate.exists():
            return candidate
    return None


def normalize_columns(df):
    result = df.copy()
    result.columns = [
        str(column).strip().lower().replace(" ", "_").replace("-", "_")
        for column in result.columns
    ]
    return result


def find_column(df, possible_names):
    """Return the first matching column name, ignoring case and spaces."""
    if df is None or df.empty:
        return None

    normalized = {
        str(column).strip().lower().replace(" ", "_").replace("-", "_"): column
        for column in df.columns
    }

    for name in possible_names:
        key = name.strip().lower().replace(" ", "_").replace("-", "_")
        if key in normalized:
            return normalized[key]
    return None


def numeric_series(df, column):
    if column is None or column not in df.columns:
        return pd.Series(dtype="float64")
    return pd.to_numeric(df[column], errors="coerce")


EVENT_CANDIDATES = [
    "dataset/processed/india_landslides.csv",
    "dataset/processed/landslide_weather_all.csv",
    "dataset/processed/smartlandslide_master.csv",
]

MASTER_CANDIDATES = [
    "dataset/processed/smartlandslide_master.csv",
    "dataset/processed/landslide_weather_all.csv",
    "dataset/processed/india_landslides.csv",
]

event_path = find_existing_file(EVENT_CANDIDATES)
master_path = find_existing_file(MASTER_CANDIDATES)

events = None
master = None
load_messages = []

if event_path:
    try:
        events = normalize_columns(read_csv_safely(str(event_path)))
    except Exception as exc:
        load_messages.append(f"Could not read {event_path.name}: {exc}")

if master_path:
    try:
        master = normalize_columns(read_csv_safely(str(master_path)))
    except Exception as exc:
        load_messages.append(f"Could not read {master_path.name}: {exc}")

# If only one dataset was found, use it for both views.
if events is None and master is not None:
    events = master.copy()

if master is None and events is not None:
    master = events.copy()


# ------------------------------------------------------------
# DATA PREPARATION
# ------------------------------------------------------------

LAT_NAMES = ["latitude", "lat", "y", "event_latitude"]
LON_NAMES = ["longitude", "lon", "long", "lng", "x", "event_longitude"]
DATE_NAMES = ["event_date", "date", "landslide_date", "timestamp"]
TRIGGER_NAMES = ["landslide_trigger", "trigger", "landslide_type", "cause"]
SIZE_NAMES = ["landslide_size", "size", "event_size"]
LOCATION_NAMES = ["location_description", "location", "place", "admin_name"]
RAIN_NAMES = ["rainfall_mm", "rainfall", "precipitation", "precipitation_mm"]
ELEVATION_NAMES = ["elevation_m", "elevation", "elevation_mean", "dem"]
SLOPE_NAMES = ["slope_degrees", "slope", "slope_degree"]
REGION_NAMES = [
    "physiographic_region",
    "major_physiographic_region",
    "region",
    "physiographic_unit",
    "sub_region",
]

if events is not None:
    lat_col = find_column(events, LAT_NAMES)
    lon_col = find_column(events, LON_NAMES)

    if lat_col and lon_col:
        events["_latitude"] = numeric_series(events, lat_col)
        events["_longitude"] = numeric_series(events, lon_col)
        events = events.dropna(subset=["_latitude", "_longitude"]).copy()
        # Keep coordinates within plausible geographic limits.
        events = events[
            events["_latitude"].between(-90, 90)
            & events["_longitude"].between(-180, 180)
        ].copy()
    else:
        events["_latitude"] = pd.NA
        events["_longitude"] = pd.NA

    date_col = find_column(events, DATE_NAMES)
    if date_col:
        events["_event_date"] = pd.to_datetime(
            events[date_col], errors="coerce"
        )
    else:
        events["_event_date"] = pd.NaT

    trigger_col = find_column(events, TRIGGER_NAMES)
    if trigger_col:
        events["_trigger"] = events[trigger_col].fillna("Unknown").astype(str)
    else:
        events["_trigger"] = "Not available"

    size_col = find_column(events, SIZE_NAMES)
    if size_col:
        events["_size"] = events[size_col].fillna("Unknown").astype(str)
    else:
        events["_size"] = "Not available"

    location_col = find_column(events, LOCATION_NAMES)
    if location_col:
        events["_location"] = events[location_col].fillna("Unknown").astype(str)
    else:
        events["_location"] = "Not available"

if master is not None:
    master_lat = find_column(master, LAT_NAMES)
    master_lon = find_column(master, LON_NAMES)
    if master_lat and master_lon:
        master["_latitude"] = numeric_series(master, master_lat)
        master["_longitude"] = numeric_series(master, master_lon)

    master_rain_col = find_column(master, RAIN_NAMES)
    master_elevation_col = find_column(master, ELEVATION_NAMES)
    master_slope_col = find_column(master, SLOPE_NAMES)
    master_region_col = find_column(master, REGION_NAMES)
    master_trigger_col = find_column(master, TRIGGER_NAMES)

    if master_rain_col:
        master["_rainfall"] = numeric_series(master, master_rain_col)
    if master_elevation_col:
        master["_elevation"] = numeric_series(master, master_elevation_col)
    if master_slope_col:
        master["_slope"] = numeric_series(master, master_slope_col)


# ------------------------------------------------------------
# HEADER AND SIDEBAR
# ------------------------------------------------------------

st.markdown('<div class="main-title">🌍 SmartLandslide</div>', unsafe_allow_html=True)
st.markdown(
    '<div class="sub-title">India Landslide Research, Monitoring & Spatial Analytics</div>',
    unsafe_allow_html=True,
)
st.markdown("---")

st.sidebar.title("🌍 SmartLandslide")
st.sidebar.caption("Research dashboard")
st.sidebar.markdown("---")

if event_path:
    st.sidebar.success(f"Event dataset: {event_path.name}")
else:
    st.sidebar.warning("No event CSV found in dataset/processed/.")

if master_path:
    st.sidebar.success(f"Analysis dataset: {master_path.name}")
else:
    st.sidebar.warning("No analysis CSV found in dataset/processed/.")

st.sidebar.markdown("---")
page = st.sidebar.radio(
    "Dashboard sections",
    [
        "Overview",
        "Historical Landslide Map",
        "Weather & Terrain Analytics",
        "Regional Analysis",
        "Dataset Explorer",
        "Experimental Risk Calculator",
    ],
)

for message in load_messages:
    st.sidebar.error(message)


# ------------------------------------------------------------
# COMMON DATA SUMMARY
# ------------------------------------------------------------

event_count = len(events) if events is not None else 0
master_count = len(master) if master is not None else 0

valid_coordinate_count = 0
if events is not None and "_latitude" in events.columns:
    valid_coordinate_count = int(
        events[["_latitude", "_longitude"]].dropna().shape[0]
    )

unique_grid_count = None
if master is not None:
    grid_col = find_column(
        master,
        ["grid_id", "grid_cell", "grid", "cell_id", "grid_code"],
    )
    if grid_col:
        unique_grid_count = int(master[grid_col].nunique(dropna=True))


# ============================================================
# PAGE 1: OVERVIEW
# ============================================================

if page == "Overview":
    st.header("Research Overview")
    st.caption(
        "Summary values are calculated from the CSV files currently available "
        "in dataset/processed/."
    )

    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Historical event records", f"{event_count:,}")
    c2.metric("Analysis dataset rows", f"{master_count:,}")
    c3.metric("Valid mapped coordinates", f"{valid_coordinate_count:,}")
    c4.metric(
        "Unique grid cells",
        f"{unique_grid_count:,}" if unique_grid_count is not None else "Not detected",
    )

    st.markdown("---")
    st.subheader("Project workflow")

    workflow = pd.DataFrame(
        {
            "Stage": [
                "Historical landslide records",
                "India data extraction",
                "Data preprocessing",
                "Weather and terrain enrichment",
                "Slope analysis",
                "Regional verification",
                "Hotspot mapping",
                "Machine-learning susceptibility model",
            ],
            "Dashboard status": [
                "Dataset integration",
                "Completed in research workflow",
                "Completed in research workflow",
                "Collected / under analysis",
                "Test completed; verify full coverage",
                "Analysis completed; GIS validation pending",
                "Map generated",
                "Not yet validated / integrated",
            ],
        }
    )
    st.dataframe(workflow, hide_index=True, use_container_width=True)

    st.markdown("---")
    st.subheader("Available dataset files")

    if PROCESSED_DIR.exists():
        csv_files = sorted(PROCESSED_DIR.glob("*.csv"))
        if csv_files:
            file_table = pd.DataFrame(
                [
                    {
                        "File": file.name,
                        "Size (KB)": round(file.stat().st_size / 1024, 1),
                    }
                    for file in csv_files
                ]
            )
            st.dataframe(file_table, hide_index=True, use_container_width=True)
        else:
            st.info("No CSV files found in dataset/processed/.")
    else:
        st.warning(
            "The folder dataset/processed/ was not found. "
            "Run the dashboard from the SmartLandslide project folder."
        )

    st.info(
        "This dashboard currently presents historical research data and "
        "exploratory analysis. It does not yet issue operational warnings "
        "or validated landslide predictions."
    )


# ============================================================
# PAGE 2: HISTORICAL LANDSLIDE MAP
# ============================================================

elif page == "Historical Landslide Map":
    st.header("🗺️ Historical Landslide Map – India")

    if events is None or events.empty:
        st.error(
            "No usable event dataset was loaded. Check "
            "dataset/processed/india_landslides.csv and the other candidate CSV files."
        )
    elif "_latitude" not in events.columns or events["_latitude"].isna().all():
        st.error(
            "The selected CSV does not contain recognizable latitude and longitude columns."
        )
        st.write("Available columns:", list(events.columns))
    else:
        filtered = events.copy()

        f1, f2, f3 = st.columns(3)

        trigger_values = sorted(filtered["_trigger"].dropna().unique().tolist())
        selected_triggers = f1.multiselect(
            "Landslide trigger",
            trigger_values,
            default=trigger_values,
        )

        size_values = sorted(filtered["_size"].dropna().unique().tolist())
        selected_sizes = f2.multiselect(
            "Landslide size",
            size_values,
            default=size_values,
        )

        date_values = filtered["_event_date"].dropna()
        date_filter_enabled = False
        date_range = None
        if not date_values.empty:
            min_date = date_values.min().date()
            max_date = date_values.max().date()
            date_range = f3.date_input(
                "Event date range",
                value=(min_date, max_date),
                min_value=min_date,
                max_value=max_date,
            )
            date_filter_enabled = True
        else:
            f3.caption("No parseable event dates found.")

        filtered = filtered[
            filtered["_trigger"].isin(selected_triggers)
            & filtered["_size"].isin(selected_sizes)
        ].copy()

        if date_filter_enabled and isinstance(date_range, (tuple, list)) and len(date_range) == 2:
            start_date, end_date = date_range
            filtered = filtered[
                filtered["_event_date"].isna()
                | (
                    filtered["_event_date"].dt.date.between(start_date, end_date)
                )
            ]

        m1, m2 = st.columns(2)
        m1.metric("Events after filters", f"{len(filtered):,}")
        m2.metric("Unique trigger categories", f"{filtered['_trigger'].nunique():,}")

        if filtered.empty:
            st.warning("No events match the selected filters.")
        else:
            map_df = filtered.dropna(subset=["_latitude", "_longitude"]).copy()

            india_map = folium.Map(
                location=[22.5, 79.0],
                zoom_start=5,
                tiles="CartoDB positron",
                control_scale=True,
            )

            marker_layer = folium.FeatureGroup(name="Historical events", show=True)
            # Limit individual markers for browser performance on very large datasets.
            marker_data = map_df
            if len(marker_data) > 2500:
                marker_data = marker_data.sample(2500, random_state=42)
                st.caption(
                    "For map performance, up to 2,500 event markers are displayed. "
                    "The metrics and filters use all matching records."
                )

            for _, row in marker_data.iterrows():
                event_date = (
                    row["_event_date"].strftime("%Y-%m-%d")
                    if pd.notna(row["_event_date"])
                    else "Not available"
                )
                popup_html = (
                    f"<b>Date:</b> {event_date}<br>"
                    f"<b>Trigger:</b> {row['_trigger']}<br>"
                    f"<b>Size:</b> {row['_size']}<br>"
                    f"<b>Location:</b> {row['_location']}"
                )
                folium.CircleMarker(
                    location=[row["_latitude"], row["_longitude"]],
                    radius=4,
                    color="#d62728",
                    fill=True,
                    fill_color="#d62728",
                    fill_opacity=0.7,
                    weight=1,
                    popup=folium.Popup(popup_html, max_width=300),
                ).add_to(marker_layer)

            marker_layer.add_to(india_map)

            heat_layer = folium.FeatureGroup(name="Event density heatmap", show=True)
            HeatMap(
                map_df[["_latitude", "_longitude"]].values.tolist(),
                radius=14,
                blur=18,
                min_opacity=0.35,
            ).add_to(heat_layer)
            heat_layer.add_to(india_map)

            folium.LayerControl(collapsed=False).add_to(india_map)

            st_folium(
                india_map,
                height=620,
                use_container_width=True,
                returned_objects=[],
            )

            st.caption(
                "Historical event locations are not live sensor locations. "
                "The heatmap shows the spatial concentration of records in the selected dataset."
            )


# ============================================================
# PAGE 3: WEATHER & TERRAIN ANALYTICS
# ============================================================

elif page == "Weather & Terrain Analytics":
    st.header("🌧️ Weather & Terrain Analytics")

    if master is None or master.empty:
        st.warning("No analysis dataset is available.")
    else:
        available_charts = []

        for label, column_key, display_name, unit in [
            ("Rainfall", "_rainfall", "Rainfall", "mm"),
            ("Elevation", "_elevation", "Elevation", "m"),
            ("Slope", "_slope", "Slope angle", "degrees"),
        ]:
            if column_key in master.columns:
                values = master[column_key].dropna()
                if not values.empty:
                    available_charts.append((label, column_key, display_name, unit, values))

        if not available_charts:
            st.warning(
                "Rainfall, elevation or slope columns were not recognized in the loaded dataset."
            )
            st.write("Available columns:", list(master.columns))
        else:
            cols = st.columns(min(3, len(available_charts)))
            for index, (label, key, display_name, unit, values) in enumerate(available_charts):
                cols[index].metric(
                    f"Records with {label.lower()}",
                    f"{len(values):,}",
                )
                cols[index].caption(
                    f"Median: {values.median():.2f} {unit}"
                )

            for label, key, display_name, unit, values in available_charts:
                st.markdown("---")
                st.subheader(f"{display_name} distribution")
                chart_df = pd.DataFrame({display_name: values})
                fig = px.histogram(
                    chart_df,
                    x=display_name,
                    nbins=35,
                    title=f"Distribution of {display_name}",
                    template="plotly_white",
                )
                fig.update_layout(
                    xaxis_title=f"{display_name} ({unit})",
                    yaxis_title="Number of records",
                )
                st.plotly_chart(fig, use_container_width=True)

        if "_rainfall" in master.columns and "_slope" in master.columns:
            scatter_df = master[["_rainfall", "_slope"]].dropna()
            if not scatter_df.empty:
                st.markdown("---")
                st.subheader("Rainfall vs slope")
                fig = px.scatter(
                    scatter_df,
                    x="_rainfall",
                    y="_slope",
                    opacity=0.55,
                    title="Rainfall and slope values in the analysis dataset",
                    labels={
                        "_rainfall": "Rainfall (mm)",
                        "_slope": "Slope (degrees)",
                    },
                    template="plotly_white",
                )
                st.plotly_chart(fig, use_container_width=True)
                st.caption(
                    "This is an exploratory relationship plot, not evidence of causation."
                )


# ============================================================
# PAGE 4: REGIONAL ANALYSIS
# ============================================================

elif page == "Regional Analysis":
    st.header("🧭 Regional Analysis")

    if master is None or master.empty:
        st.warning("No analysis dataset is available.")
    else:
        region_col = find_column(master, REGION_NAMES)

        if region_col:
            region_data = master[region_col].fillna("Unknown").astype(str)
            counts = (
                region_data.value_counts()
                .rename_axis("Region")
                .reset_index(name="Records")
            )

            st.metric("Regions represented", f"{region_data.nunique():,}")
            st.plotly_chart(
                px.bar(
                    counts,
                    x="Region",
                    y="Records",
                    title="Records by available regional classification",
                    text="Records",
                    template="plotly_white",
                ),
                use_container_width=True,
            )
            st.dataframe(counts, hide_index=True, use_container_width=True)
        else:
            st.warning(
                "No physiographic-region column was found in the current CSV files."
            )
            st.write(
                "We have not yet joined the BHOOMI physiographic boundary layer "
                "to the landslide coordinates. The map layer is visible on the portal, "
                "but its downloadable GIS data has not yet been verified."
            )

        # Show an existing regional summary if present.
        summary_path = find_existing_file(
            [
                "dataset/processed/regional_summary.csv",
                "dataset/processed/regional_analysis.csv",
                "dataset/processed/india_regional_summary.csv",
            ]
        )
        if summary_path:
            st.markdown("---")
            st.subheader(f"Regional summary: {summary_path.name}")
            try:
                summary_df = normalize_columns(read_csv_safely(str(summary_path)))
                st.dataframe(summary_df, use_container_width=True)
            except Exception as exc:
                st.error(f"Could not read regional summary: {exc}")


# ============================================================
# PAGE 5: DATASET EXPLORER
# ============================================================

elif page == "Dataset Explorer":
    st.header("📂 Dataset Explorer")

    if master is None or master.empty:
        st.warning("No dataset is available to explore.")
    else:
        st.write(f"**Loaded dataset:** `{master_path.name if master_path else 'Available CSV'}`")

        r1, r2, r3 = st.columns(3)
        r1.metric("Rows", f"{master.shape[0]:,}")
        r2.metric("Columns", f"{master.shape[1]:,}")
        r3.metric("Duplicate rows", f"{int(master.duplicated().sum()):,}")

        st.subheader("Column information")
        info_df = pd.DataFrame(
            {
                "Column": master.columns,
                "Data type": [str(master[column].dtype) for column in master.columns],
                "Missing values": [int(master[column].isna().sum()) for column in master.columns],
                "Missing (%)": [
                    round(master[column].isna().mean() * 100, 2)
                    for column in master.columns
                ],
            }
        )
        st.dataframe(info_df, hide_index=True, use_container_width=True)

        st.subheader("Missing-value overview")
        missing_df = info_df.sort_values("Missing (%)", ascending=False)
        missing_df = missing_df[missing_df["Missing values"] > 0]

        if missing_df.empty:
            st.success("No missing values found in this loaded dataset.")
        else:
            fig = px.bar(
                missing_df,
                x="Column",
                y="Missing values",
                title="Missing values by column",
                template="plotly_white",
            )
            st.plotly_chart(fig, use_container_width=True)

        st.subheader("Preview records")
        preview_rows = st.slider("Rows to preview", 5, 100, 20)
        st.dataframe(master.head(preview_rows), use_container_width=True)

        st.download_button(
            "Download currently loaded dataset",
            data=master.to_csv(index=False).encode("utf-8"),
            file_name="smartlandslide_dataset_preview.csv",
            mime="text/csv",
        )


# ============================================================
# PAGE 6: EXPERIMENTAL RISK CALCULATOR
# ============================================================

elif page == "Experimental Risk Calculator":
    st.header("⚠️ Experimental Risk Calculator")
    st.warning(
        "This is an illustrative rule-based demonstration only. "
        "It is not a trained machine-learning model, validated susceptibility "
        "assessment, live monitoring system or public early-warning service."
    )

    st.sidebar.markdown("---")
    st.sidebar.subheader("Scenario inputs")

    rainfall = st.sidebar.slider(
        "Scenario rainfall (mm)",
        min_value=0,
        max_value=300,
        value=80,
    )
    soil_moisture = st.sidebar.slider(
        "Scenario soil moisture (%)",
        min_value=0,
        max_value=100,
        value=60,
    )
    slope_angle = st.sidebar.slider(
        "Scenario slope angle (degrees)",
        min_value=0,
        max_value=90,
        value=35,
    )

    score = (
        (rainfall / 300) * 40
        + (soil_moisture / 100) * 35
        + (slope_angle / 90) * 25
    )

    a, b, c = st.columns(3)
    a.metric("Rainfall", f"{rainfall} mm")
    b.metric("Soil moisture", f"{soil_moisture}%")
    c.metric("Slope angle", f"{slope_angle}°")

    st.subheader("Illustrative scenario score")
    st.metric("Demo score", f"{score:.1f}/100")
    st.progress(min(int(score), 100))

    if score < 35:
        st.success("LOW demo score")
    elif score < 65:
        st.warning("MODERATE demo score")
    else:
        st.error("HIGH demo score")

    st.caption(
        "The weights and thresholds are demonstration assumptions. "
        "Do not use this score for real-world safety decisions."
    )


# ------------------------------------------------------------
# FOOTER
# ------------------------------------------------------------

st.markdown("---")
st.caption(
    "SmartLandslide | India Landslide Research Dashboard | "
    "Historical data and exploratory analytics"
)
"""
SmartLandslide - Landslide Early Warning Dashboard
Run:  streamlit run app.py
Needs: numpy pandas scikit-learn plotly streamlit folium streamlit-folium
"""
import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st
import folium
from streamlit_folium import st_folium
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, confusion_matrix, roc_auc_score
from sklearn.model_selection import train_test_split

st.set_page_config(page_title="SmartLandslide", page_icon="⛰️", layout="wide")

FEATURES = ["rainfall_mm", "soil_moisture", "slope_deg", "vibration_mg",
            "pore_pressure_kpa", "displacement_mm_day"]
LABELS = {
    "rainfall_mm": "Rainfall (mm / 24h)",
    "soil_moisture": "Soil moisture (%)",
    "slope_deg": "Slope angle (°)",
    "vibration_mg": "Ground vibration (mg)",
    "pore_pressure_kpa": "Pore pressure (kPa)",
    "displacement_mm_day": "Displacement (mm/day)",
}
COLORS = {"Low": "#2ecc71", "Moderate": "#f39c12", "High": "#e74c3c"}

# Sensor stations (Nilgiris region). Base readings are simulated.
STATIONS = {
    "Ooty":         dict(lat=11.4102, lon=76.6950, slope=32, soil=32, vib=6,  pore=14, disp=1.2),
    "Coonoor":      dict(lat=11.3530, lon=76.7959, slope=41, soil=36, vib=9,  pore=18, disp=2.0),
    "Kotagiri":     dict(lat=11.4236, lon=76.8607, slope=36, soil=34, vib=7,  pore=16, disp=1.5),
    "Gudalur":      dict(lat=11.5025, lon=76.4920, slope=44, soil=40, vib=11, pore=22, disp=2.6),
    "Mettupalayam": dict(lat=11.2990, lon=76.9366, slope=28, soil=30, vib=5,  pore=12, disp=0.9),
    "Kil Kotagiri": dict(lat=11.3800, lon=76.8100, slope=48, soil=38, vib=12, pore=24, disp=3.1),
}

# ------------------------------------------------------------------ data / model
@st.cache_data
def make_training_data(n=6000, seed=42):
    rng = np.random.default_rng(seed)
    df = pd.DataFrame({
        "rainfall_mm": rng.gamma(2.0, 40, n).clip(0, 400),
        "soil_moisture": rng.normal(35, 12, n).clip(5, 70),
        "slope_deg": rng.uniform(5, 60, n),
        "vibration_mg": rng.gamma(2.0, 5, n).clip(0, 60),
        "pore_pressure_kpa": rng.normal(20, 9, n).clip(0, 60),
        "displacement_mm_day": rng.gamma(1.5, 1.5, n).clip(0, 25),
    })
    z = (0.018 * df.rainfall_mm + 0.05 * df.soil_moisture + 0.06 * df.slope_deg
         + 0.05 * df.vibration_mg + 0.06 * df.pore_pressure_kpa
         + 0.30 * df.displacement_mm_day - 8.2)
    p = 1 / (1 + np.exp(-z))
    df["landslide"] = (rng.random(n) < p).astype(int)
    return df


@st.cache_resource
def train_model():
    df = make_training_data()
    X_tr, X_te, y_tr, y_te = train_test_split(
        df[FEATURES], df.landslide, test_size=0.2, random_state=1, stratify=df.landslide)
    model = RandomForestClassifier(n_estimators=250, max_depth=9, random_state=42, n_jobs=-1)
    model.fit(X_tr, y_tr)
    prob = model.predict_proba(X_te)[:, 1]
    pred = (prob >= 0.5).astype(int)
    metrics = dict(acc=accuracy_score(y_te, pred), auc=roc_auc_score(y_te, prob),
                   cm=confusion_matrix(y_te, pred))
    return model, metrics


def level(p):
    return "Low" if p < 0.35 else "Moderate" if p < 0.65 else "High"


def station_reading(name, rainfall, rng):
    s = STATIONS[name]
    return {
        "rainfall_mm": rainfall,
        "soil_moisture": min(70, s["soil"] + rainfall * 0.12 + rng.normal(0, 1)),
        "slope_deg": s["slope"],
        "vibration_mg": max(0, s["vib"] + rainfall * 0.02 + rng.normal(0, 0.5)),
        "pore_pressure_kpa": s["pore"] + rainfall * 0.10 + rng.normal(0, 0.5),
        "displacement_mm_day": max(0, s["disp"] + rainfall * 0.02 + rng.normal(0, 0.1)),
    }


def gauge(p, title="Landslide risk"):
    fig = go.Figure(go.Indicator(
        mode="gauge+number", value=p * 100, number={"suffix": "%"},
        title={"text": title},
        gauge={"axis": {"range": [0, 100]}, "bar": {"color": COLORS[level(p)]},
               "steps": [{"range": [0, 35], "color": "rgba(46,204,113,.25)"},
                         {"range": [35, 65], "color": "rgba(243,156,18,.25)"},
                         {"range": [65, 100], "color": "rgba(231,76,60,.25)"}]}))
    fig.update_layout(height=280, margin=dict(l=20, r=20, t=50, b=10))
    return fig


# ------------------------------------------------------------------ styling
st.markdown("""
<style>
.block-container {padding-top: 1.5rem;}
.badge {padding: .35rem .9rem; border-radius: 999px; color: white; font-weight: 700;}
div[data-testid="stMetric"] {background: rgba(128,128,128,.12); padding: .8rem 1rem;
    border-radius: 12px; border: 1px solid rgba(128,128,128,.25);}
</style>
""", unsafe_allow_html=True)

model, metrics = train_model()

# ------------------------------------------------------------------ sidebar
st.sidebar.title("⛰️ SmartLandslide")
st.sidebar.caption("AI-based landslide early warning")
station = st.sidebar.selectbox("Station", list(STATIONS))
rain = st.sidebar.slider("Rainfall last 24h (mm)", 0, 350, 60, 5)
seed = st.sidebar.number_input("Sensor noise seed", 0, 9999, 1)
manual = st.sidebar.toggle("Manual sensor override (selected station)")

rng = np.random.default_rng(int(seed))
readings = {n: station_reading(n, rain, rng) for n in STATIONS}

if manual:
    r = readings[station]
    with st.sidebar.expander("Sensor values", expanded=True):
        r["soil_moisture"] = st.slider(LABELS["soil_moisture"], 5.0, 70.0, float(r["soil_moisture"]))
        r["slope_deg"] = st.slider(LABELS["slope_deg"], 5.0, 60.0, float(r["slope_deg"]))
        r["vibration_mg"] = st.slider(LABELS["vibration_mg"], 0.0, 60.0, float(r["vibration_mg"]))
        r["pore_pressure_kpa"] = st.slider(LABELS["pore_pressure_kpa"], 0.0, 60.0, float(r["pore_pressure_kpa"]))
        r["displacement_mm_day"] = st.slider(LABELS["displacement_mm_day"], 0.0, 25.0, float(r["displacement_mm_day"]))

table = pd.DataFrame(readings).T[FEATURES]
table["risk"] = model.predict_proba(table[FEATURES])[:, 1]
table["level"] = table.risk.map(level)
table.index.name = "station"

sel = table.loc[station]

# ------------------------------------------------------------------ header
st.title("⛰️ SmartLandslide Dashboard")
st.caption("Real-time landslide risk monitoring · Nilgiris sensor network (simulated data)")

c1, c2, c3, c4 = st.columns(4)
c1.metric("Stations monitored", len(STATIONS))
c2.metric("High-risk stations", int((table.level == "High").sum()))
c3.metric("Highest risk", f"{table.risk.max()*100:.0f}%", table.risk.idxmax())
c4.metric("Rainfall input", f"{rain} mm")

if (table.level == "High").any():
    names = ", ".join(table.index[table.level == "High"])
    st.error(f"🚨 HIGH RISK ALERT: {names}. Evacuation advisory recommended.")
elif (table.level == "Moderate").any():
    st.warning("⚠️ Moderate risk at: " + ", ".join(table.index[table.level == "Moderate"]))
else:
    st.success("✅ All stations currently at low risk.")

tab1, tab2, tab3, tab4, tab5 = st.tabs(
    ["📊 Overview", "🗺️ Map", "📈 Forecast", "🧠 Model", "🧪 Predict from CSV"])

# ------------------------------------------------------------------ overview
with tab1:
    left, right = st.columns([1, 1.4])
    with left:
        st.plotly_chart(gauge(sel.risk, f"{station} risk"), use_container_width=True)
        st.markdown(f"Status: <span class='badge' style='background:{COLORS[sel.level]}'>"
                    f"{sel.level.upper()}</span>", unsafe_allow_html=True)
    with right:
        vals = [sel[f] for f in FEATURES]
        st.markdown("**Live sensor readings**")
        cols = st.columns(3)
        for i, f in enumerate(FEATURES):
            cols[i % 3].metric(LABELS[f], f"{vals[i]:.1f}")

    st.subheader("All stations")
    bar = px.bar(table.reset_index().sort_values("risk"), x="risk", y="station",
                 color="level", color_discrete_map=COLORS, orientation="h",
                 range_x=[0, 1], text=table.reset_index().sort_values("risk").risk.map(lambda v: f"{v*100:.0f}%"))
    bar.update_layout(height=320, margin=dict(l=10, r=10, t=10, b=10))
    st.plotly_chart(bar, use_container_width=True)
    st.dataframe(table.round(2), use_container_width=True)
    st.download_button("⬇️ Download report (CSV)", table.round(3).to_csv().encode(),
                       "smartlandslide_report.csv", "text/csv")

# ------------------------------------------------------------------ map
with tab2:
    m = folium.Map(location=[11.40, 76.72], zoom_start=10, tiles="CartoDB positron")
    for name, row in table.iterrows():
        s = STATIONS[name]
        folium.CircleMarker(
            [s["lat"], s["lon"]], radius=10 + row.risk * 18, color=COLORS[row.level],
            fill=True, fill_opacity=0.65,
            tooltip=f"{name}: {row.risk*100:.0f}% ({row.level})",
            popup=folium.Popup(
                f"<b>{name}</b><br>Risk: {row.risk*100:.0f}%<br>Rain: {row.rainfall_mm:.0f} mm<br>"
                f"Soil: {row.soil_moisture:.0f}%<br>Slope: {row.slope_deg:.0f}°", max_width=220)
        ).add_to(m)
    st_folium(m, height=520, use_container_width=True, returned_objects=[])
    st.caption("Circle size and colour show predicted risk. Click a marker for sensor details.")

# ------------------------------------------------------------------ forecast
with tab3:
    st.subheader(f"48-hour risk outlook: {station}")
    hrs = np.arange(48)
    wave = np.clip(rain * (0.6 + 0.5 * np.sin(hrs / 6.0) + rng.normal(0, 0.08, 48)), 0, 400)
    rows = [station_reading(station, w, rng) for w in wave]
    fdf = pd.DataFrame(rows)[FEATURES]
    fdf["risk"] = model.predict_proba(fdf)[:, 1]
    fig = go.Figure()
    fig.add_trace(go.Bar(x=hrs, y=wave, name="Rainfall (mm)", marker_color="rgba(52,152,219,.45)", yaxis="y2"))
    fig.add_trace(go.Scatter(x=hrs, y=fdf.risk * 100, name="Risk (%)", line=dict(color="#e74c3c", width=3)))
    fig.add_hline(y=65, line_dash="dash", line_color="#e74c3c", annotation_text="High")
    fig.add_hline(y=35, line_dash="dash", line_color="#f39c12", annotation_text="Moderate")
    fig.update_layout(height=420, xaxis_title="Hours ahead",
                      yaxis=dict(title="Risk (%)", range=[0, 100]),
                      yaxis2=dict(title="Rainfall (mm)", overlaying="y", side="right"),
                      legend=dict(orientation="h"))
    st.plotly_chart(fig, use_container_width=True)
    peak = int(fdf.risk.idxmax())
    st.info(f"Peak risk of {fdf.risk.max()*100:.0f}% expected around hour {peak}.")
    st.caption("Forecast uses a simulated rainfall pattern. Replace with a real weather API later.")

# ------------------------------------------------------------------ model
with tab4:
    a, b = st.columns(2)
    a.metric("Accuracy", f"{metrics['acc']*100:.1f}%")
    b.metric("ROC-AUC", f"{metrics['auc']:.3f}")
    imp = pd.Series(model.feature_importances_, index=[LABELS[f] for f in FEATURES]).sort_values()
    st.plotly_chart(px.bar(imp, orientation="h", title="Feature importance").update_layout(
        showlegend=False, height=350), use_container_width=True)
    cm = metrics["cm"]
    st.plotly_chart(px.imshow(cm, text_auto=True, x=["No slide", "Slide"], y=["No slide", "Slide"],
                              color_continuous_scale="Blues", title="Confusion matrix (test set)"
                              ).update_layout(height=350), use_container_width=True)
    st.warning("The model is trained on synthetic data for demonstration. "
               "For real use, train on historical landslide inventories and sensor logs.")

# ------------------------------------------------------------------ csv
with tab5:
    st.write("Upload a CSV with columns: " + ", ".join(FEATURES))
    up = st.file_uploader("CSV file", type="csv")
    if up:
        d = pd.read_csv(up)
        missing = [c for c in FEATURES if c not in d.columns]
        if missing:
            st.error(f"Missing columns: {missing}")
        else:
            d["risk"] = model.predict_proba(d[FEATURES])[:, 1]
            d["level"] = d.risk.map(level)
            st.dataframe(d, use_container_width=True)
            st.download_button("⬇️ Download predictions", d.to_csv(index=False).encode(),
                               "predictions.csv", "text/csv")
    else:
        sample = make_training_data(20)[FEATURES].round(2)
        st.download_button("Download sample CSV", sample.to_csv(index=False).encode(), "sample.csv", "text/csv")
