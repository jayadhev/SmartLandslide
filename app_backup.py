import pandas as pd
import folium
from folium.plugins import HeatMap
from streamlit_folium import st_folium
import os
import streamlit as st
import pandas as pd
import plotly.express as px

# --------------------------------
# PAGE CONFIGURATION
# --------------------------------

st.set_page_config(
    page_title="SmartLandslide",
    page_icon="🌍",
    layout="wide"
)

# --------------------------------
# MAIN TITLE
# --------------------------------

st.title("🌍 SmartLandslide Monitoring System")

st.subheader(
    "AI-Based Landslide Prediction and Early Warning Dashboard"
)

st.markdown("---")

# --------------------------------
# SIDEBAR PARAMETERS
# --------------------------------

st.sidebar.title("Monitoring Parameters")

rainfall = st.sidebar.slider(
    "Rainfall (mm)",
    min_value=0,
    max_value=300,
    value=80
)

soil_moisture = st.sidebar.slider(
    "Soil Moisture (%)",
    min_value=0,
    max_value=100,
    value=60
)

slope = st.sidebar.slider(
    "Slope Angle (degrees)",
    min_value=0,
    max_value=90,
    value=35
)

# --------------------------------
# ENVIRONMENTAL PARAMETERS
# --------------------------------

st.header("Live Environmental Parameters")

col1, col2, col3 = st.columns(3)

col1.metric(
    "Rainfall",
    f"{rainfall} mm"
)

col2.metric(
    "Soil Moisture",
    f"{soil_moisture}%"
)

col3.metric(
    "Slope Angle",
    f"{slope}°"
)

st.markdown("---")

# --------------------------------
# LANDSLIDE RISK ASSESSMENT
# --------------------------------

st.header("Landslide Risk Assessment")

risk_score = (
    (rainfall / 300) * 40
    + (soil_moisture / 100) * 35
    + (slope / 90) * 25
)

if risk_score < 35:

    st.success("LOW RISK")

elif risk_score < 65:

    st.warning("MODERATE RISK")

else:

    st.error("HIGH RISK")

st.metric(
    "Illustrative Risk Score",
    f"{risk_score:.1f}/100"
)

st.progress(int(risk_score))

st.info(
    "Demo dashboard: This is a sample rule-based score, "
    "not a validated landslide prediction model."
)

st.markdown("---")

# --------------------------------
# ENVIRONMENTAL DATA VISUALIZATION
# --------------------------------

st.header("Environmental Data Visualization")

data = pd.DataFrame({
    "Parameter": [
        "Rainfall",
        "Soil Moisture",
        "Slope"
    ],
    "Value": [
        rainfall,
        soil_moisture,
        slope
    ]
})

fig = px.bar(
    data,
    x="Parameter",
    y="Value",
    color="Parameter",
    title="Environmental Monitoring Parameters",
    text="Value"
)

fig.update_layout(
    xaxis_title="Environmental Parameters",
    yaxis_title="Measured Values",
    template="plotly_white"
)

st.plotly_chart(
    fig,
    width="stretch"
)

# --------------------------------
# PROJECT INFORMATION
# --------------------------------

st.markdown("---")

st.header("About SmartLandslide")

st.write("""
SmartLandslide is an AI-based landslide monitoring
and early warning project.

The system aims to analyse environmental parameters
such as:

- Rainfall
- Soil moisture
- Slope angle
- Historical landslide records

The future machine learning model will help identify
areas with elevated landslide susceptibility.
""")

st.caption(
    "SmartLandslide | AI-Based Disaster Prevention Project"
)
# ==========================================
# HISTORICAL INDIA LANDSLIDE MAP
# ==========================================

st.markdown("---")

st.header("🗺️ Historical Landslide Map - India")

file_path = "dataset/processed/india_landslides.csv"

if os.path.exists(file_path):

    df = pd.read_csv(file_path)

    df["latitude"] = pd.to_numeric(
        df["latitude"], errors="coerce"
    )

    df["longitude"] = pd.to_numeric(
        df["longitude"], errors="coerce"
    )

    df = df.dropna(
        subset=["latitude", "longitude"]
    )

    st.metric(
        "Historical Indian Landslide Events",
        len(df)
    )

    india_map = folium.Map(
        location=[22.5, 79.0],
        zoom_start=5,
        tiles=None
    )

    # Esri background
    folium.TileLayer(
        tiles=(
            "https://server.arcgisonline.com/"
            "ArcGIS/rest/services/World_Street_Map/"
            "MapServer/tile/{z}/{y}/{x}"
        ),
        attr="Tiles © Esri",
        name="Esri World Street Map"
    ).add_to(india_map)

    # Historical event markers
    for _, row in df.iterrows():

        popup = f"""
        <b>Date:</b> {row['event_date']}<br>
        <b>Trigger:</b> {row['landslide_trigger']}<br>
        <b>Size:</b> {row['landslide_size']}<br>
        <b>Location:</b> {row['location_description']}
        """

        folium.CircleMarker(
            location=[
                row["latitude"],
                row["longitude"]
            ],
            radius=4,
            popup=popup,
            color="red",
            fill=True,
            fill_opacity=0.7
        ).add_to(india_map)

    # Heatmap
    HeatMap(
        df[["latitude", "longitude"]].values.tolist(),
        radius=15,
        blur=20
    ).add_to(india_map)

    folium.LayerControl().add_to(india_map)

    # Display inside Streamlit
    st_folium(
        india_map,
        width=1000,
        height=600,
        returned_objects=[]
    )

else:
    st.error("Indian landslide dataset not found!")
