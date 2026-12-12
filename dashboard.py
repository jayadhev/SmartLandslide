"""
SmartLandslide - Full Landslide Early Warning Dashboard
Run:  streamlit run dashboard.py
Needs: numpy pandas scikit-learn plotly streamlit folium streamlit-folium
"""
from datetime import datetime

import folium
import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, confusion_matrix, roc_auc_score
from sklearn.model_selection import train_test_split
from streamlit_folium import st_folium

st.set_page_config(page_title="SmartLandslide", page_icon="⛰️", layout="wide")

FEATURES = ["rainfall_mm", "soil_moisture", "slope_deg", "vibration_mg",
            "pore_pressure_kpa", "displacement_mm_day"]
LABELS = {
    "rainfall_mm": "Rainfall (mm/24h)",
    "soil_moisture": "Soil moisture (%)",
    "slope_deg": "Slope (°)",
    "vibration_mg": "Vibration (mg)",
    "pore_pressure_kpa": "Pore pressure (kPa)",
    "displacement_mm_day": "Displacement (mm/day)",
}
COLORS = {"Low": "#2ecc71", "Moderate": "#f39c12", "High": "#e74c3c"}
ACTIONS = {
    "Low": ["Routine monitoring", "Keep drains and culverts clear", "No public advisory needed"],
    "Moderate": ["Increase sensor polling frequency", "Alert local field team and panchayat",
                 "Inspect cracks, tilted poles and trees on the slope",
                 "Restrict heavy vehicles on vulnerable roads"],
    "High": ["Issue evacuation advisory for slope-adjacent homes", "Close the road / railway section near the slope",
             "Alert district disaster management authority", "Move people to the nearest relief shelter",
             "Keep monitoring until rainfall stops and readings fall"],
}

STATIONS = {
    "Ooty":         dict(lat=11.4102, lon=76.6950, slope=32, soil=32, vib=6,  pore=14, disp=1.2, batt=92),
    "Coonoor":      dict(lat=11.3530, lon=76.7959, slope=41, soil=36, vib=9,  pore=18, disp=2.0, batt=78),
    "Kotagiri":     dict(lat=11.4236, lon=76.8607, slope=36, soil=34, vib=7,  pore=16, disp=1.5, batt=85),
    "Gudalur":      dict(lat=11.5025, lon=76.4920, slope=44, soil=40, vib=11, pore=22, disp=2.6, batt=64),
    "Mettupalayam": dict(lat=11.2990, lon=76.9366, slope=28, soil=30, vib=5,  pore=12, disp=0.9, batt=97),
    "Kil Kotagiri": dict(lat=11.3800, lon=76.8100, slope=48, soil=38, vib=12, pore=24, disp=3.1, batt=51),
}


# ---------------------------------------------------------------- model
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
    df["landslide"] = (rng.random(n) < 1 / (1 + np.exp(-z))).astype(int)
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
    return model, dict(acc=accuracy_score(y_te, pred), auc=roc_auc_score(y_te, prob),
                       cm=confusion_matrix(y_te, pred))


model, metrics = train_model()


def predict(df):
    return model.predict_proba(df[FEATURES])[:, 1]


def level(p, hi=0.65, mod=0.35):
    return "Low" if p < mod else "Moderate" if p < hi else "High"


def station_reading(name, rainfall, rng):
    s = STATIONS[name]
    return {
        "rainfall_mm": float(rainfall),
        "soil_moisture": min(70, s["soil"] + rainfall * 0.12 + rng.normal(0, 1)),
        "slope_deg": float(s["slope"]),
        "vibration_mg": max(0, s["vib"] + rainfall * 0.02 + rng.normal(0, 0.5)),
        "pore_pressure_kpa": s["pore"] + rainfall * 0.10 + rng.normal(0, 0.5),
        "displacement_mm_day": max(0, s["disp"] + rainfall * 0.02 + rng.normal(0, 0.1)),
    }


def gauge(p, title):
    fig = go.Figure(go.Indicator(
        mode="gauge+number", value=p * 100, number={"suffix": "%"}, title={"text": title},
        gauge={"axis": {"range": [0, 100]}, "bar": {"color": COLORS[level(p)]},
               "steps": [{"range": [0, 35], "color": "rgba(46,204,113,.25)"},
                         {"range": [35, 65], "color": "rgba(243,156,18,.25)"},
                         {"range": [65, 100], "color": "rgba(231,76,60,.25)"}]}))
    fig.update_layout(height=270, margin=dict(l=20, r=20, t=50, b=10))
    return fig


# ---------------------------------------------------------------- style
st.markdown("""
<style>
.block-container {padding-top: 1.3rem;}
.badge {padding:.3rem .9rem;border-radius:999px;color:#fff;font-weight:700;}
div[data-testid="stMetric"] {background:rgba(128,128,128,.12);padding:.7rem 1rem;
  border-radius:12px;border:1px solid rgba(128,128,128,.25);}
</style>""", unsafe_allow_html=True)

# ---------------------------------------------------------------- sidebar
st.sidebar.title("⛰️ SmartLandslide")
st.sidebar.caption("AI-based landslide early warning system")
station = st.sidebar.selectbox("Station", list(STATIONS))
rain = st.sidebar.slider("Rainfall last 24h (mm)", 0, 350, 60, 5)
st.sidebar.markdown("**Alert thresholds**")
mod_t = st.sidebar.slider("Moderate above (%)", 10, 60, 35) / 100
hi_t = st.sidebar.slider("High above (%)", 50, 95, 65) / 100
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
table["risk"] = predict(table)
table["level"] = table.risk.map(lambda p: level(p, hi_t, mod_t))
table["battery_%"] = [STATIONS[n]["batt"] for n in table.index]
table.index.name = "station"
sel = table.loc[station]

# alert log (session based)
st.session_state.setdefault("alert_log", [])
st.session_state.setdefault("last_level", {})
for n, row in table.iterrows():
    if st.session_state.last_level.get(n) != row.level and row.level != "Low":
        st.session_state.alert_log.insert(0, dict(
            time=datetime.now().strftime("%H:%M:%S"), station=n, level=row.level,
            risk=f"{row.risk*100:.0f}%", rainfall=f"{row.rainfall_mm:.0f} mm"))
    st.session_state.last_level[n] = row.level

# ---------------------------------------------------------------- header
st.title("⛰️ SmartLandslide Command Center")
st.caption(f"Nilgiris sensor network · simulated data · {datetime.now().strftime('%d %b %Y, %H:%M')}")

c1, c2, c3, c4, c5 = st.columns(5)
c1.metric("Stations online", f"{len(STATIONS)}/{len(STATIONS)}")
c2.metric("High risk", int((table.level == "High").sum()))
c3.metric("Moderate risk", int((table.level == "Moderate").sum()))
c4.metric("Peak risk", f"{table.risk.max()*100:.0f}%", table.risk.idxmax())
c5.metric("Avg battery", f"{table['battery_%'].mean():.0f}%")

if (table.level == "High").any():
    st.error("🚨 HIGH RISK: " + ", ".join(table.index[table.level == "High"]))
elif (table.level == "Moderate").any():
    st.warning("⚠️ Moderate risk: " + ", ".join(table.index[table.level == "Moderate"]))
else:
    st.success("✅ All stations at low risk")

tabs = st.tabs(["📊 Overview", "🗺️ Map", "📡 Live Monitor", "📈 Forecast", "🎛️ What-If",
                "🔬 Analytics", "🚨 Alerts & Actions", "🧠 Model", "🧪 CSV Predict"])

# ---------------------------------------------------------------- overview
with tabs[0]:
    left, right = st.columns([1, 1.4])
    with left:
        st.plotly_chart(gauge(sel.risk, f"{station} risk"), width="stretch")
        st.markdown(f"Status: <span class='badge' style='background:{COLORS[sel.level]}'>"
                    f"{sel.level.upper()}</span>", unsafe_allow_html=True)
    with right:
        cols = st.columns(3)
        for i, f in enumerate(FEATURES):
            cols[i % 3].metric(LABELS[f], f"{sel[f]:.1f}")
    srt = table.reset_index().sort_values("risk")
    bar = px.bar(srt, x="risk", y="station", color="level", color_discrete_map=COLORS,
                 orientation="h", range_x=[0, 1], text=srt.risk.map(lambda v: f"{v*100:.0f}%"))
    bar.update_layout(height=320, margin=dict(l=10, r=10, t=10, b=10))
    st.plotly_chart(bar, width="stretch")
    st.dataframe(table.round(2), width="stretch")
    st.download_button("⬇️ Download report (CSV)", table.round(3).to_csv().encode(),
                       "smartlandslide_report.csv", "text/csv")

# ---------------------------------------------------------------- map
with tabs[1]:
    m = folium.Map(location=[11.40, 76.72], zoom_start=10, tiles="OpenStreetMap")
    for name, row in table.iterrows():
        s = STATIONS[name]
        folium.CircleMarker(
            [s["lat"], s["lon"]], radius=10 + row.risk * 18, color=COLORS[row.level],
            fill=True, fill_opacity=0.65, tooltip=f"{name}: {row.risk*100:.0f}% ({row.level})",
            popup=folium.Popup(
                f"<b>{name}</b><br>Risk: {row.risk*100:.0f}%<br>Rain: {row.rainfall_mm:.0f} mm<br>"
                f"Soil: {row.soil_moisture:.0f}%<br>Slope: {row.slope_deg:.0f}°<br>"
                f"Battery: {row['battery_%']}%", max_width=220)).add_to(m)
    st_folium(m, height=520, use_container_width=True, returned_objects=[])
    st.caption("Circle size and colour show predicted risk. Click a marker for details.")

# ---------------------------------------------------------------- live monitor
with tabs[2]:
    live = st.toggle("▶ Start live feed (updates every 3 s)")
    st.session_state.setdefault("hist", {})


    def live_panel(name, rainfall, live_on, hi, mod):
        hist = st.session_state.hist.setdefault(name, [])
        if live_on or not hist:
            base = station_reading(name, rainfall, np.random.default_rng())
            if hist:
                prev = hist[-1]
                for f in FEATURES:
                    if f not in ("slope_deg", "rainfall_mm"):
                        base[f] = max(0, 0.7 * prev[f] + 0.3 * base[f])
            base["time"] = datetime.now().strftime("%H:%M:%S")
            hist.append(base)
            del hist[:-60]
        d = pd.DataFrame(hist)
        d["risk"] = predict(d)
        latest = d.iloc[-1]
        a, b = st.columns([1, 2])
        a.plotly_chart(gauge(latest.risk, f"{name} (live)"), width="stretch")
        fig = px.line(d, x="time", y="risk", markers=True, range_y=[0, 1])
        fig.add_hline(y=hi, line_dash="dash", line_color="#e74c3c")
        fig.add_hline(y=mod, line_dash="dash", line_color="#f39c12")
        fig.update_layout(height=270, margin=dict(l=10, r=10, t=30, b=10), title="Risk trend (last 60 readings)")
        b.plotly_chart(fig, width="stretch")
        cols = st.columns(len(FEATURES))
        for i, f in enumerate(FEATURES):
            delta = latest[f] - d.iloc[-2][f] if len(d) > 1 else 0
            cols[i].metric(LABELS[f], f"{latest[f]:.1f}", f"{delta:+.2f}")
        if latest.risk >= hi:
            st.error(f"🚨 {name} crossed the HIGH threshold")


    runner = st.fragment(run_every=3 if live else None)(live_panel)
    runner(station, rain, live, hi_t, mod_t)
    if st.button("Clear live history"):
        st.session_state.hist = {}
        st.rerun()

# ---------------------------------------------------------------- forecast
with tabs[3]:
    st.subheader(f"48-hour risk outlook: {station}")
    hrs = np.arange(48)
    wave = np.clip(rain * (0.6 + 0.5 * np.sin(hrs / 6.0) + rng.normal(0, 0.08, 48)), 0, 400)
    fdf = pd.DataFrame([station_reading(station, w, rng) for w in wave])[FEATURES]
    fdf["risk"] = predict(fdf)
    fig = go.Figure()
    fig.add_trace(go.Bar(x=hrs, y=wave, name="Rainfall (mm)", marker_color="rgba(52,152,219,.45)", yaxis="y2"))
    fig.add_trace(go.Scatter(x=hrs, y=fdf.risk * 100, name="Risk (%)", line=dict(color="#e74c3c", width=3)))
    fig.add_hline(y=hi_t * 100, line_dash="dash", line_color="#e74c3c", annotation_text="High")
    fig.add_hline(y=mod_t * 100, line_dash="dash", line_color="#f39c12", annotation_text="Moderate")
    fig.update_layout(height=420, xaxis_title="Hours ahead", yaxis=dict(title="Risk (%)", range=[0, 100]),
                      yaxis2=dict(title="Rainfall (mm)", overlaying="y", side="right"),
                      legend=dict(orientation="h"))
    st.plotly_chart(fig, width="stretch")
    over = fdf.index[fdf.risk >= hi_t]
    if len(over):
        st.error(f"High-risk window begins around hour {int(over[0])}.")
    else:
        st.info(f"Peak risk {fdf.risk.max()*100:.0f}% at hour {int(fdf.risk.idxmax())}; no High threshold crossing.")
    st.caption("Uses a simulated rainfall pattern. Replace with a weather API (e.g. Open-Meteo) later.")

# ---------------------------------------------------------------- what-if
with tabs[4]:
    st.subheader("What-if simulator")
    st.caption("Drag the values and see the predicted risk instantly.")
    w1, w2 = st.columns([1, 1])
    with w1:
        wi = {
            "rainfall_mm": st.slider("Rainfall (mm/24h)", 0, 400, int(sel.rainfall_mm), key="w1"),
            "soil_moisture": st.slider("Soil moisture (%)", 5, 70, int(sel.soil_moisture), key="w2"),
            "slope_deg": st.slider("Slope (°)", 5, 60, int(sel.slope_deg), key="w3"),
            "vibration_mg": st.slider("Vibration (mg)", 0, 60, int(sel.vibration_mg), key="w4"),
            "pore_pressure_kpa": st.slider("Pore pressure (kPa)", 0, 60, int(sel.pore_pressure_kpa), key="w5"),
            "displacement_mm_day": st.slider("Displacement (mm/day)", 0.0, 25.0, float(round(sel.displacement_mm_day, 1)), key="w6"),
        }
    p = float(predict(pd.DataFrame([wi]))[0])
    with w2:
        st.plotly_chart(gauge(p, "What-if risk"), width="stretch")
        st.markdown(f"<span class='badge' style='background:{COLORS[level(p, hi_t, mod_t)]}'>"
                    f"{level(p, hi_t, mod_t).upper()}</span>", unsafe_allow_html=True)

# ---------------------------------------------------------------- analytics
with tabs[5]:
    a, b = st.columns(2)
    with a:
        st.markdown("**Risk heatmap: rainfall vs slope**")
        rr, ss = np.meshgrid(np.linspace(0, 350, 30), np.linspace(10, 60, 30))
        g = pd.DataFrame({
            "rainfall_mm": rr.ravel(), "slope_deg": ss.ravel(),
            "soil_moisture": np.minimum(70, STATIONS[station]["soil"] + rr.ravel() * 0.12),
            "vibration_mg": STATIONS[station]["vib"] + rr.ravel() * 0.02,
            "pore_pressure_kpa": STATIONS[station]["pore"] + rr.ravel() * 0.10,
            "displacement_mm_day": STATIONS[station]["disp"] + rr.ravel() * 0.02})
        z = predict(g).reshape(rr.shape)
        hm = go.Figure(go.Heatmap(x=np.linspace(0, 350, 30), y=np.linspace(10, 60, 30), z=z * 100,
                                  colorscale="RdYlGn_r", zmin=0, zmax=100, colorbar=dict(title="%")))
        hm.update_layout(height=380, xaxis_title="Rainfall (mm)", yaxis_title="Slope (°)",
                         margin=dict(l=10, r=10, t=10, b=10))
        st.plotly_chart(hm, width="stretch")
    with b:
        st.markdown(f"**Sensor profile: {station} vs network max**")
        mx = table[FEATURES].max()
        vals = (sel[FEATURES] / mx).clip(0, 1).tolist()
        cats = [LABELS[f] for f in FEATURES]
        rd = go.Figure(go.Scatterpolar(r=vals + vals[:1], theta=cats + cats[:1], fill="toself",
                                       line_color=COLORS[sel.level]))
        rd.update_layout(height=380, polar=dict(radialaxis=dict(range=[0, 1])), showlegend=False,
                         margin=dict(l=40, r=40, t=10, b=10))
        st.plotly_chart(rd, width="stretch")
    st.markdown("**Rainfall sweep: risk of every station as rain increases**")
    sweep = []
    for rv in range(0, 351, 25):
        for n in STATIONS:
            rw = station_reading(n, rv, np.random.default_rng(0))
            sweep.append(dict(rainfall=rv, station=n, risk=float(predict(pd.DataFrame([rw]))[0]) * 100))
    st.plotly_chart(px.line(pd.DataFrame(sweep), x="rainfall", y="risk", color="station",
                            labels={"rainfall": "Rainfall (mm/24h)", "risk": "Risk (%)"}
                            ).update_layout(height=380), width="stretch")
    st.markdown("**Training data correlation**")
    corr = make_training_data()[FEATURES + ["landslide"]].corr().round(2)
    st.plotly_chart(px.imshow(corr, text_auto=True, color_continuous_scale="RdBu_r", zmin=-1, zmax=1
                              ).update_layout(height=420), width="stretch")

# ---------------------------------------------------------------- alerts
with tabs[6]:
    a, b = st.columns([1.2, 1])
    with a:
        st.subheader(f"Recommended actions: {station} ({sel.level})")
        for t in ACTIONS[sel.level]:
            st.markdown(f"- {t}")
        st.markdown("**Emergency contacts (verify locally):** 112 national emergency · "
                    "1070 state disaster helpline · 1077 district control room")
        if st.button("📲 Send test alert (demo)"):
            st.toast(f"Demo alert sent for {station}: {sel.level} ({sel.risk*100:.0f}%)", icon="🚨")
            st.session_state.alert_log.insert(0, dict(
                time=datetime.now().strftime("%H:%M:%S"), station=station, level="TEST",
                risk=f"{sel.risk*100:.0f}%", rainfall=f"{sel.rainfall_mm:.0f} mm"))
    with b:
        st.subheader("Sensor health")
        hp = table.reset_index()[["station", "battery_%"]]
        st.plotly_chart(px.bar(hp, x="station", y="battery_%", range_y=[0, 100],
                               color="battery_%", color_continuous_scale="RdYlGn"
                               ).update_layout(height=260, coloraxis_showscale=False), width="stretch")
        low = hp[hp["battery_%"] < 60]
        if len(low):
            st.warning("Low battery: " + ", ".join(low.station))
    st.subheader("Alert log")
    if st.session_state.alert_log:
        st.dataframe(pd.DataFrame(st.session_state.alert_log), width="stretch")
        if st.button("Clear log"):
            st.session_state.alert_log = []
            st.rerun()
    else:
        st.caption("No alerts yet. Increase rainfall in the sidebar to trigger some.")

# ---------------------------------------------------------------- model
with tabs[7]:
    a, b = st.columns(2)
    a.metric("Accuracy", f"{metrics['acc']*100:.1f}%")
    b.metric("ROC-AUC", f"{metrics['auc']:.3f}")
    imp = pd.Series(model.feature_importances_, index=[LABELS[f] for f in FEATURES]).sort_values()
    st.plotly_chart(px.bar(imp, orientation="h", title="Feature importance"
                           ).update_layout(showlegend=False, height=350), width="stretch")
    st.plotly_chart(px.imshow(metrics["cm"], text_auto=True, x=["No slide", "Slide"], y=["No slide", "Slide"],
                              color_continuous_scale="Blues", title="Confusion matrix (test set)"
                              ).update_layout(height=350), width="stretch")
    st.warning("Model is trained on synthetic data for demonstration. Use real landslide inventories "
               "and sensor logs for real deployment.")

# ---------------------------------------------------------------- csv
with tabs[8]:
    st.write("Upload a CSV with columns: " + ", ".join(FEATURES))
    up = st.file_uploader("CSV file", type="csv")
    if up:
        d = pd.read_csv(up)
        miss = [c for c in FEATURES if c not in d.columns]
        if miss:
            st.error(f"Missing columns: {miss}")
        else:
            d["risk"] = predict(d)
            d["level"] = d.risk.map(lambda p: level(p, hi_t, mod_t))
            st.dataframe(d, width="stretch")
            st.download_button("⬇️ Download predictions", d.to_csv(index=False).encode(),
                               "predictions.csv", "text/csv")
    else:
        st.download_button("Download sample CSV", make_training_data(20)[FEATURES].round(2).to_csv(index=False).encode(),
                           "sample.csv", "text/csv")
