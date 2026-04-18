# ============================================================
# modules/dashboard.py
# MODULE 7: DASHBOARD MODULE
# PURPOSE: Full Streamlit web dashboard for the platform.
# Shows live camera feed, detection results, risk predictions,
# incident history, and alert controls.
#
# HOW TO RUN:
#   streamlit run modules/dashboard.py
# ============================================================

import sys
import os
import time
import random
import cv2
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import streamlit as st
import plotly.graph_objects as go
import plotly.express as px
import pandas as pd
from datetime import datetime, timedelta

from modules.detection import EmergencyDetector, simulate_detection_for_demo
from modules.prediction import RiskPredictor
from modules.decision_engine import DecisionEngine
from modules.preprocessing import ImagePreprocessor
from alerts.alert_manager import AlertManager
from database.db_manager import DatabaseManager
import config

# ── Page Configuration ────────────────────────────────────
st.set_page_config(
    page_title="Smart City Emergency Intelligence",
    page_icon="🚨",
    layout="wide",
    initial_sidebar_state="expanded"
)

# ── Custom CSS ────────────────────────────────────────────
st.markdown("""
<style>
    .main { background-color: #0e1117; }
    .metric-card {
        background: linear-gradient(135deg, #1e2130, #2d3250);
        border-radius: 12px;
        padding: 16px 20px;
        margin: 8px 0;
        border-left: 4px solid #4f8ef7;
    }
    .alert-high   { border-left: 4px solid #f44336 !important; background: #2d1b1b !important; }
    .alert-medium { border-left: 4px solid #ff9800 !important; background: #2d2510 !important; }
    .alert-low    { border-left: 4px solid #ffc107 !important; background: #2d2a10 !important; }
    .status-active   { color: #4CAF50; font-weight: bold; }
    .status-inactive { color: #888; }
    .stButton > button {
        border-radius: 8px;
        font-weight: 600;
        border: none;
        transition: all 0.2s;
    }
</style>
""", unsafe_allow_html=True)


# ── Initialize session state (persists across reruns) ─────
def init_session():
    defaults = {
        "incidents":       [],
        "detection_active": False,
        "detector":        None,
        "predictor":       None,
        "decision_engine": None,
        "alert_manager":   None,
        "db":              None,
        "preprocessor":    None,
        "frame_count":     0,
        "last_detection":  None,
        "demo_mode":       True,  # True = use simulated data, no camera needed
        "total_alerts":    0,
        "start_time":      time.time(),
    }
    for key, val in defaults.items():
        if key not in st.session_state:
            st.session_state[key] = val


@st.cache_resource
def load_modules():
    """
    Load all AI modules once and cache them.
    @st.cache_resource means this runs only ONCE even when the page refreshes.
    """
    detector = EmergencyDetector()
    detector.load()

    predictor = RiskPredictor()
    predictor.load_models()

    decision_engine = DecisionEngine()
    alert_manager = AlertManager()
    alert_manager.setup()

    db = DatabaseManager()
    db.connect()

    preprocessor = ImagePreprocessor()

    return detector, predictor, decision_engine, alert_manager, db, preprocessor


def run_detection_cycle(modules, demo_mode: bool, uploaded_frame=None):
    """
    Runs one detection cycle and returns results.
    Either uses simulated data (demo) or a real uploaded frame.
    """
    detector, predictor, decision_engine, alert_manager, db, preprocessor = modules

    # ── Get detection result ──────────────────────────────
    if demo_mode or uploaded_frame is None:
        detection = simulate_detection_for_demo()
    else:
        processed = preprocessor.process(uploaded_frame)
        detection = detector.detect(processed) if processed is not None else simulate_detection_for_demo("normal")

    # ── Get zone prediction ───────────────────────────────
    zone_id = "zone_1"
    prediction = predictor.predict_accident_risk({
        "hour_of_day": int(time.strftime("%H")),
        "rainfall_mm": random.uniform(0, 20),
        "road_condition": 0, "speed_limit": 50,
        "vehicle_density": random.randint(50, 130),
        "temperature_c": 30, "wind_speed_kmh": 10,
        "visibility_m": 300, "day_of_week": 1,
        "is_weekend": 0, "trucks_percent": 15,
    })

    # ── Decision engine ───────────────────────────────────
    incident = decision_engine.process(detection, prediction, zone_id)

    if incident:
        incident_dict = incident.to_dict()
        db.save_incident(incident_dict)
        alert_manager.dispatch(incident_dict)
        st.session_state.incidents.insert(0, incident_dict)
        st.session_state.total_alerts += 1
        # Keep last 100 incidents in session
        st.session_state.incidents = st.session_state.incidents[:100]

    return detection, incident


# ═════════════════════════════════════════════════════════
# MAIN DASHBOARD LAYOUT
# ═════════════════════════════════════════════════════════

def main():
    init_session()
    modules = load_modules()
    detector, predictor, decision_engine, alert_manager, db, preprocessor = modules

    # ── SIDEBAR ──────────────────────────────────────────
    with st.sidebar:
        st.image("https://img.icons8.com/fluency/96/alarm.png", width=60)
        st.title("⚙️ Control Panel")
        st.divider()

        # Demo / Live toggle
        st.subheader("Mode")
        demo_mode = st.toggle("Demo Mode (No Camera)", value=True,
                              help="Demo uses simulated data. Turn off to use real images.")
        st.session_state.demo_mode = demo_mode

        if not demo_mode:
            st.info("📸 Upload images in the Detection tab to analyze them.")

        st.divider()

        # Quick alert test buttons
        st.subheader("🧪 Test Alerts")
        for etype in ["fire", "accident", "flood", "violence"]:
            if st.button(f"Simulate {etype.capitalize()}", use_container_width=True):
                det = simulate_detection_for_demo(etype)
                det["is_emergency"] = True
                inc = decision_engine.process(det, {}, "zone_1")
                if inc:
                    d = inc.to_dict()
                    db.save_incident(d)
                    alert_manager.dispatch(d)
                    st.session_state.incidents.insert(0, d)
                    st.session_state.total_alerts += 1
                    st.success(f"✅ {etype.capitalize()} alert triggered!")

        st.divider()
        st.subheader("📊 Session Stats")
        uptime = int(time.time() - st.session_state.start_time)
        st.metric("Uptime", f"{uptime // 60}m {uptime % 60}s")
        st.metric("Alerts This Session", st.session_state.total_alerts)
        st.metric("DB Connected", "✅ Yes" if db.connected else "❌ No (Memory)")

    # ── TOP HEADER ────────────────────────────────────────
    col_title, col_status = st.columns([3, 1])
    with col_title:
        st.title("🏙️ Smart City Emergency Intelligence Platform")
        st.caption(f"Real-time AI-powered emergency detection • {config.APP_VERSION}")
    with col_status:
        st.markdown("<br>", unsafe_allow_html=True)
        mode_label = "🟢 DEMO MODE" if demo_mode else "🔴 LIVE MODE"
        st.markdown(f"**{mode_label}**")

    st.divider()

    # ── KPI METRICS ROW ───────────────────────────────────
    stats = db.get_statistics()
    col1, col2, col3, col4, col5 = st.columns(5)

    with col1:
        st.metric("🔴 High Alerts (24h)", stats.get("high_severity", 0),
                  delta=None, help="Critical emergencies requiring immediate action")
    with col2:
        st.metric("🟠 Medium Alerts (24h)", stats.get("medium_severity", 0))
    with col3:
        st.metric("🟡 Low Alerts (24h)", stats.get("low_severity", 0))
    with col4:
        st.metric("📋 Total Incidents (24h)", stats.get("total_incidents_24h", 0))
    with col5:
        st.metric("📨 Alerts Sent", stats.get("alerts_sent", 0))

    st.divider()

    # ── MAIN TABS ─────────────────────────────────────────
    tab1, tab2, tab3, tab4, tab5 = st.tabs([
        "🎥 Live Detection",
        "🗺️ Risk Map",
        "📋 Incident Log",
        "📈 Analytics",
        "ℹ️ System Info"
    ])

    # ═══════════════════════════════════════
    # TAB 1: LIVE DETECTION
    # ═══════════════════════════════════════
    with tab1:
        col_cam, col_result = st.columns([2, 1])

        with col_cam:
            st.subheader("📹 Camera Feed / Image Upload")

            if demo_mode:
                # Show a simulated camera frame
                st.info("📡 Demo mode active. Using simulated detections.")

                if st.button("🔍 Run Detection Cycle", use_container_width=True, type="primary"):
                    with st.spinner("Running AI detection..."):
                        detection, incident = run_detection_cycle(modules, True)
                        st.session_state.last_detection = detection

                # Create a demo visualization
                demo_img = np.zeros((320, 480, 3), dtype=np.uint8)
                demo_img[:] = (30, 30, 45)
                last = st.session_state.last_detection

                if last and last.get("is_emergency"):
                    etype = last.get("emergency_type", "?")
                    # Draw colored alert indicator
                    cv2.rectangle(demo_img, (0, 0), (479, 319), (0, 0, 220), 6)
                    cv2.putText(demo_img, f"DETECTED: {etype.upper()}", (80, 160),
                                cv2.FONT_HERSHEY_SIMPLEX, 1.0, (0, 80, 255), 2)
                    cv2.putText(demo_img, f"Conf: {int(last['confidence']*100)}%", (160, 210),
                                cv2.FONT_HERSHEY_SIMPLEX, 0.8, (200, 200, 200), 2)
                else:
                    cv2.putText(demo_img, "MONITORING...", (140, 160),
                                cv2.FONT_HERSHEY_SIMPLEX, 1.0, (0, 200, 80), 2)
                    cv2.putText(demo_img, "No Emergency Detected", (90, 210),
                                cv2.FONT_HERSHEY_SIMPLEX, 0.7, (150, 150, 150), 1)

                st.image(cv2.cvtColor(demo_img, cv2.COLOR_BGR2RGB), use_column_width=True)

            else:
                # Real image upload
                uploaded_file = st.file_uploader(
                    "Upload an image to analyze",
                    type=["jpg", "jpeg", "png", "bmp"],
                    help="Upload a photo from a CCTV camera or any scene"
                )

                if uploaded_file:
                    img_bytes = uploaded_file.read()
                    img_array = np.frombuffer(img_bytes, np.uint8)
                    frame = cv2.imdecode(img_array, cv2.IMREAD_COLOR)

                    if st.button("🔍 Analyze This Image", type="primary", use_container_width=True):
                        with st.spinner("Running AI analysis..."):
                            detection, incident = run_detection_cycle(modules, False, frame)
                            st.session_state.last_detection = detection

                            # Overlay detection result on image
                            result_frame = preprocessor.add_detection_overlay(
                                frame,
                                detection.get("emergency_type", ""),
                                detection.get("confidence", 0),
                                "high" if detection.get("is_emergency") else "normal"
                            )
                            st.image(cv2.cvtColor(result_frame, cv2.COLOR_BGR2RGB),
                                     use_column_width=True, caption="AI Detection Result")
                    else:
                        st.image(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB),
                                 use_column_width=True, caption="Uploaded Image")

        with col_result:
            st.subheader("🎯 Detection Result")
            last = st.session_state.last_detection

            if last is None:
                st.info("Run a detection cycle to see results here.")
            else:
                etype = last.get("emergency_type", "normal")
                conf = last.get("confidence", 0)
                is_emerg = last.get("is_emergency", False)

                if is_emerg:
                    st.error(f"🚨 **{etype.upper()} DETECTED**")
                else:
                    st.success("✅ **Scene is NORMAL**")

                st.metric("Emergency Type", etype.upper())
                st.metric("Confidence", f"{int(conf * 100)}%")
                st.metric("Model Type", last.get("model_type", "simulation"))

                # Confidence gauge
                fig = go.Figure(go.Indicator(
                    mode="gauge+number",
                    value=conf * 100,
                    title={"text": "Confidence %"},
                    gauge={
                        "axis": {"range": [0, 100]},
                        "bar": {"color": "#f44336" if is_emerg else "#4caf50"},
                        "steps": [
                            {"range": [0, 65],  "color": "#2d2d2d"},
                            {"range": [65, 80], "color": "#3d2d10"},
                            {"range": [80, 100], "color": "#3d1010"},
                        ],
                        "threshold": {
                            "line": {"color": "white", "width": 2},
                            "thickness": 0.75,
                            "value": config.CONFIDENCE_THRESHOLD * 100
                        }
                    }
                ))
                fig.update_layout(height=220, margin=dict(l=20, r=20, t=40, b=20),
                                  paper_bgcolor="rgba(0,0,0,0)", font_color="white")
                st.plotly_chart(fig, use_container_width=True)

            # Recent alerts
            st.subheader("🔔 Recent Alerts")
            recent = st.session_state.incidents[:5]
            if not recent:
                st.caption("No alerts yet.")
            for inc in recent:
                sev = inc.get("severity", "low")
                color = {"high": "🔴", "medium": "🟠", "low": "🟡"}.get(sev, "⚪")
                st.markdown(
                    f"{color} **{inc.get('emergency_type','?').upper()}** — "
                    f"{inc.get('zone_name','?')} "
                    f"({int(inc.get('confidence', 0)*100)}%)"
                )

    # ═══════════════════════════════════════
    # TAB 2: RISK MAP
    # ═══════════════════════════════════════
    with tab2:
        st.subheader("🗺️ Zone Risk Prediction Map")

        with st.spinner("Loading predictions..."):
            predictions = predictor.predict_all_zones()

        df_pred = pd.DataFrame(predictions)

        # Map visualization
        fig_map = px.scatter_mapbox(
            df_pred,
            lat="lat", lon="lon",
            color="combined_risk",
            size=[20] * len(df_pred),
            hover_name="zone_name",
            hover_data={"accident_risk": ":.2f", "flood_risk": ":.2f",
                        "fire_risk": ":.2f", "combined_risk": ":.2f"},
            color_continuous_scale=["green", "yellow", "orange", "red"],
            range_color=[0, 1],
            zoom=12,
            mapbox_style="carto-darkmatter",
            title="Zone Risk Levels (Combined Score)"
        )
        fig_map.update_layout(height=450, margin=dict(l=0, r=0, t=40, b=0))
        st.plotly_chart(fig_map, use_container_width=True)

        # Risk table
        st.subheader("📊 Zone Risk Table")
        df_display = df_pred[["zone_name", "accident_risk", "flood_risk",
                               "fire_risk", "combined_risk", "risk_label"]].copy()
        df_display.columns = ["Zone", "Accident Risk", "Flood Risk",
                               "Fire Risk", "Combined Risk", "Level"]

        def color_risk(val):
            if isinstance(val, float):
                if val >= 0.7: return "background-color: #3d1010; color: white"
                if val >= 0.4: return "background-color: #3d2d10; color: white"
                return "background-color: #1a2d1a; color: white"
            return ""

        st.dataframe(
            df_display.style.applymap(color_risk, subset=["Accident Risk","Flood Risk","Fire Risk","Combined Risk"]),
            use_container_width=True, hide_index=True
        )

    # ═══════════════════════════════════════
    # TAB 3: INCIDENT LOG
    # ═══════════════════════════════════════
    with tab3:
        st.subheader("📋 Incident History")

        col_filter1, col_filter2, col_refresh = st.columns([1, 1, 1])
        with col_filter1:
            filter_hours = st.selectbox("Time Range", [1, 6, 12, 24, 48], index=3,
                                        format_func=lambda x: f"Last {x} hours")
        with col_filter2:
            filter_sev = st.selectbox("Severity", ["All", "high", "medium", "low"])
        with col_refresh:
            st.markdown("<br>", unsafe_allow_html=True)
            refresh = st.button("🔄 Refresh", use_container_width=True)

        # Combine DB incidents and session incidents
        db_incidents = db.get_recent_incidents(hours=filter_hours)
        all_incidents = db_incidents if db_incidents else st.session_state.incidents

        if filter_sev != "All":
            all_incidents = [i for i in all_incidents if i.get("severity") == filter_sev]

        if not all_incidents:
            st.info("No incidents found for the selected filters.")
        else:
            for inc in all_incidents[:30]:
                sev = inc.get("severity", "low")
                emoji = {"high": "🔴", "medium": "🟠", "low": "🟡"}.get(sev, "⚪")
                ts = str(inc.get("timestamp", ""))[:19]
                with st.expander(
                    f"{emoji} [{sev.upper()}] {inc.get('emergency_type','?').upper()} "
                    f"— {inc.get('zone_name','?')} — {ts}"
                ):
                    col_a, col_b = st.columns(2)
                    with col_a:
                        st.write(f"**Type:** {inc.get('emergency_type', '?')}")
                        st.write(f"**Zone:** {inc.get('zone_name', '?')}")
                        st.write(f"**Confidence:** {int(inc.get('confidence', 0) * 100)}%")
                        st.write(f"**Risk Score:** {inc.get('risk_score', 0):.3f}")
                    with col_b:
                        st.write(f"**Severity:** {inc.get('severity', '?').upper()}")
                        st.write(f"**Status:** {inc.get('status', 'active')}")
                        st.write(f"**Channels:** {', '.join(inc.get('alert_channels', []))}")
                        st.write(f"**Nearest Station:** {inc.get('nearest_station', '?')}")
                    if inc.get("notes"):
                        st.info(f"**Recommended Action:** {inc['notes']}")

    # ═══════════════════════════════════════
    # TAB 4: ANALYTICS
    # ═══════════════════════════════════════
    with tab4:
        st.subheader("📈 Emergency Analytics")

        incidents = db.get_recent_incidents(hours=72) or st.session_state.incidents

        if len(incidents) < 2:
            # Generate demo analytics data if not enough real data
            st.info("Showing demo analytics. Run more detections to see real data.")
            hours_range = list(range(0, 24))
            demo_data = {
                "Hour": hours_range,
                "fire":     [random.randint(0, 3) for _ in hours_range],
                "accident": [random.randint(0, 4) for _ in hours_range],
                "flood":    [random.randint(0, 2) for _ in hours_range],
            }
            df_demo = pd.DataFrame(demo_data)

            col_chart1, col_chart2 = st.columns(2)
            with col_chart1:
                fig_line = px.line(df_demo, x="Hour",
                                   y=["fire", "accident", "flood"],
                                   title="Demo: Incidents by Hour",
                                   color_discrete_map={"fire": "#f44336",
                                                       "accident": "#ff9800",
                                                       "flood": "#2196f3"})
                fig_line.update_layout(paper_bgcolor="rgba(0,0,0,0)", font_color="white")
                st.plotly_chart(fig_line, use_container_width=True)

            with col_chart2:
                types = ["fire", "accident", "flood", "violence", "smoke"]
                counts = [random.randint(5, 25) for _ in types]
                fig_pie = px.pie(values=counts, names=types,
                                 title="Demo: Incident Type Distribution",
                                 color_discrete_sequence=px.colors.qualitative.Set3)
                fig_pie.update_layout(paper_bgcolor="rgba(0,0,0,0)", font_color="white")
                st.plotly_chart(fig_pie, use_container_width=True)

        else:
            df = pd.DataFrame(incidents)

            col_c1, col_c2 = st.columns(2)
            with col_c1:
                type_counts = df["emergency_type"].value_counts()
                fig = px.bar(x=type_counts.index, y=type_counts.values,
                             title="Incidents by Type",
                             color=type_counts.index,
                             labels={"x": "Type", "y": "Count"})
                fig.update_layout(paper_bgcolor="rgba(0,0,0,0)", font_color="white", showlegend=False)
                st.plotly_chart(fig, use_container_width=True)

            with col_c2:
                sev_counts = df["severity"].value_counts()
                fig2 = px.pie(values=sev_counts.values, names=sev_counts.index,
                              title="Severity Distribution",
                              color_discrete_map={"high": "#f44336",
                                                  "medium": "#ff9800", "low": "#ffc107"})
                fig2.update_layout(paper_bgcolor="rgba(0,0,0,0)", font_color="white")
                st.plotly_chart(fig2, use_container_width=True)

    # ═══════════════════════════════════════
    # TAB 5: SYSTEM INFO
    # ═══════════════════════════════════════
    with tab5:
        st.subheader("ℹ️ System Information")

        col_s1, col_s2 = st.columns(2)
        with col_s1:
            st.markdown("**Platform Details**")
            st.json({
                "app_name": config.APP_TITLE,
                "version": config.APP_VERSION,
                "detector_type": detector.model_type,
                "ml_models_loaded": predictor.models_loaded,
                "db_backend": "MongoDB" if db.connected else "In-Memory Fallback",
                "confidence_threshold": config.CONFIDENCE_THRESHOLD,
                "alert_cooldown_sec": config.ALERT_COOLDOWN_SECONDS,
            })

        with col_s2:
            st.markdown("**Detection Statistics**")
            det_stats = detector.get_stats()
            st.json(det_stats)

            st.markdown("**Alert Summary**")
            st.json(alert_manager.get_alert_summary())

        st.divider()
        st.markdown("**Configured Zones**")
        st.json(config.ZONES)

        st.divider()
        st.markdown("**Module Pipeline**")
        pipeline = {
            "1_Data_Collection":  "modules/data_collection.py → CameraStream, ImageLoader",
            "2_Preprocessing":    "modules/preprocessing.py → ImagePreprocessor, TabularPreprocessor",
            "3_Detection":        "modules/detection.py → EmergencyDetector (rule-based / YOLO)",
            "4_Prediction":       "modules/prediction.py → RiskPredictor (RF / XGBoost)",
            "5_Decision_Engine":  "modules/decision_engine.py → DecisionEngine",
            "6_Alerts":           "alerts/alert_manager.py → SMS + Email + IoT",
            "7_Dashboard":        "modules/dashboard.py → Streamlit UI (this page)",
            "8_Database":         "database/db_manager.py → MongoDB / In-Memory",
            "9_Backend_API":      "api/backend_api.py → FastAPI REST endpoints",
        }
        for k, v in pipeline.items():
            st.markdown(f"- **{k.replace('_', ' ')}**: `{v}`")


if __name__ == "__main__":
    main()
