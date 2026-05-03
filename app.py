"""
app.py  —  Digital Farm Biosecurity Management Portal
======================================================
Run with:   streamlit run app.py
"""

import streamlit as st
import cv2
import numpy as np
import pandas as pd
import plotly.graph_objects as go
import plotly.express as px
import tempfile, os, sys, time, warnings
from pathlib import Path
from datetime import datetime

warnings.filterwarnings("ignore")

# ── Path setup ────────────────────────────────────────────────────────────────
ROOT = Path(__file__).parent
sys.path.insert(0, str(ROOT))
from pipelines.sensor_pipeline import (
    generate_synthetic_data, train_model, load_model,
    get_live_sensor_reading, predict_risk, append_to_history, load_history,
)
from pipelines.video_pipeline  import process_frame, process_video, extract_thumbnail
from pipelines.decision_engine import evaluate

# ── Page config ───────────────────────────────────────────────────────────────
st.set_page_config(
    page_title="FarmGuard AI — Biosecurity Portal",
    page_icon="🐔",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ── Custom CSS ────────────────────────────────────────────────────────────────
st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Syne:wght@400;600;800&family=JetBrains+Mono:wght@400;500&display=swap');

/* Root palette */
:root {
  --bg:        #0a0f1a;
  --surface:   #101828;
  --surface2:  #1a2438;
  --border:    #263048;
  --accent:    #00e5ff;
  --accent2:   #39ff14;
  --danger:    #ff3b3b;
  --warning:   #ff9800;
  --text:      #e2e8f0;
  --muted:     #64748b;
  --font-head: 'Syne', sans-serif;
  --font-mono: 'JetBrains Mono', monospace;
}

html, body, [class*="css"] {
  background-color: var(--bg) !important;
  color: var(--text) !important;
  font-family: var(--font-head);
}

/* Hide Streamlit chrome */
#MainMenu, footer, header { visibility: hidden; }
.stDeployButton { display:none; }

/* Sidebar */
section[data-testid="stSidebar"] {
  background: var(--surface) !important;
  border-right: 1px solid var(--border);
}

/* Metric cards */
div[data-testid="metric-container"] {
  background: var(--surface2);
  border: 1px solid var(--border);
  border-radius: 12px;
  padding: 16px 20px;
  box-shadow: 0 4px 24px rgba(0,229,255,0.05);
}
div[data-testid="metric-container"] label {
  color: var(--muted) !important;
  font-family: var(--font-mono) !important;
  font-size: 0.72rem !important;
  letter-spacing: 0.08em;
  text-transform: uppercase;
}
div[data-testid="metric-container"] [data-testid="stMetricValue"] {
  font-size: 1.9rem !important;
  font-weight: 800 !important;
  font-family: var(--font-head) !important;
}

/* Tabs */
div[data-baseweb="tab-list"] {
  background: var(--surface2);
  border-radius: 10px;
  border: 1px solid var(--border);
  gap: 4px;
  padding: 4px;
}
button[data-baseweb="tab"] {
  border-radius: 8px !important;
  font-family: var(--font-head) !important;
  font-weight: 600 !important;
  color: var(--muted) !important;
}
button[data-baseweb="tab"][aria-selected="true"] {
  background: var(--accent) !important;
  color: var(--bg) !important;
}

/* Buttons */
.stButton > button {
  background: linear-gradient(135deg, var(--accent), #0080ff) !important;
  color: #000 !important;
  border: none !important;
  border-radius: 8px !important;
  font-family: var(--font-head) !important;
  font-weight: 700 !important;
  letter-spacing: 0.04em;
  padding: 0.55rem 1.5rem !important;
  transition: opacity 0.15s;
}
.stButton > button:hover { opacity: 0.85; }

/* File uploader */
div[data-testid="stFileUploader"] {
  background: var(--surface2);
  border: 2px dashed var(--border);
  border-radius: 12px;
  padding: 16px;
}
div[data-testid="stFileUploader"]:hover {
  border-color: var(--accent);
}

/* Expander */
div[data-testid="stExpander"] {
  background: var(--surface2);
  border: 1px solid var(--border);
  border-radius: 10px;
}

/* Alert / info boxes */
.stAlert {
  border-radius: 10px !important;
  border: none !important;
}

/* Action card */
.action-card {
  background: var(--surface2);
  border-left: 4px solid var(--accent);
  border-radius: 0 10px 10px 0;
  padding: 14px 18px;
  margin-bottom: 10px;
  font-family: var(--font-head);
}
.action-card.critical { border-color: var(--danger); }
.action-card.warning  { border-color: var(--warning); }
.action-card.info     { border-color: var(--accent2); }
.action-title { font-weight: 700; font-size: 1rem; margin-bottom: 4px; }
.action-desc  { color: var(--muted); font-size: 0.85rem; line-height: 1.5; }

/* SOP steps */
.sop-step {
  background: var(--surface);
  border: 1px solid var(--border);
  border-radius: 8px;
  padding: 10px 16px;
  margin-bottom: 6px;
  font-family: var(--font-mono);
  font-size: 0.82rem;
  color: var(--text);
}

/* Logo header */
.portal-header {
  display: flex;
  align-items: center;
  gap: 16px;
  padding: 8px 0 24px;
  border-bottom: 1px solid var(--border);
  margin-bottom: 24px;
}
.portal-title { font-size: 1.9rem; font-weight: 800; letter-spacing: -0.02em; }
.portal-sub   { font-size: 0.82rem; color: var(--muted); font-family: var(--font-mono); }

/* Gauge-like risk badge */
.risk-badge {
  display: inline-block;
  padding: 6px 18px;
  border-radius: 50px;
  font-weight: 800;
  font-size: 1rem;
  letter-spacing: 0.06em;
}
.risk-high   { background: rgba(255,59,59,0.2);  color: #ff6b6b; border: 1px solid #ff3b3b; }
.risk-medium { background: rgba(255,152,0,0.2);  color: #ffb74d; border: 1px solid #ff9800; }
.risk-low    { background: rgba(57,255,20,0.15); color: #39ff14; border: 1px solid #39ff14; }

/* Sensor value display */
.sensor-grid { display: grid; grid-template-columns: 1fr 1fr; gap: 10px; }
.sensor-card {
  background: var(--surface);
  border: 1px solid var(--border);
  border-radius: 10px;
  padding: 14px;
  text-align: center;
}
.sensor-val  { font-size: 1.7rem; font-weight: 800; color: var(--accent); font-family: var(--font-mono); }
.sensor-name { font-size: 0.72rem; color: var(--muted); text-transform: uppercase; letter-spacing: 0.1em; }

/* Scrollbar */
::-webkit-scrollbar { width: 6px; }
::-webkit-scrollbar-track { background: var(--surface); }
::-webkit-scrollbar-thumb { background: var(--border); border-radius: 3px; }
</style>
""", unsafe_allow_html=True)


# ── Session state init ────────────────────────────────────────────────────────
def init_state():
    defaults = {
        "model":          None,
        "label_enc":      None,
        "model_trained":  False,
        "sensor_history": pd.DataFrame(),
        "last_sensor":    {},
        "last_risk":      "Low",
        "last_proba":     np.array([0.1, 0.8, 0.1]),
        "last_violations":[],
        "last_decision":  None,
        "video_results":  [],
        "processed_video":None,
        "alert_log":      [],
    }
    for k, v in defaults.items():
        if k not in st.session_state:
            st.session_state[k] = v

init_state()


# ── Ensure model is trained ───────────────────────────────────────────────────
@st.cache_resource(show_spinner=False)
def get_model():
    return load_model()


# ── Helpers ───────────────────────────────────────────────────────────────────
def risk_badge_html(risk: str) -> str:
    cls = {"High":"risk-high","Medium":"risk-medium","Low":"risk-low"}.get(risk,"risk-low")
    icon = {"High":"🚨","Medium":"⚠️","Low":"✅"}.get(risk,"✅")
    return f'<span class="risk-badge {cls}">{icon} {risk.upper()} RISK</span>'


def sensor_gauge(name: str, val: float, unit: str,
                 min_v: float, max_v: float,
                 warn: float, danger: float,
                 color: str = "#00e5ff") -> go.Figure:
    """Mini gauge chart for a sensor value."""
    # colour logic
    if val >= danger:    needle_col = "#ff3b3b"
    elif val >= warn:    needle_col = "#ff9800"
    else:                needle_col = "#39ff14"

    fig = go.Figure(go.Indicator(
        mode="gauge+number",
        value=val,
        number={"suffix": f" {unit}", "font": {"size": 22, "color": "#e2e8f0",
                                                "family": "JetBrains Mono"}},
        title={"text": name, "font": {"size": 13, "color": "#64748b",
                                       "family": "Syne"}},
        gauge={
            "axis":      {"range": [min_v, max_v], "tickcolor": "#64748b",
                          "tickfont": {"size": 9, "color": "#64748b"}},
            "bar":       {"color": needle_col, "thickness": 0.22},
            "bgcolor":   "#1a2438",
            "bordercolor": "#263048",
            "steps": [
                {"range": [min_v, warn],   "color": "rgba(57,255,20,0.08)"},
                {"range": [warn, danger],  "color": "rgba(255,152,0,0.12)"},
                {"range": [danger, max_v], "color": "rgba(255,59,59,0.15)"},
            ],
            "threshold": {
                "line": {"color": "#ff3b3b", "width": 2},
                "value": danger,
            },
        }
    ))
    fig.update_layout(
        height=180, margin=dict(l=20, r=20, t=30, b=0),
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor ="rgba(0,0,0,0)",
        font_color   ="#e2e8f0",
    )
    return fig


def history_chart(df: pd.DataFrame) -> go.Figure:
    """Line chart of sensor history."""
    if df.empty:
        fig = go.Figure()
        fig.update_layout(
            paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
            font_color="#64748b",
            annotations=[{"text":"No history yet","showarrow":False,
                           "font":{"size":14,"color":"#64748b"}}],
        )
        return fig

    fig = go.Figure()
    colours = {"temperature":"#ff9800","humidity":"#00e5ff",
               "ammonia_ppm":"#ff3b3b","movement_events":"#39ff14"}
    for col, clr in colours.items():
        if col in df.columns:
            fig.add_trace(go.Scatter(
                x=df.index, y=df[col], name=col.replace("_"," ").title(),
                line=dict(color=clr, width=1.5),
                mode="lines",
            ))

    fig.update_layout(
        height=260, margin=dict(l=0,r=0,t=10,b=0),
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor ="rgba(16,24,40,0.6)",
        legend=dict(orientation="h", y=-0.25,
                    font=dict(size=11, color="#64748b")),
        xaxis=dict(showgrid=False, color="#64748b"),
        yaxis=dict(showgrid=True, gridcolor="#1a2438", color="#64748b"),
        font_color="#e2e8f0",
    )
    return fig


def risk_donut(proba: np.ndarray, le) -> go.Figure:
    classes = list(le.classes_)   # alphabetical: High, Low, Medium
    colours = {"High":"#ff3b3b","Low":"#39ff14","Medium":"#ff9800"}
    clrs = [colours.get(c,"#64748b") for c in classes]
    fig = go.Figure(go.Pie(
        labels=classes, values=proba,
        hole=0.62,
        marker=dict(colors=clrs, line=dict(color="#0a0f1a", width=2)),
        textfont=dict(size=11, color="#e2e8f0"),
    ))
    fig.update_layout(
        height=200, margin=dict(l=0,r=0,t=0,b=0),
        paper_bgcolor="rgba(0,0,0,0)",
        showlegend=True,
        legend=dict(font=dict(size=10, color="#64748b"), orientation="h", y=-0.1),
        font_color="#e2e8f0",
    )
    return fig


# ── Sidebar ───────────────────────────────────────────────────────────────────
with st.sidebar:
    st.markdown("""
    <div style='text-align:center;padding:16px 0 24px'>
      <div style='font-size:2.5rem'>🐔</div>
      <div style='font-size:1.1rem;font-weight:800;color:#00e5ff'>FarmGuard AI</div>
      <div style='font-size:0.7rem;color:#64748b;font-family:JetBrains Mono'>
        Biosecurity Intelligence v2.0
      </div>
    </div>
    """, unsafe_allow_html=True)

    st.markdown("---")
    st.markdown("### ⚙️ System")

    if st.button("🔄 Retrain Risk Model", width='stretch'):
        with st.spinner("Training Random Forest on 2000 synthetic samples..."):
            df = generate_synthetic_data(n_samples=2000)
            model, le, report = train_model(df, save=True)
            st.session_state["model"]         = model
            st.session_state["label_enc"]     = le
            st.session_state["model_trained"] = True
        st.success("Model retrained!")
        with st.expander("Classification Report"):
            st.code(report)

    if st.button("📡 Refresh Sensor Data", width='stretch'):
        viol_count = len(st.session_state.get("last_violations", []))
        reading = get_live_sensor_reading(viol_count)
        model, le = get_model()
        risk, proba = predict_risk(reading, model, le)
        append_to_history(reading, risk)
        st.session_state["last_sensor"]    = reading
        st.session_state["last_risk"]      = risk
        st.session_state["last_proba"]     = proba
        st.session_state["sensor_history"] = load_history()
        st.rerun()

    st.markdown("---")
    st.markdown("### 🎛️ Detection Settings")
    conf_thresh = st.slider("Confidence threshold", 0.10, 0.80, 0.30, 0.05)
    frame_skip  = st.slider("Frame skip (speed)", 0, 5, 1)
    max_frames  = st.number_input("Max frames to process (0=all)", 0, 2000, 0, 50)

    st.markdown("---")
    st.markdown("### 📊 Quick Stats")
    hist = load_history(100)
    if not hist.empty and "risk_level" in hist.columns:
        vcounts = hist["risk_level"].value_counts()
        for lvl, col in [("High","#ff3b3b"),("Medium","#ff9800"),("Low","#39ff14")]:
            n = vcounts.get(lvl, 0)
            st.markdown(
                f"<div style='display:flex;justify-content:space-between;"
                f"align-items:center;margin:4px 0'>"
                f"<span style='color:{col};font-weight:700'>{lvl}</span>"
                f"<span style='color:#64748b;font-family:JetBrains Mono'>{n}</span>"
                f"</div>", unsafe_allow_html=True)


# ── Header ────────────────────────────────────────────────────────────────────
st.markdown("""
<div class="portal-header">
  <div style="font-size:2.4rem">🐔</div>
  <div>
    <div class="portal-title">FarmGuard AI — Biosecurity Management Portal</div>
    <div class="portal-sub">PPE Compliance · Outbreak Risk Prediction · Decision Engine · Real-time Monitoring</div>
  </div>
</div>
""", unsafe_allow_html=True)

# ── Top KPI row ───────────────────────────────────────────────────────────────
last_sensor   = st.session_state["last_sensor"]
last_risk     = st.session_state["last_risk"]
last_viol     = st.session_state["last_violations"]
video_results = st.session_state["video_results"]

kpi1, kpi2, kpi3, kpi4 = st.columns(4)
with kpi1:
    st.metric("🌡️ Temperature",
              f"{last_sensor.get('temperature', '--')} °C",
              delta=None)
with kpi2:
    st.metric("💧 Humidity",
              f"{last_sensor.get('humidity', '--')} %")
with kpi3:
    st.metric("💨 Ammonia",
              f"{last_sensor.get('ammonia_ppm', '--')} ppm")
with kpi4:
    total_viol = sum(r.violation_count for r in video_results)
    st.metric("⚠️ PPE Violations",
              str(total_viol) if video_results else str(len(last_viol)))

st.markdown("<div style='height:20px'></div>", unsafe_allow_html=True)

# ── Main tabs ─────────────────────────────────────────────────────────────────
tab_video, tab_sensor, tab_alerts, tab_sop, tab_history = st.tabs([
    "📹 Video Analysis",
    "📡 Live Sensors",
    "🚨 Alerts & Decisions",
    "📋 SOP Actions",
    "📈 History & Analytics",
])

# ══════════════════════════════════════════════════════════════════════════════
# TAB 1 — VIDEO ANALYSIS
# ══════════════════════════════════════════════════════════════════════════════
with tab_video:
    st.markdown("### Upload Farm Video for PPE Analysis")
    st.markdown(
        "<span style='color:#64748b;font-size:0.85rem'>"
        "Supports MP4, AVI, MOV. Detects gloves, helmets, vests, masks per person."
        "</span>", unsafe_allow_html=True)

    uploaded = st.file_uploader(
        "Drop video here or click to browse",
        type=["mp4","avi","mov","mkv"],
        label_visibility="collapsed",
    )

    if uploaded:
        # Save to temp file
        suffix = Path(uploaded.name).suffix
        tmp_in  = tempfile.NamedTemporaryFile(delete=False, suffix=suffix)
        tmp_out = tempfile.NamedTemporaryFile(delete=False, suffix=".mp4")
        tmp_in.write(uploaded.read()); tmp_in.flush()
        tmp_in_path  = tmp_in.name
        tmp_out_path = tmp_out.name
        tmp_in.close(); tmp_out.close()

        # Preview thumbnail
        thumb = extract_thumbnail(tmp_in_path, 0)
        if thumb is not None:
            thumb_rgb = cv2.cvtColor(thumb, cv2.COLOR_BGR2RGB)
            col_prev, col_info = st.columns([2, 1])
            with col_prev:
                st.image(thumb_rgb, caption="First frame preview", width='stretch')
            with col_info:
                cap_tmp = cv2.VideoCapture(tmp_in_path)
                vfps    = cap_tmp.get(cv2.CAP_PROP_FPS)
                vtot    = int(cap_tmp.get(cv2.CAP_PROP_FRAME_COUNT))
                vw      = int(cap_tmp.get(cv2.CAP_PROP_FRAME_WIDTH))
                vh      = int(cap_tmp.get(cv2.CAP_PROP_FRAME_HEIGHT))
                cap_tmp.release()
                st.markdown(f"""
                <div style='background:#1a2438;border:1px solid #263048;
                     border-radius:10px;padding:18px;font-family:JetBrains Mono;
                     font-size:0.82rem;color:#64748b;line-height:2'>
                  <b style='color:#e2e8f0'>Video Info</b><br>
                  📐 Resolution: {vw}×{vh}<br>
                  🎞️ FPS: {vfps:.1f}<br>
                  🔢 Frames: {vtot}<br>
                  ⏱️ Duration: {vtot/max(vfps,1):.1f}s<br>
                  📁 Size: {uploaded.size/1e6:.1f} MB
                </div>
                """, unsafe_allow_html=True)

        col_run, col_demo = st.columns([1, 1])
        with col_run:
            run_btn = st.button("▶ Run PPE Detection", width='stretch')
        with col_demo:
            st.info("💡 Tip: Use `--skip 2` mode (sidebar) for faster processing of long videos.")

        if run_btn:
            prog_bar  = st.progress(0.0)
            stat_text = st.empty()

            def progress_cb(frac, msg):
                prog_bar.progress(min(frac, 1.0))
                stat_text.markdown(
                    f"<span style='color:#64748b;font-family:JetBrains Mono;font-size:0.8rem'>"
                    f"⚙ {msg}</span>", unsafe_allow_html=True)

            with st.spinner("Processing video..."):
                results = process_video(
                    tmp_in_path, tmp_out_path,
                    progress_callback=progress_cb,
                    max_frames=int(max_frames) if max_frames > 0 else 0,
                    skip=int(frame_skip),
                )

            st.session_state["video_results"]   = results
            st.session_state["processed_video"] = tmp_out_path
            # Update violation state for decision engine
            all_miss = []
            for r in results:
                all_miss.extend(r.violations)
            st.session_state["last_violations"] = list(set(all_miss))

            prog_bar.progress(1.0)
            stat_text.empty()

            # Summary stats
            total_viol2 = sum(r.violation_count for r in results)
            n_high   = sum(1 for r in results if r.risk_level == "High")
            n_medium = sum(1 for r in results if r.risk_level == "Medium")
            n_low    = sum(1 for r in results if r.risk_level == "Low")

            st.success(f"✅ Processed {len(results)} frames — "
                       f"{total_viol2} total violations | "
                       f"🔴 {n_high} HIGH | 🟠 {n_medium} MEDIUM | 🟢 {n_low} LOW")

        # Show output video
        if st.session_state["processed_video"] and os.path.exists(st.session_state["processed_video"]):
            st.markdown("#### 🎬 Labeled Output Video")
            with open(st.session_state["processed_video"], "rb") as f:
                video_bytes = f.read()
            st.video(video_bytes)
            st.download_button(
                "⬇ Download Labeled Video",
                data=video_bytes,
                file_name="ppe_labeled_output.mp4",
                mime="video/mp4",
                width='stretch',
            )

        # Frame-by-frame table
        if st.session_state["video_results"]:
            st.markdown("#### 📊 Per-Frame Results")
            df_r = pd.DataFrame([r.to_dict() for r in st.session_state["video_results"]])
            # Colour-code risk column
            def colour_risk(val):
                c = {"High":"#ff3b3b","Medium":"#ff9800","Low":"#39ff14"}.get(val,"#64748b")
                return f"color: {c}; font-weight: bold"
            st.dataframe(
                df_r.style.map(colour_risk, subset=["risk_level"]),
                 width='stretch',
                height=300,
            )
            csv = df_r.to_csv(index=False).encode()
            st.download_button("⬇ Download CSV Report", csv,
                               "ppe_report.csv", "text/csv")
    else:
        # Placeholder
        st.markdown("""
        <div style='border:2px dashed #263048;border-radius:16px;padding:60px;
             text-align:center;color:#64748b;margin-top:16px'>
          <div style='font-size:3rem'>📹</div>
          <div style='font-size:1.1rem;font-weight:600;margin:8px 0'>
            Upload a farm video to begin PPE analysis
          </div>
          <div style='font-size:0.82rem'>
            MP4 · AVI · MOV · MKV — any resolution
          </div>
        </div>
        """, unsafe_allow_html=True)


# ══════════════════════════════════════════════════════════════════════════════
# TAB 2 — LIVE SENSORS
# ══════════════════════════════════════════════════════════════════════════════
with tab_sensor:
    st.markdown("### 📡 Environmental Sensor Dashboard")

    col_ref, col_auto = st.columns([1, 3])
    with col_ref:
        if st.button("🔄 Get New Reading", width='stretch'):
            viol_count = len(st.session_state.get("last_violations", []))
            reading = get_live_sensor_reading(viol_count)
            model, le = get_model()
            risk, proba = predict_risk(reading, model, le)
            append_to_history(reading, risk)
            st.session_state.update({
                "last_sensor":    reading,
                "last_risk":      risk,
                "last_proba":     proba,
                "sensor_history": load_history(),
            })
            st.rerun()

    sensor = st.session_state["last_sensor"]
    risk   = st.session_state["last_risk"]
    proba  = st.session_state["last_proba"]

    if not sensor:
        st.info("Click 'Get New Reading' to fetch the first sensor snapshot.")
    else:
        # Risk badge
        st.markdown(
            f"<div style='margin:10px 0 20px'>"
            f"<b style='color:#64748b;font-family:JetBrains Mono;font-size:0.75rem'>ML OUTBREAK RISK &nbsp;</b>"
            f"{risk_badge_html(risk)}"
            f"</div>", unsafe_allow_html=True)

        g1, g2, g3, g4 = st.columns(4)
        with g1:
            st.plotly_chart(sensor_gauge("Temperature", 
                sensor.get("temperature",25), "°C", 0, 45, 28, 33),
                width='stretch', config={"displayModeBar":False})
        with g2:
            st.plotly_chart(sensor_gauge("Humidity", sensor.get("humidity",60), "%", 30, 100, 70, 80),
                width='stretch', config={"displayModeBar":False})
        with g3:
            st.plotly_chart(sensor_gauge("Ammonia", sensor.get("ammonia_ppm",5), "ppm", 0, 50, 15, 25), # (sensor_gauge("Ammonia","ppm",
            #     sensor.get("ammonia_ppm",5),0,50,15,25),
                width='stretch', config={"displayModeBar":False})
        with g4:
            st.plotly_chart(sensor_gauge("Movement", sensor.get("movement_events",20), "ev/h", 0, 80, 40, 60),
            #     sensor.get("movement_events",20),0,80,40,60),
                width='stretch', config={"displayModeBar":False})

        col_donut, col_raw = st.columns([1, 2])
        with col_donut:
            st.markdown("##### Risk Probability")
            try:
                _, le = get_model()
                st.plotly_chart(risk_donut(proba, le),
                                width='stretch',
                                config={"displayModeBar":False})
            except Exception:
                st.write(f"Risk: {risk}")

        with col_raw:
            st.markdown("##### Raw Sensor Values")
            sensor_display = {k: v for k, v in sensor.items()
                              if k not in ("timestamp","hour","risk_level")}
            df_s = pd.DataFrame([sensor_display]).T
            df_s.columns = ["Value"]
            df_s.index.name = "Sensor"
            st.dataframe(df_s, width='stretch')
            st.caption(f"⏱ Recorded at: {sensor.get('timestamp','--')}")

        # History chart
        st.markdown("##### 📈 Sensor History (last 200 readings)")
        hist_df = st.session_state.get("sensor_history", pd.DataFrame())
        if hist_df.empty:
            hist_df = load_history()
            st.session_state["sensor_history"] = hist_df
        st.plotly_chart(history_chart(hist_df),
                        width='stretch',
                        key="history_chart_sensor",
                        config={"displayModeBar":False})


# ══════════════════════════════════════════════════════════════════════════════
# TAB 3 — ALERTS & DECISIONS
# ══════════════════════════════════════════════════════════════════════════════
with tab_alerts:
    st.markdown("### 🚨 Decision Engine — Real-time Alerts")

    col_eval, _ = st.columns([1, 3])
    with col_eval:
        if st.button("⚡ Evaluate Current State", width='stretch'):
            sensor  = st.session_state["last_sensor"] or get_live_sensor_reading(0)
            viols   = st.session_state["last_violations"]
            ml_risk = st.session_state["last_risk"]
            decision = evaluate(viols, sensor, ml_risk)
            st.session_state["last_decision"] = decision
            # Log to alert log
            ts = datetime.now().strftime("%H:%M:%S")
            for a in decision.actions:
                if a.severity != "info":
                    st.session_state["alert_log"].append({
                        "time":     ts,
                        "severity": a.severity,
                        "title":    a.title,
                        "risk":     decision.overall_risk,
                    })
            st.rerun()

    decision = st.session_state.get("last_decision")

    if decision is None:
        st.info("Click 'Evaluate Current State' to run the decision engine.")
    else:
        st.markdown(
            f"<div style='padding:16px;background:#1a2438;border-radius:12px;"
            f"border:1px solid #263048;margin-bottom:20px'>"
            f"<b style='color:#64748b;font-size:0.75rem;font-family:JetBrains Mono'>SYSTEM ASSESSMENT</b><br>"
            f"<span style='font-size:1.05rem'>{decision.summary}</span>"
            f"</div>", unsafe_allow_html=True)

        st.markdown("#### 🔔 Active Actions")
        for action in decision.actions:
            cls = action.severity
            st.markdown(f"""
            <div class="action-card {cls}">
              <div class="action-title">{action.icon} {action.title}
                <span style='float:right;font-size:0.72rem;color:#64748b;
                  font-family:JetBrains Mono'>{action.triggered_at}</span>
              </div>
              <div class="action-desc">{action.description}</div>
            </div>
            """, unsafe_allow_html=True)

        # Alert log
        if st.session_state["alert_log"]:
            st.markdown("#### 📋 Alert Log (this session)")
            df_log = pd.DataFrame(st.session_state["alert_log"])
            st.dataframe(df_log, width='stretch', height=200)
            if st.button("🗑 Clear Log"):
                st.session_state["alert_log"] = []
                st.rerun()


# ══════════════════════════════════════════════════════════════════════════════
# TAB 4 — SOP ACTIONS
# ══════════════════════════════════════════════════════════════════════════════
with tab_sop:
    st.markdown("### 📋 Standard Operating Procedures")
    st.markdown(
        "<span style='color:#64748b;font-size:0.85rem'>"
        "Context-aware SOP steps generated by the decision engine based on current alerts."
        "</span>", unsafe_allow_html=True)

    decision = st.session_state.get("last_decision")

    if decision is None:
        # Show general SOP
        st.info("Run the decision engine in the Alerts tab to get context-specific SOP steps.")
        st.markdown("#### General Biosecurity SOP")
        general_steps = [
            "1. All personnel must don full PPE before entering biosecure zones (gloves, mask, helmet, vest).",
            "2. Conduct zone inspection every 30 minutes. Log observations in Register BS-01.",
            "3. Monitor ammonia levels hourly. Threshold: warn >15 ppm, action >25 ppm.",
            "4. Temperature alert: >28°C warn, >32°C immediate action. Check ventilation.",
            "5. Any PPE violation must be logged and reported to biosecurity officer within 15 minutes.",
            "6. Maintain visitor log. All visitors must sign Form VIS-01 before entry.",
            "7. Sanitize hands and boots at all entry/exit points.",
            "8. Report any unusual animal behavior or mortality to veterinarian immediately.",
        ]
        for step in general_steps:
            st.markdown(f'<div class="sop-step">{step}</div>', unsafe_allow_html=True)
    else:
        st.markdown(
            f"<div style='margin-bottom:16px'>"
            f"{risk_badge_html(decision.overall_risk)} &nbsp; "
            f"<span style='color:#64748b;font-size:0.82rem'>"
            f"Generated {datetime.now().strftime('%H:%M:%S')}</span>"
            f"</div>", unsafe_allow_html=True)

        st.markdown(f"#### Context: {decision.summary}")

        for step in decision.sop_steps:
            st.markdown(f'<div class="sop-step">📌 {step}</div>', unsafe_allow_html=True)

        st.markdown("<br>", unsafe_allow_html=True)
        sop_text = "\n".join(f"• {s}" for s in decision.sop_steps)
        st.download_button(
            "⬇ Download SOP as Text",
            data=sop_text.encode(),
            file_name=f"sop_{datetime.now().strftime('%Y%m%d_%H%M')}.txt",
            mime="text/plain",
        )


# ══════════════════════════════════════════════════════════════════════════════
# TAB 5 — HISTORY & ANALYTICS
# ══════════════════════════════════════════════════════════════════════════════
with tab_history:
    st.markdown("### 📈 Sensor History & Analytics")

    hist = load_history(500)
    if hist.empty:
        st.info("No history yet. Use 'Refresh Sensor Data' in the sidebar or run the sensor tab.")
    else:
        # Risk distribution pie
        col_pie, col_line = st.columns([1, 2])
        with col_pie:
            st.markdown("##### Risk Distribution")
            rc = hist["risk_level"].value_counts().reset_index()
            rc.columns = ["risk_level","count"]
            colors = {"High":"#ff3b3b","Medium":"#ff9800","Low":"#39ff14"}
            clrs   = [colors.get(r,"#64748b") for r in rc["risk_level"]]
            fig_pie = px.pie(rc, names="risk_level", values="count",
                             color="risk_level",
                             color_discrete_map=colors,
                             hole=0.5)
            fig_pie.update_layout(
                height=240, margin=dict(l=0,r=0,t=0,b=0),
                paper_bgcolor="rgba(0,0,0,0)",
                font_color="#e2e8f0",
                legend=dict(font=dict(size=11)),
            )
            st.plotly_chart(fig_pie, width='stretch',
                            config={"displayModeBar":False})

        with col_line:
            st.markdown("##### All Sensor Trends")
            st.plotly_chart(history_chart(hist),
                            width='stretch',
                            key="history_chart_analytics",
                            config={"displayModeBar":False})

        # Correlation heatmap
        st.markdown("##### Sensor Correlation Matrix")
        numeric_cols = [c for c in ["temperature","humidity","ammonia_ppm",
                                     "movement_events","ppe_violations"]
                        if c in hist.columns]
        if len(numeric_cols) >= 2:
            corr = hist[numeric_cols].corr()
            fig_heat = go.Figure(go.Heatmap(
                z=corr.values,
                x=corr.columns,
                y=corr.index,
                colorscale="RdBu_r",
                zmid=0,
                text=corr.round(2).values,
                texttemplate="%{text}",
                showscale=True,
            ))
            fig_heat.update_layout(
                height=300, margin=dict(l=0,r=0,t=0,b=0),
                paper_bgcolor="rgba(0,0,0,0)",
                plot_bgcolor ="rgba(16,24,40,0.6)",
                font_color   ="#e2e8f0",
                xaxis=dict(color="#64748b"),
                yaxis=dict(color="#64748b"),
            )
            st.plotly_chart(fig_heat, width='stretch',
                            config={"displayModeBar":False})

        st.markdown("##### Raw History Table")
        st.dataframe(hist.tail(100), width='stretch', height=280)
        csv = hist.to_csv(index=False).encode()
        st.download_button("⬇ Download History CSV", csv,
                           "sensor_history.csv","text/csv")


# ── Footer ────────────────────────────────────────────────────────────────────
st.markdown("""
<div style='margin-top:40px;padding:20px 0;border-top:1px solid #263048;
     text-align:center;color:#263048;font-family:JetBrains Mono;font-size:0.72rem'>
  FarmGuard AI · Biosecurity Management Portal · Built with YOLOv8 + Random Forest + Streamlit
</div>
""", unsafe_allow_html=True)
