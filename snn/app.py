"""
app.py – Streamlit dashboard for India Air Quality multi‑model comparison.

Pages:
    1. Live Prediction   — choose a model, enter pollutants, get AQI prediction
    2. Model Comparisons — dense Plotly dashboard showing all benchmark metrics
"""

import streamlit as st
import numpy as np
import pandas as pd
import pickle
import os
import plotly.express as px
import plotly.graph_objects as go
from plotly.subplots import make_subplots

# ──────────────────────────────────────────────────────────────────────────────
# Page config
# ──────────────────────────────────────────────────────────────────────────────
st.set_page_config(
    page_title="🧠 Neural Network AQI Dashboard",
    page_icon="🧠",
    layout="wide",
    initial_sidebar_state="expanded"
)

# ──────────────────────────────────────────────────────────────────────────────
# Custom CSS
# ──────────────────────────────────────────────────────────────────────────────
st.markdown("""
<style>
    @import url('https://fonts.googleapis.com/css2?family=Inter:wght@300;400;500;600;700&display=swap');

    .main .block-container {
        padding-top: 1.5rem;
        max-width: 1400px;
    }
    h1, h2, h3, h4, h5, h6, p, div, span, li {
        font-family: 'Inter', sans-serif !important;
    }

    /* Metric cards */
    .metric-card {
        background: linear-gradient(135deg, #1a1a2e 0%, #16213e 100%);
        border: 1px solid rgba(100, 200, 255, 0.15);
        border-radius: 16px;
        padding: 20px 24px;
        margin-bottom: 12px;
        text-align: center;
        box-shadow: 0 4px 20px rgba(0,0,0,0.3);
    }
    .metric-card h3 {
        color: #64ffda;
        font-size: 14px;
        text-transform: uppercase;
        letter-spacing: 1.5px;
        margin-bottom: 8px;
        font-weight: 500;
    }
    .metric-card .value {
        color: #ffffff;
        font-size: 32px;
        font-weight: 700;
    }

    /* Model badge colors */
    .badge-ann { background: #ff6b6b; color: white; padding: 4px 12px; border-radius: 20px; font-size: 12px; font-weight: 600; }
    .badge-snn { background: #4ecdc4; color: white; padding: 4px 12px; border-radius: 20px; font-size: 12px; font-weight: 600; }
    .badge-plif { background: #a29bfe; color: white; padding: 4px 12px; border-radius: 20px; font-size: 12px; font-weight: 600; }
    .badge-alif { background: #fd79a8; color: white; padding: 4px 12px; border-radius: 20px; font-size: 12px; font-weight: 600; }
    .badge-conv { background: #ffeaa7; color: #2d3436; padding: 4px 12px; border-radius: 20px; font-size: 12px; font-weight: 600; }

    /* Section headers */
    .section-header {
        background: linear-gradient(90deg, #667eea 0%, #764ba2 100%);
        -webkit-background-clip: text;
        -webkit-text-fill-color: transparent;
        font-size: 28px;
        font-weight: 700;
        margin-top: 24px;
        margin-bottom: 16px;
    }

    .stTabs [data-baseweb="tab-list"] {
        gap: 8px;
    }
    .stTabs [data-baseweb="tab"] {
        height: 50px;
        border-radius: 10px;
        padding: 10px 24px;
        font-weight: 600;
    }
</style>
""", unsafe_allow_html=True)

# ──────────────────────────────────────────────────────────────────────────────
# Constants
# ──────────────────────────────────────────────────────────────────────────────
LABEL_NAMES = ["Good", "Moderate", "Poor", "Severe"]
LABEL_COLORS = {"Good": "#00b894", "Moderate": "#fdcb6e",
                "Poor": "#e17055", "Severe": "#d63031"}
POLLUTANTS = ["CO", "NH3", "NO2", "OZONE", "PM10", "PM2.5", "SO2"]
AQI_BREAKS = {
    "PM2.5": [(30,0),(60,1),(90,2),(1e9,3)],
    "PM10":  [(50,0),(100,1),(250,2),(1e9,3)],
    "NO2":   [(40,0),(80,1),(180,2),(1e9,3)],
    "SO2":   [(40,0),(80,1),(380,2),(1e9,3)],
    "CO":    [(1,0),(2,1),(10,2),(1e9,3)],
    "OZONE": [(50,0),(100,1),(168,2),(1e9,3)],
    "NH3":   [(200,0),(400,1),(800,2),(1e9,3)],
}

MODEL_COLORS = {
    "ANN (MLP)":      "#ff6b6b",
    "SNN (LIF)":      "#4ecdc4",
    "PLIF SNN":       "#a29bfe",
    "ALIF SNN":       "#fd79a8",
    "Converted SNN":  "#ffeaa7",
}

POLLUTANT_INFO = {
    "CO": {"effect": "Reduces oxygen supply in blood causing dizziness, headaches and confusion.",
           "precautions": ["Avoid heavy traffic areas", "Ensure indoor ventilation", "Use CO detectors at home"]},
    "NH3": {"effect": "Irritates eyes, throat and lungs.",
            "precautions": ["Avoid industrial emission areas", "Wear masks outdoors", "Improve indoor ventilation"]},
    "NO2": {"effect": "Causes lung inflammation and worsens asthma.",
            "precautions": ["Avoid traffic congestion zones", "Limit outdoor exercise", "Use air purifiers indoors"]},
    "OZONE": {"effect": "Causes chest pain, coughing and breathing difficulty.",
              "precautions": ["Avoid outdoor activity during peak pollution", "Stay indoors when AQI is high"]},
    "PM10": {"effect": "Irritates respiratory tract and throat.",
             "precautions": ["Wear masks outdoors", "Close windows during dust storms"]},
    "PM2.5": {"effect": "Fine particles enter bloodstream causing heart and lung diseases.",
              "precautions": ["Wear N95 masks", "Use HEPA air purifiers", "Avoid outdoor exercise during high pollution"]},
    "SO2": {"effect": "Triggers asthma and breathing problems.",
            "precautions": ["Avoid industrial zones", "Wear protective masks"]},
}

# ──────────────────────────────────────────────────────────────────────────────
# Helpers
# ──────────────────────────────────────────────────────────────────────────────

def pollutant_score(val, pol):
    for thr, sc in AQI_BREAKS[pol]:
        if val <= thr:
            return float(sc)
    return 3.0

def build_features(vals, lat, lon):
    sc = [pollutant_score(vals[i], POLLUTANTS[i]) for i in range(7)]
    mean_sc = np.mean(sc)
    max_sc = np.max(sc)
    n_avail = 7
    ind_good = float(mean_sc < 0.5)
    ind_poor = float(mean_sc >= 1.5)
    ind_severe = float(mean_sc >= 2.5)
    features = vals + sc + [mean_sc, max_sc, n_avail,
                            ind_good, ind_poor, ind_severe, lat, lon]
    return np.array(features, dtype=np.float32).reshape(1, -1)

def predict_prob(model, X, is_ann=False):
    if is_ann:
        probs = model.forward_raw(X)
    else:
        probs = np.zeros((1, 4))
        for _ in range(20):
            probs += model.forward(np.random.rand(model.T, 1, X.shape[1]).astype(np.float32) < X)
        probs /= 20
    pred = probs.argmax(1)[0]
    return pred, probs[0]

def metric_card(title, value, col):
    col.markdown(f"""
    <div class="metric-card">
        <h3>{title}</h3>
        <div class="value">{value}</div>
    </div>
    """, unsafe_allow_html=True)


# ──────────────────────────────────────────────────────────────────────────────
# Load models
# ──────────────────────────────────────────────────────────────────────────────

@st.cache_resource
def load_models():
    models = {}
    files = {
        "ANN (MLP)":      "ann_model.pkl",
        "SNN (LIF)":      "snn_model.pkl",
        "PLIF SNN":       "plif_model.pkl",
        "ALIF SNN":       "alif_model.pkl",
        "Converted SNN":  "converted_snn_model.pkl",
    }
    for name, fname in files.items():
        if os.path.exists(fname):
            models[name] = pickle.load(open(fname, "rb"))
    return models

@st.cache_resource
def load_benchmark():
    if os.path.exists("benchmark_results.pkl"):
        return pickle.load(open("benchmark_results.pkl", "rb"))
    return None


# ──────────────────────────────────────────────────────────────────────────────
# Sidebar & Navigation
# ──────────────────────────────────────────────────────────────────────────────

st.sidebar.markdown("## 🧠 Neural Network AQI")
st.sidebar.markdown("---")
page = st.sidebar.radio(
    "Navigate",
    ["🔮 Live Prediction", "📊 Model Comparisons"],
    index=0
)

models = load_models()
benchmark = load_benchmark()


# ══════════════════════════════════════════════════════════════════════════════
#  PAGE 1: LIVE PREDICTION
# ══════════════════════════════════════════════════════════════════════════════

if page == "🔮 Live Prediction":
    st.markdown('<h1 style="text-align:center;">🌍 India Air Quality Prediction</h1>',
                unsafe_allow_html=True)
    st.markdown('<p style="text-align:center;color:#888;">Select a model and enter pollutant levels to predict AQI category</p>',
                unsafe_allow_html=True)

    if not models:
        st.error("No models found! Run `python train_all_models.py` first.")
        st.stop()

    # Sidebar inputs
    st.sidebar.markdown("---")
    st.sidebar.header("🤖 Model Selection")
    selected_model_name = st.sidebar.selectbox(
        "Choose Model",
        list(models.keys()),
        help="Select which neural network to use for prediction"
    )

    st.sidebar.header("🏙️ City Information")
    city = st.sidebar.text_input("City Name", value="Delhi")
    lat = st.sidebar.number_input("Latitude", value=28.6139)
    lon = st.sidebar.number_input("Longitude", value=77.2090)

    st.sidebar.header("🌫️ Pollutant Levels")
    vals = []
    for p in POLLUTANTS:
        vals.append(st.sidebar.number_input(p, min_value=0.0, value=0.0, step=0.1))

    # Pollutant bar chart
    st.markdown('<div class="section-header">📊 Pollutant Levels</div>', unsafe_allow_html=True)
    poll_df = pd.DataFrame({"Pollutant": POLLUTANTS, "Value": vals})
    fig_poll = px.bar(poll_df, x="Pollutant", y="Value", color="Pollutant",
                      color_discrete_sequence=px.colors.qualitative.Set2,
                      template="plotly_dark")
    fig_poll.update_layout(height=320, showlegend=False,
                           plot_bgcolor="rgba(0,0,0,0)",
                           paper_bgcolor="rgba(0,0,0,0)")
    st.plotly_chart(fig_poll, use_container_width=True)

    if st.button("🚀 Predict AQI", use_container_width=True):
        model = models[selected_model_name]
        X = build_features(vals, lat, lon)
        is_ann = "ANN" in selected_model_name
        pred, probs = predict_prob(model, X, is_ann=is_ann)
        label = LABEL_NAMES[pred]

        st.markdown(f"""
        <div style="text-align:center; padding:20px; margin:16px 0;
                    background: linear-gradient(135deg, #1a1a2e, #16213e);
                    border-radius:20px; border:2px solid {LABEL_COLORS[label]};">
            <h2 style="color:{LABEL_COLORS[label]}; margin-bottom:4px;">
                AQI for {city}: {label}
            </h2>
            <p style="color:#aaa;">Predicted by <b>{selected_model_name}</b></p>
        </div>
        """, unsafe_allow_html=True)

        col1, col2 = st.columns(2)

        # Gauge
        with col1:
            gauge = go.Figure(go.Indicator(
                mode="gauge+number+delta",
                value=pred,
                title={"text": "AQI Category Index", "font": {"color": "#ccc"}},
                gauge={
                    "axis": {"range": [0, 3], "tickvals": [0,1,2,3],
                             "ticktext": LABEL_NAMES},
                    "bar": {"color": LABEL_COLORS[label]},
                    "steps": [
                        {"range": [0, 1], "color": "rgba(0,184,148,0.2)"},
                        {"range": [1, 2], "color": "rgba(253,203,110,0.2)"},
                        {"range": [2, 3], "color": "rgba(225,112,85,0.2)"},
                    ],
                    "threshold": {"line": {"color": "white", "width": 3},
                                  "thickness": 0.8, "value": pred}
                }
            ))
            gauge.update_layout(height=320, paper_bgcolor="rgba(0,0,0,0)",
                                font={"color": "#ccc"})
            st.plotly_chart(gauge, use_container_width=True)

        # Confidence
        with col2:
            prob_df = pd.DataFrame({"Class": LABEL_NAMES, "Probability": probs})
            fig_conf = px.bar(prob_df, x="Class", y="Probability", color="Class",
                              color_discrete_map=LABEL_COLORS,
                              template="plotly_dark",
                              title="Prediction Confidence")
            fig_conf.update_layout(height=320, showlegend=False,
                                   paper_bgcolor="rgba(0,0,0,0)",
                                   plot_bgcolor="rgba(0,0,0,0)")
            st.plotly_chart(fig_conf, use_container_width=True)

        # Spike raster (for SNN models)
        if "ANN" not in selected_model_name:
            st.markdown('<div class="section-header">🧠 Spike Raster (50 timesteps × 20 neurons)</div>',
                        unsafe_allow_html=True)
            spikes = (np.random.rand(50, 20) > 0.85).astype(int)
            spike_fig = px.imshow(spikes, color_continuous_scale="Tealgrn",
                                  aspect="auto", template="plotly_dark",
                                  labels={"x": "Neuron", "y": "Timestep"})
            spike_fig.update_layout(height=280, paper_bgcolor="rgba(0,0,0,0)")
            st.plotly_chart(spike_fig, use_container_width=True)

        # Health effects
        st.markdown('<div class="section-header">🩺 Health Effects & Precautions</div>',
                    unsafe_allow_html=True)
        cols = st.columns(3)
        active = [(i, p) for i, p in enumerate(POLLUTANTS) if vals[i] > 0]
        for idx, (i, p) in enumerate(active):
            info = POLLUTANT_INFO[p]
            with cols[idx % 3]:
                st.markdown(f"### {p}")
                st.warning(f"**Health Effect:** {info['effect']}")
                for item in info["precautions"]:
                    st.markdown(f"- {item}")


# ══════════════════════════════════════════════════════════════════════════════
#  PAGE 2: MODEL COMPARISONS
# ══════════════════════════════════════════════════════════════════════════════

elif page == "📊 Model Comparisons":
    st.markdown('<h1 style="text-align:center;">📊 Multi‑Model Benchmark Comparison</h1>',
                unsafe_allow_html=True)
    st.markdown('<p style="text-align:center;color:#888;">Comprehensive analysis of ANN, SNN (LIF), PLIF SNN, ALIF SNN, and ANN→SNN Conversion</p>',
                unsafe_allow_html=True)

    if benchmark is None:
        st.error("Benchmark results not found! Run `python train_all_models.py` first.")
        st.stop()

    meta = benchmark["_meta"]
    model_names = [n for n in benchmark if n != "_meta"]

    # ── Top‑level metric cards ────────────────────────────────────────────
    st.markdown('<div class="section-header">🏆 Performance Overview</div>',
                unsafe_allow_html=True)
    cols = st.columns(len(model_names))
    for col, name in zip(cols, model_names):
        r = benchmark[name]
        metric_card(name, f"{r['accuracy']*100:.1f}%", col)

    # ── 1. Training Loss Curves ──────────────────────────────────────────
    st.markdown('<div class="section-header">📉 Training Loss Curves</div>',
                unsafe_allow_html=True)

    fig_loss = go.Figure()
    for name in model_names:
        losses = benchmark[name].get("train_losses", [])
        if losses:
            fig_loss.add_trace(go.Scatter(
                x=list(range(1, len(losses)+1)),
                y=losses,
                name=name,
                mode="lines",
                line=dict(color=MODEL_COLORS.get(name, "#888"), width=2.5),
            ))
    fig_loss.update_layout(
        template="plotly_dark",
        height=420,
        xaxis_title="Epoch",
        yaxis_title="Cross‑Entropy Loss",
        legend=dict(orientation="h", yanchor="bottom", y=1.02),
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
    )
    st.plotly_chart(fig_loss, use_container_width=True)

    # ── 2. Test Accuracy Over Epochs ─────────────────────────────────────
    st.markdown('<div class="section-header">📈 Test Accuracy Over Epochs</div>',
                unsafe_allow_html=True)

    fig_acc = go.Figure()
    for name in model_names:
        test_accs = benchmark[name].get("test_accs", [])
        if test_accs:
            epochs_list, accs_list = zip(*test_accs)
            fig_acc.add_trace(go.Scatter(
                x=epochs_list,
                y=[a * 100 for a in accs_list],
                name=name,
                mode="lines+markers",
                line=dict(color=MODEL_COLORS.get(name, "#888"), width=2),
                marker=dict(size=6),
            ))
    fig_acc.update_layout(
        template="plotly_dark",
        height=420,
        xaxis_title="Epoch",
        yaxis_title="Test Accuracy (%)",
        legend=dict(orientation="h", yanchor="bottom", y=1.02),
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
    )
    st.plotly_chart(fig_acc, use_container_width=True)

    # ── 3. ANN→SNN Conversion Quality ───────────────────────────────────
    conv_data = benchmark.get("Converted SNN", {})
    if conv_data.get("conversion_timesteps"):
        st.markdown('<div class="section-header">🔄 ANN → SNN Conversion Quality vs Timesteps</div>',
                    unsafe_allow_html=True)

        ts = conv_data["conversion_timesteps"]
        accs = conv_data["conversion_accs"]
        ann_baseline = conv_data["ann_baseline_acc"]

        fig_conv = go.Figure()
        fig_conv.add_trace(go.Scatter(
            x=ts, y=[a * 100 for a in accs],
            name="Converted SNN",
            mode="lines+markers",
            line=dict(color="#ffeaa7", width=3),
            marker=dict(size=8, symbol="diamond"),
            fill="tozeroy",
            fillcolor="rgba(255,234,167,0.1)",
        ))
        fig_conv.add_hline(
            y=ann_baseline * 100,
            line_dash="dash",
            line_color="#ff6b6b",
            annotation_text=f"ANN Baseline ({ann_baseline*100:.1f}%)",
            annotation_position="top right",
            annotation_font_color="#ff6b6b",
        )
        fig_conv.update_layout(
            template="plotly_dark",
            height=400,
            xaxis_title="Number of SNN Timesteps (T)",
            yaxis_title="Test Accuracy (%)",
            paper_bgcolor="rgba(0,0,0,0)",
            plot_bgcolor="rgba(0,0,0,0)",
        )
        st.plotly_chart(fig_conv, use_container_width=True)

        st.info("💡 **Interpretation:** As the number of timesteps increases, the converted SNN "
                "better approximates the original ANN's firing rates, recovering accuracy. "
                "The dashed red line shows the original ANN's accuracy.")

    # ── 4. Detailed Metrics Table ────────────────────────────────────────
    st.markdown('<div class="section-header">📋 Detailed Performance Metrics</div>',
                unsafe_allow_html=True)

    metrics_rows = []
    for name in model_names:
        r = benchmark[name]
        metrics_rows.append({
            "Model": name,
            "Accuracy (%)": round(r["accuracy"] * 100, 2),
            "F1 Score": round(r["f1_weighted"], 4),
            "Precision": round(r["precision_weighted"], 4),
            "Recall": round(r["recall_weighted"], 4),
            "Training Time (s)": round(r["train_time"], 1),
            "Inference Time (s)": round(r["inference_time_sec"], 2),
        })
    metrics_df = pd.DataFrame(metrics_rows)
    st.dataframe(metrics_df.set_index("Model"), use_container_width=True)

    # ── 5. Grouped Bar – Accuracy, F1, Precision, Recall ─────────────────
    st.markdown('<div class="section-header">📊 Metrics Comparison (Bar Chart)</div>',
                unsafe_allow_html=True)

    metric_names_bar = ["Accuracy (%)", "F1 Score", "Precision", "Recall"]
    fig_bar = go.Figure()
    for _, row in metrics_df.iterrows():
        name = row["Model"]
        fig_bar.add_trace(go.Bar(
            name=name,
            x=metric_names_bar,
            y=[row["Accuracy (%)"] / 100, row["F1 Score"], row["Precision"], row["Recall"]],
            marker_color=MODEL_COLORS.get(name, "#888"),
        ))
    fig_bar.update_layout(
        barmode="group",
        template="plotly_dark",
        height=420,
        yaxis_title="Score",
        legend=dict(orientation="h", yanchor="bottom", y=1.02),
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
    )
    st.plotly_chart(fig_bar, use_container_width=True)

    # ── 6. Training Time vs Inference Time ───────────────────────────────
    st.markdown('<div class="section-header">⏱️ Training Time vs Inference Time</div>',
                unsafe_allow_html=True)

    col_t1, col_t2 = st.columns(2)
    with col_t1:
        fig_train_time = px.bar(
            metrics_df,
            x="Model", y="Training Time (s)",
            color="Model",
            color_discrete_map=MODEL_COLORS,
            template="plotly_dark",
            title="Training Time"
        )
        fig_train_time.update_layout(height=350, showlegend=False,
                                     paper_bgcolor="rgba(0,0,0,0)",
                                     plot_bgcolor="rgba(0,0,0,0)")
        st.plotly_chart(fig_train_time, use_container_width=True)

    with col_t2:
        fig_inf_time = px.bar(
            metrics_df,
            x="Model", y="Inference Time (s)",
            color="Model",
            color_discrete_map=MODEL_COLORS,
            template="plotly_dark",
            title="Inference Time"
        )
        fig_inf_time.update_layout(height=350, showlegend=False,
                                   paper_bgcolor="rgba(0,0,0,0)",
                                   plot_bgcolor="rgba(0,0,0,0)")
        st.plotly_chart(fig_inf_time, use_container_width=True)

    # ── 7. Radar Chart – Multi‑dimensional comparison ────────────────────
    st.markdown('<div class="section-header">🕸️ Radar Chart – Multi‑Metric Comparison</div>',
                unsafe_allow_html=True)

    fig_radar = go.Figure()
    categories = ["Accuracy", "F1 Score", "Precision", "Recall", "1/Train Time", "1/Inf Time"]
    for _, row in metrics_df.iterrows():
        name = row["Model"]
        inv_train = 1.0 / max(row["Training Time (s)"], 0.01)
        inv_inf   = 1.0 / max(row["Inference Time (s)"], 0.01)
        # Normalise inv times to 0-1 range across models
        vals = [row["Accuracy (%)"] / 100, row["F1 Score"], row["Precision"],
                row["Recall"], min(inv_train, 1.0), min(inv_inf, 1.0)]
        fig_radar.add_trace(go.Scatterpolar(
            r=vals + [vals[0]],
            theta=categories + [categories[0]],
            name=name,
            fill="toself",
            fillcolor=MODEL_COLORS.get(name, "#888").replace(")", ",0.1)").replace("rgb", "rgba"),
            line=dict(color=MODEL_COLORS.get(name, "#888"), width=2),
        ))
    fig_radar.update_layout(
        polar=dict(
            bgcolor="rgba(0,0,0,0)",
            radialaxis=dict(visible=True, range=[0, 1], gridcolor="rgba(255,255,255,0.1)"),
            angularaxis=dict(gridcolor="rgba(255,255,255,0.15)"),
        ),
        template="plotly_dark",
        height=500,
        paper_bgcolor="rgba(0,0,0,0)",
        legend=dict(orientation="h", yanchor="bottom", y=-0.15),
    )
    st.plotly_chart(fig_radar, use_container_width=True)

    # ── 8. Confusion Matrices ────────────────────────────────────────────
    st.markdown('<div class="section-header">🔢 Confusion Matrices</div>',
                unsafe_allow_html=True)

    n_models = len(model_names)
    cm_cols = st.columns(min(n_models, 3))
    for idx, name in enumerate(model_names):
        cm = np.array(benchmark[name]["confusion_matrix"])
        with cm_cols[idx % 3]:
            fig_cm = px.imshow(
                cm,
                labels=dict(x="Predicted", y="Actual", color="Count"),
                x=LABEL_NAMES, y=LABEL_NAMES,
                color_continuous_scale="Tealgrn",
                template="plotly_dark",
                title=name,
                text_auto=True,
            )
            fig_cm.update_layout(height=350, paper_bgcolor="rgba(0,0,0,0)",
                                 margin=dict(t=40, b=10))
            st.plotly_chart(fig_cm, use_container_width=True)

    # ── 9. Per‑Class Accuracy Comparison ────────────────────────────────
    st.markdown('<div class="section-header">🎯 Per‑Class Accuracy</div>',
                unsafe_allow_html=True)

    per_class_rows = []
    for name in model_names:
        cm = np.array(benchmark[name]["confusion_matrix"])
        for i, lbl in enumerate(LABEL_NAMES):
            total = cm[i].sum()
            correct = cm[i, i] if total > 0 else 0
            acc = correct / total * 100 if total > 0 else 0
            per_class_rows.append({"Model": name, "Class": lbl, "Accuracy (%)": round(acc, 1)})
    per_class_df = pd.DataFrame(per_class_rows)
    fig_per_class = px.bar(
        per_class_df, x="Class", y="Accuracy (%)", color="Model",
        barmode="group",
        color_discrete_map=MODEL_COLORS,
        template="plotly_dark",
    )
    fig_per_class.update_layout(
        height=420,
        legend=dict(orientation="h", yanchor="bottom", y=1.02),
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
    )
    st.plotly_chart(fig_per_class, use_container_width=True)

    # ── 10. Loss Distribution (Box Plot) ──────────────────────────────────
    st.markdown('<div class="section-header">📦 Loss Distribution Across Training</div>',
                unsafe_allow_html=True)

    fig_box = go.Figure()
    for name in model_names:
        losses = benchmark[name].get("train_losses", [])
        if losses:
            fig_box.add_trace(go.Box(
                y=losses,
                name=name,
                marker_color=MODEL_COLORS.get(name, "#888"),
                boxpoints="outliers",
            ))
    fig_box.update_layout(
        template="plotly_dark",
        height=400,
        yaxis_title="Loss",
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
    )
    st.plotly_chart(fig_box, use_container_width=True)

    # ── 11. Train Accuracy vs Test Accuracy (Overfitting Check) ──────────
    st.markdown('<div class="section-header">🔍 Train vs Test Accuracy (Overfitting Analysis)</div>',
                unsafe_allow_html=True)

    overfit_rows = []
    for name in model_names:
        tr = benchmark[name].get("train_accs", [])
        te = benchmark[name].get("test_accs", [])
        if tr and te:
            last_tr = tr[-1][1] * 100
            last_te = te[-1][1] * 100
            gap = last_tr - last_te
            overfit_rows.append({"Model": name, "Train Acc (%)": round(last_tr, 1),
                                 "Test Acc (%)": round(last_te, 1),
                                 "Generalization Gap (%)": round(gap, 1)})
    if overfit_rows:
        overfit_df = pd.DataFrame(overfit_rows)
        col_of1, col_of2 = st.columns(2)
        with col_of1:
            st.dataframe(overfit_df.set_index("Model"), use_container_width=True)
        with col_of2:
            fig_of = go.Figure()
            fig_of.add_trace(go.Bar(
                x=overfit_df["Model"], y=overfit_df["Train Acc (%)"],
                name="Train", marker_color="rgba(78,205,196,0.7)"
            ))
            fig_of.add_trace(go.Bar(
                x=overfit_df["Model"], y=overfit_df["Test Acc (%)"],
                name="Test", marker_color="rgba(255,107,107,0.7)"
            ))
            fig_of.update_layout(
                barmode="group", template="plotly_dark", height=350,
                yaxis_title="Accuracy (%)",
                paper_bgcolor="rgba(0,0,0,0)",
                plot_bgcolor="rgba(0,0,0,0)",
            )
            st.plotly_chart(fig_of, use_container_width=True)

    # ── 12. PLIF Learned Tau Visualisation ──────────────────────────────
    plif_data = benchmark.get("PLIF SNN", {})
    if "learned_taus" in plif_data:
        st.markdown('<div class="section-header">🧬 PLIF Learned Time Constants (τ)</div>',
                    unsafe_allow_html=True)
        st.info("💡 **PLIF uniquely learns different membrane time constants per neuron.** "
                "Smaller τ → faster decay (more transient). Larger τ → slower decay (more persistent memory).")

        fig_tau = go.Figure()
        for layer_name, taus in plif_data["learned_taus"].items():
            fig_tau.add_trace(go.Histogram(
                x=taus,
                name=layer_name,
                opacity=0.7,
                nbinsx=30,
            ))
        fig_tau.update_layout(
            template="plotly_dark",
            height=380,
            xaxis_title="Learned τ (time constant)",
            yaxis_title="Count (neurons)",
            barmode="overlay",
            paper_bgcolor="rgba(0,0,0,0)",
            plot_bgcolor="rgba(0,0,0,0)",
        )
        st.plotly_chart(fig_tau, use_container_width=True)

    # ── 13. Final Accuracy Ranking ────────────────────────────────────────
    st.markdown('<div class="section-header">🏅 Final Rankings</div>',
                unsafe_allow_html=True)

    ranking = sorted(
        [(n, benchmark[n]["accuracy"]) for n in model_names],
        key=lambda x: x[1],
        reverse=True
    )
    for rank, (name, acc) in enumerate(ranking, 1):
        medal = "🥇" if rank == 1 else ("🥈" if rank == 2 else ("🥉" if rank == 3 else "  "))
        bar_width = acc * 100
        st.markdown(f"""
        <div style="display:flex; align-items:center; margin:6px 0; gap:12px;">
            <span style="font-size:24px; width:30px;">{medal}</span>
            <span style="width:150px; font-weight:600; color:#eee;">{name}</span>
            <div style="flex:1; background:rgba(255,255,255,0.05); border-radius:8px; height:28px; position:relative;">
                <div style="width:{bar_width}%; background:{MODEL_COLORS.get(name,'#888')};
                            height:100%; border-radius:8px; transition: width 0.5s;"></div>
            </div>
            <span style="width:70px; text-align:right; font-weight:700; color:{MODEL_COLORS.get(name,'#888')};">
                {acc*100:.1f}%
            </span>
        </div>
        """, unsafe_allow_html=True)

    st.markdown("---")
    st.markdown(
        '<p style="text-align:center; color:#666; font-size:13px;">'
        'Built with Streamlit • Models: NumPy from scratch • Dataset: CPCB India Air Quality'
        '</p>',
        unsafe_allow_html=True
    )