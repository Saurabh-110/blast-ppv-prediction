"""
app.py
------
Blast-Induced PPV Prediction & Safety Dashboard
M.Tech Thesis — Intelligent Mining Vibration Control System

Run:
    streamlit run app.py
"""

import os
import sys
import io
import warnings
warnings.filterwarnings("ignore")

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import plotly.express as px
from plotly.subplots import make_subplots
import streamlit as st

# ── Path setup ─────────────────────────────────────────────────────────────
sys.path.insert(0, os.path.dirname(__file__))

from src.preprocessing import FEATURE_COLS

# IMPORT ALIASING
from src.utils import (
    predict_ppv as raw_predict_ppv, 
    cmri_ppv_formula, generate_report,
    validate_upload, batch_predict,
    RISK_COLOURS, RISK_EMOJI,
)
from src.recommendation_engine import recommend, classify_risk, DGMS_SAFE, DGMS_CAUTION, DGMS_DAMAGE
from src.uncertainty import predict_with_uncertainty as raw_predict_with_uncertainty
from src.multi_output import predict_multi as raw_predict_multi

# ── PHYSICAL SCALING WRAPPERS (WITH JSON FIX) ──────────────────────────────
# We wrap outputs in float() to prevent the "Not JSON Serializable" NumPy bug

def predict_ppv(params, model_name):
    return float(np.expm1(raw_predict_ppv(params, model_name)))

def predict_with_uncertainty(params, model_name):
    res = raw_predict_with_uncertainty(params, model_name)
    res["prediction"] = float(np.expm1(res["prediction"]))
    res["std_dev"] = float(np.expm1(res["std_dev"])) 
    return res

def predict_multi(params):
    res = raw_predict_multi(params)
    res["PPV_mms"] = float(np.expm1(res["PPV_mms"]))
    return res

# ── Page config ─────────────────────────────────────────────────────────────
st.set_page_config(
    page_title="BlastIQ — PPV Safety Dashboard",
    page_icon="⚡",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ── Session defaults ─────────────────────────────────────────────────────────
if "dark_mode" not in st.session_state:
    st.session_state.dark_mode = True

# ── Theme CSS ────────────────────────────────────────────────────────────────
def inject_css(dark: bool):
    if dark:
        bg        = "#0d1117"
        surface   = "#161b22"
        surface2  = "#21262d"
        border    = "#30363d"
        text      = "#e6edf3"
        sub_text  = "#8b949e"
        accent    = "#f0a500"
        accent2   = "#58a6ff"
        card_bg   = "#161b22"
        metric_bg = "#1c2128"
    else:
        bg        = "#f6f8fa"
        surface   = "#ffffff"
        surface2  = "#f0f2f5"
        border    = "#d0d7de"
        text      = "#1f2328"
        sub_text  = "#656d76"
        accent    = "#d4900a"
        accent2   = "#0969da"
        card_bg   = "#ffffff"
        metric_bg = "#f6f8fa"

    st.markdown(f"""
    <style>
    @import url('https://fonts.googleapis.com/css2?family=JetBrains+Mono:wght@400;600&family=Syne:wght@400;600;700;800&display=swap');

    :root {{
        --bg:       {bg};
        --surface:  {surface};
        --surface2: {surface2};
        --border:   {border};
        --text:     {text};
        --subtext:  {sub_text};
        --accent:   {accent};
        --accent2:  {accent2};
        --card:     {card_bg};
        --metric:   {metric_bg};
    }}

    html, body, [data-testid="stAppViewContainer"], .main {{
        background-color: var(--bg) !important;
        color: var(--text) !important;
        font-family: 'Syne', sans-serif;
    }}

    [data-testid="stSidebar"] {{
        background-color: var(--surface) !important;
        border-right: 1px solid var(--border);
    }}

    .stTabs [data-baseweb="tab-list"] {{
        background: var(--surface2);
        border-radius: 8px;
        padding: 4px;
        gap: 2px;
    }}
    .stTabs [data-baseweb="tab"] {{
        background: transparent;
        color: var(--subtext);
        border-radius: 6px;
        font-family: 'Syne', sans-serif;
        font-weight: 600;
        font-size: 0.82rem;
        padding: 8px 14px;
        transition: all 0.2s ease;
    }}
    .stTabs [aria-selected="true"] {{
        background: var(--accent) !important;
        color: #000 !important;
    }}

    .metric-card {{
        background: var(--metric);
        border: 1px solid var(--border);
        border-radius: 10px;
        padding: 18px 22px;
        text-align: center;
        transition: transform 0.2s ease, box-shadow 0.2s ease;
        cursor: default;
    }}
    .metric-card:hover {{
        transform: translateY(-2px);
        box-shadow: 0 8px 24px rgba(0,0,0,0.25);
    }}
    .metric-value {{
        font-family: 'JetBrains Mono', monospace;
        font-size: 1.9rem;
        font-weight: 700;
        color: var(--accent);
        line-height: 1.1;
    }}
    .metric-label {{
        font-size: 0.73rem;
        color: var(--subtext);
        margin-top: 4px;
        text-transform: uppercase;
        letter-spacing: 0.06em;
        font-weight: 600;
    }}
    .metric-sub {{
        font-size: 0.75rem;
        color: var(--text);
        margin-top: 2px;
        font-family: 'JetBrains Mono', monospace;
    }}

    .risk-banner {{
        border-radius: 10px;
        padding: 16px 22px;
        text-align: center;
        font-family: 'Syne', sans-serif;
        font-weight: 700;
        font-size: 1.2rem;
        margin: 12px 0;
        letter-spacing: 0.05em;
    }}

    .rec-card {{
        background: var(--surface);
        border-left: 4px solid var(--accent);
        border-radius: 6px;
        padding: 12px 18px;
        margin: 8px 0;
        font-size: 0.88rem;
        color: var(--text);
        transition: border-color 0.2s;
    }}
    .rec-card:hover {{ border-left-color: var(--accent2); }}

    .section-header {{
        font-family: 'Syne', sans-serif;
        font-weight: 800;
        font-size: 1.05rem;
        color: var(--accent);
        text-transform: uppercase;
        letter-spacing: 0.08em;
        margin: 20px 0 10px 0;
        padding-bottom: 6px;
        border-bottom: 1px solid var(--border);
    }}

    code, pre {{
        font-family: 'JetBrains Mono', monospace !important;
        background: var(--surface2) !important;
        color: var(--accent2) !important;
        border-radius: 4px;
        padding: 2px 6px;
    }}

    .stSlider > div > div > div {{ background: var(--accent2) !important; }}

    .stDownloadButton > button, .stButton > button {{
        background: var(--accent) !important;
        color: #000 !important;
        font-family: 'Syne', sans-serif;
        font-weight: 700;
        border: none;
        border-radius: 6px;
        padding: 8px 20px;
        transition: opacity 0.2s;
    }}
    .stDownloadButton > button:hover, .stButton > button:hover {{
        opacity: 0.85;
    }}

    h1, h2, h3 {{ font-family: 'Syne', sans-serif; font-weight: 800; color: var(--text); }}

    .logo-title {{
        font-family: 'Syne', sans-serif;
        font-size: 1.6rem;
        font-weight: 800;
        color: var(--accent);
        letter-spacing: -0.02em;
    }}
    .logo-sub {{
        font-size: 0.72rem;
        color: var(--subtext);
        font-weight: 600;
        letter-spacing: 0.12em;
        text-transform: uppercase;
    }}

    [data-testid="stFileUploader"] {{
        background: var(--surface) !important;
        border: 1px dashed var(--border) !important;
        border-radius: 8px;
    }}
    </style>
    """, unsafe_allow_html=True)


# ── Helper for Hex to RGBA (Fixes Plotly validation) ───────────────────────
def hex_to_rgba(hex_str, opacity):
    hex_str = hex_str.lstrip('#')
    lv = len(hex_str)
    rgb = tuple(int(hex_str[i:i + lv // 3], 16) for i in range(0, lv, lv // 3))
    return f"rgba({rgb[0]}, {rgb[1]}, {rgb[2]}, {opacity})"


# ── Plotly theme helper ──────────────────────────────────────────────────────
def plotly_layout(dark: bool) -> dict:
    bg   = "#0d1117" if dark else "#f6f8fa"
    grid = "#21262d" if dark else "#e5e7eb"
    text = "#e6edf3" if dark else "#1f2328"
    return dict(
        paper_bgcolor=bg, plot_bgcolor=bg,
        font=dict(color=text, family="Syne, sans-serif"),
        xaxis=dict(gridcolor=grid, linecolor=grid),
        yaxis=dict(gridcolor=grid, linecolor=grid),
        margin=dict(l=50, r=30, t=50, b=50),
    )


# ── Sidebar ──────────────────────────────────────────────────────────────────
def render_sidebar():
    with st.sidebar:
        st.markdown('<div class="logo-title">⚡ BlastIQ</div>', unsafe_allow_html=True)
        st.markdown('<div class="logo-sub">PPV Safety Dashboard</div>', unsafe_allow_html=True)
        st.markdown("---")

        dark = st.toggle("🌙 Dark Mode", value=st.session_state.dark_mode)
        st.session_state.dark_mode = dark

        st.markdown("---")
        st.markdown('<div class="section-header">Blast Parameters</div>', unsafe_allow_html=True)

        params = {}
        params["charge_per_delay_kg"] = st.slider(
            "Charge per Delay (kg)", 25.0, 300.0, 120.0, step=5.0)
        params["distance_m"] = st.slider(
            "Distance (m)", 30.0, 800.0, 200.0, step=10.0)
        params["burden_m"] = st.slider(
            "Burden (m)", 1.5, 5.0, 3.0, step=0.1)
        params["spacing_m"] = st.slider(
            "Spacing (m)", 2.0, 6.5, 4.0, step=0.1)
        params["hole_depth_m"] = st.slider(
            "Hole Depth (m)", 3.0, 15.0, 8.0, step=0.5)
        params["num_holes"] = st.slider(
            "Number of Holes", 5, 60, 20)
        params["stemming_length_m"] = st.slider(
            "Stemming Length (m)", 0.5, 3.5, 1.8, step=0.1)
        params["rock_density_kgm3"] = st.slider(
            "Rock Density (kg/m³)", 2400.0, 3100.0, 2700.0, step=50.0)

        params["scaled_distance"] = (
            params["distance_m"] / (params["charge_per_delay_kg"] ** 0.5)
        )

        st.markdown("---")
        model_name = st.selectbox(
            "Prediction Model",
            ["XGBoost", "RandomForest", "SVR", "MLP", "LinearRegression"],
            index=0,
        )

        st.markdown(
            '<div style="font-size:0.7rem; color: var(--subtext); margin-top:16px;">'
            'DGMS Limits: Safe &lt; 5 mm/s | Caution 5–10 | Danger 10–25 | Critical &gt; 25'
            '</div>',
            unsafe_allow_html=True,
        )

    return params, model_name


# ── Tab 1: Prediction & Compliance ───────────────────────────────────────────
def tab_prediction(params, model_name, dark):
    st.markdown('<div class="section-header">Prediction & Compliance Assessment</div>',
                unsafe_allow_html=True)

    unc  = predict_with_uncertainty(params, model_name)
    ppv  = unc["prediction"]
    cmri = cmri_ppv_formula(params["charge_per_delay_kg"], params["distance_m"])
    risk = classify_risk(ppv)
    rec  = recommend(params, ppv)

    colour = RISK_COLOURS[risk]
    emoji  = RISK_EMOJI[risk]

    # Risk banner
    st.markdown(
        f'<div class="risk-banner" style="background:{hex_to_rgba(colour, 0.15)}; border: 2px solid {colour}; color:{colour};">'
        f'{emoji}  {risk}  —  PPV = {ppv:.3f} mm/s'
        f'</div>',
        unsafe_allow_html=True,
    )

    # Metric cards
    c1, c2, c3, c4 = st.columns(4)
    for col, val, label, sub in [
        (c1, f"{ppv:.3f}", "Predicted PPV", "mm/s"),
        (c2, f"{cmri:.3f}", "CMRI Reference", "mm/s"),
        (c3, f"±{unc['std_dev']:.3f}", "Uncertainty (1σ)", "mm/s"),
        (c4, f"{params['scaled_distance']:.2f}", "Scaled Distance", "m/kg½"),
    ]:
        col.markdown(
            f'<div class="metric-card">'
            f'<div class="metric-value">{val}</div>'
            f'<div class="metric-label">{label}</div>'
            f'<div class="metric-sub">{sub}</div>'
            f'</div>',
            unsafe_allow_html=True,
        )

    st.markdown("")

    # Confidence interval gauge
    fig_ci = go.Figure(go.Indicator(
        mode="gauge+number+delta",
        value=ppv,
        number={"suffix": " mm/s", "font": {"family": "JetBrains Mono", "size": 28}},
        delta={"reference": DGMS_SAFE, "valueformat": ".3f",
               "increasing": {"color": "#d50000"},
               "decreasing": {"color": "#00c853"}},
        gauge={
            "axis": {"range": [0, max(50, ppv * 1.5)], "ticksuffix": " mm/s"},
            "bar": {"color": colour, "thickness": 0.25},
            "steps": [
                {"range": [0, DGMS_SAFE],    "color": "rgba(0, 200, 83, 0.15)"},
                {"range": [DGMS_SAFE, DGMS_CAUTION],  "color": "rgba(255, 214, 0, 0.15)"},
                {"range": [DGMS_CAUTION, DGMS_DAMAGE], "color": "rgba(255, 109, 0, 0.15)"},
                {"range": [DGMS_DAMAGE, max(50, ppv * 1.5)], "color": "rgba(213, 0, 0, 0.15)"},
            ],
            "threshold": {
                "line": {"color": "#f0a500", "width": 3},
                "thickness": 0.85,
                "value": DGMS_SAFE,
            },
        },
        title={"text": "PPV vs DGMS Safe Limit", "font": {"family": "Syne", "size": 14}},
    ))
    fig_ci.update_layout(**plotly_layout(dark), height=280)

    col_g, col_r = st.columns([1, 1])
    with col_g:
        st.plotly_chart(fig_ci, use_container_width=True)
    with col_r:
        st.markdown('<div class="section-header">Recommendations</div>', unsafe_allow_html=True)
        for r in rec.recommendations:
            st.markdown(f'<div class="rec-card">• {r}</div>', unsafe_allow_html=True)
        if rec.priority_action:
            st.error(f"**Priority:** {rec.priority_action}")
        st.info(f"Expected PPV after mitigation: **{rec.expected_ppv_after:.3f} mm/s**")


# ── Tab 2: Explainability ─────────────────────────────────────────────────────
def tab_explainability(params, dark):
    st.markdown('<div class="section-header">SHAP Feature Importance — XGBoost Model</div>',
                unsafe_allow_html=True)

    try:
        from src.shap_analysis import get_shap_importances
        importance_dict, shap_vals, X_te = get_shap_importances()

        sorted_items = sorted(importance_dict.items(), key=lambda x: x[1], reverse=True)
        features, values = zip(*sorted_items)

        fig = go.Figure(go.Bar(
            x=list(values),
            y=list(features),
            orientation="h",
            marker_color="#f0a500",
            marker_line_color="#d4900a",
            marker_line_width=1,
        ))
        
        fig.update_layout(
            **plotly_layout(dark),
            title="Mean |SHAP| Feature Importance",
            xaxis_title="Mean |SHAP Value|",
            height=380,
        )
        fig.update_yaxes(autorange="reversed")
        st.plotly_chart(fig, use_container_width=True)

        top = features[0]
        top_val = values[0]
        st.info(
            f"**Key driver:** `{top}` has the highest influence on PPV prediction "
            f"(mean |SHAP| = {top_val:.4f}). "
            f"This aligns with the CMRI formula where scaled distance — a direct function "
            f"of charge and distance — dominates vibration attenuation."
        )

        st.markdown('<div class="section-header">Input Sensitivity (Current Parameters)</div>',
                    unsafe_allow_html=True)
        base_ppv = predict_ppv(params, "XGBoost")
        sensitivities = {}
        for feat in FEATURE_COLS:
            mod = dict(params)
            mod[feat] = params[feat] * 1.10
            if feat == "scaled_distance":
                mod[feat] = mod["distance_m"] / (mod["charge_per_delay_kg"] ** 0.5)
            delta = abs(predict_ppv(mod, "XGBoost") - base_ppv)
            sensitivities[feat] = delta

        sf, sv = zip(*sorted(sensitivities.items(), key=lambda x: x[1], reverse=True))
        fig2 = go.Figure(go.Bar(
            x=list(sv), y=list(sf), orientation="h",
            marker_color="#58a6ff",
        ))
        
        fig2.update_layout(
            **plotly_layout(dark),
            title="ΔPPV from 10% increase in each parameter",
            xaxis_title="ΔPPV (mm/s)",
            height=360,
        )
        fig2.update_yaxes(autorange="reversed")
        st.plotly_chart(fig2, use_container_width=True)

    except Exception as e:
        st.error(f"SHAP analysis requires trained models. Run `python run_all.py` first.\n\n{e}")


# ── Tab 3: Safety Visualization ───────────────────────────────────────────────
def tab_safety(params, dark):
    st.markdown('<div class="section-header">PPV–Distance Attenuation & DGMS Limit Zones</div>',
                unsafe_allow_html=True)

    distances = np.linspace(20, 800, 300)
    Q = params["charge_per_delay_kg"]

    ppv_curve = [cmri_ppv_formula(Q, d) for d in distances]
    ml_curve  = [predict_ppv({**params, "distance_m": d,
                               "scaled_distance": d / (Q ** 0.5)}, "XGBoost")
                 for d in distances]
    current_ppv = predict_ppv(params, "XGBoost")

    fig = go.Figure()
    
    # Muted simplified backgrounds for cleaner look
    fig.add_hrect(y0=0, y1=DGMS_SAFE, fillcolor="#00c853", opacity=0.05, line_width=0)
    fig.add_hrect(y0=DGMS_SAFE, y1=DGMS_CAUTION, fillcolor="#ffd600", opacity=0.05, line_width=0)
    fig.add_hrect(y0=DGMS_CAUTION, y1=DGMS_DAMAGE, fillcolor="#ff6d00", opacity=0.05, line_width=0)

    for limit, label, col in [
        (DGMS_SAFE, "Safe (5 mm/s)", "#00c853"),
        (DGMS_CAUTION, "Caution (10 mm/s)", "#ffd600"),
        (DGMS_DAMAGE, "Danger (25 mm/s)", "#ff6d00"),
    ]:
        fig.add_hline(y=limit, line_dash="dash", line_color=col,
                      annotation_text=label, annotation_position="right",
                      line_width=1.5)

    fig.add_trace(go.Scatter(
        x=distances, y=ppv_curve, name="CMRI Empirical",
        line=dict(color="#58a6ff", width=2, dash="dot"),
    ))
    fig.add_trace(go.Scatter(
        x=distances, y=ml_curve, name="XGBoost (ML)",
        line=dict(color="#f0a500", width=2.5),
    ))
    fig.add_trace(go.Scatter(
        x=[params["distance_m"]],
        y=[current_ppv],
        name="Current Blast",
        mode="markers",
        marker=dict(size=14, color="#ff6b6b", symbol="star",
                    line=dict(color="white", width=1.5)),
    ))

    # FIX 4: Dynamically clip the Y-axis so the DGMS limit zones aren't squashed
    ymax_view = max(40, current_ppv * 1.5)

    fig.update_layout(
        **plotly_layout(dark),
        title=f"PPV vs Distance  (Q = {Q:.0f} kg per delay)",
        xaxis_title="Distance (m)",
        yaxis_title="PPV (mm/s)",
        yaxis_range=[0, ymax_view],  # This zooms the graph in nicely!
        height=480,
        legend=dict(bgcolor="rgba(0,0,0,0)"),
    )
    st.plotly_chart(fig, use_container_width=True)

    # Charge sensitivity
    st.markdown('<div class="section-header">PPV vs Charge per Delay</div>',
                unsafe_allow_html=True)
    charges = np.linspace(25, 300, 200)
    D = params["distance_m"]
    ppv_vs_q = [cmri_ppv_formula(q, D) for q in charges]

    fig2 = go.Figure(go.Scatter(
        x=charges, y=ppv_vs_q, mode="lines",
        line=dict(color="#f0a500", width=2.5),
    ))
    fig2.add_vline(x=Q, line_dash="dash", line_color="#58a6ff",
                   annotation_text=f"Current Q={Q:.0f} kg")
    for limit, label, col in [
        (DGMS_SAFE, "Safe", "#00c853"),
        (DGMS_CAUTION, "Caution", "#ffd600"),
    ]:
        fig2.add_hline(y=limit, line_dash="dash", line_color=col,
                       annotation_text=label, line_width=1.5)
    fig2.update_layout(
        **plotly_layout(dark),
        title=f"PPV vs Charge per Delay  (D = {D:.0f} m)",
        xaxis_title="Charge per Delay (kg)",
        yaxis_title="PPV (mm/s)",
        height=340,
    )
    st.plotly_chart(fig2, use_container_width=True)


# ── Tab 4: Multi-Output ───────────────────────────────────────────────────────
def tab_multi_output(params, dark):
    st.markdown('<div class="section-header">Multi-Output Prediction: PPV · Frequency · Duration</div>',
                unsafe_allow_html=True)

    try:
        pred = predict_multi(params)
    except Exception as e:
        st.error(f"Multi-output model not found. Run `python run_all.py`.\n\n{e}")
        return

    ppv  = pred["PPV_mms"]
    freq = pred["dominant_frequency_Hz"]
    dur  = pred["duration_ms"]
    risk = classify_risk(ppv)

    c1, c2, c3 = st.columns(3)
    for col, val, label, sub, colour in [
        (c1, f"{ppv:.3f}",  "PPV",  "mm/s",  RISK_COLOURS[risk]),
        (c2, f"{freq:.2f}", "Dom. Frequency", "Hz",    "#58a6ff"),
        (c3, f"{dur:.2f}",  "Blast Duration", "ms",    "#a78bfa"),
    ]:
        col.markdown(
            f'<div class="metric-card" style="border-top: 3px solid {colour};">'
            f'<div class="metric-value" style="color:{colour};">{val}</div>'
            f'<div class="metric-label">{label}</div>'
            f'<div class="metric-sub">{sub}</div>'
            f'</div>',
            unsafe_allow_html=True,
        )

    st.markdown("")

    # Risk interpretation
    interp = {
        "SAFE":     ("No damage risk to structures. Residential buildings, hospitals, and "
                     "schools within proximity remain unaffected."),
        "CAUTION":  ("Minor cracking possible in poorly plastered surfaces. Sensitive "
                     "instruments may be affected. Deploy monitoring instruments."),
        "DANGER":   ("Structural damage likely in older masonry buildings. Halt all work "
                     "near fragile infrastructure. File DGMS vibration report."),
        "CRITICAL": ("Severe structural damage imminent. All operations must cease. "
                     "Emergency DGMS notification mandatory per CMRI Circular 1997."),
    }

    st.markdown(
        f'<div class="risk-banner" style="background:{hex_to_rgba(RISK_COLOURS[risk], 0.15)}; '
        f'border:2px solid {RISK_COLOURS[risk]}; color:{RISK_COLOURS[risk]};">'
        f'{RISK_EMOJI[risk]} {risk} — {interp[risk]}'
        f'</div>',
        unsafe_allow_html=True,
    )

    # Radar-like comparison chart
    categories = ["PPV (norm)", "Frequency (norm)", "Duration (norm)"]
    norm_vals  = [
        min(ppv / DGMS_DAMAGE, 1.5),
        min(freq / 100, 1.5),
        min(dur / 200, 1.5),
    ]
    
    current_risk_color = RISK_COLOURS[risk]
    fill_rgba = hex_to_rgba(current_risk_color, 0.3)

    fig = go.Figure(go.Scatterpolar(
        r=norm_vals + [norm_vals[0]],
        theta=categories + [categories[0]],
        fill="toself",
        name="Current Blast",
        fillcolor=fill_rgba,
        line=dict(color=current_risk_color, width=2),
    ))
    fig.update_layout(
        **plotly_layout(dark),
        polar=dict(
            bgcolor="#0d1117" if dark else "#f6f8fa",
            radialaxis=dict(visible=True, range=[0, 1.5]),
        ),
        title="Normalised Blast Signature",
        height=360,
    )
    st.plotly_chart(fig, use_container_width=True)


# ── Tab 5: Scenario Simulator ─────────────────────────────────────────────────
def tab_simulator(params, dark):
    st.markdown('<div class="section-header">Scenario Simulator — Live Parameter Comparison</div>',
                unsafe_allow_html=True)

    st.write("Adjust alternative parameters below and compare predicted PPV in real time.")

    col_a, col_b = st.columns(2)

    with col_a:
        st.markdown("**Baseline (from sidebar)**")
        base_ppv = predict_ppv(params, "XGBoost")
        st.metric("Baseline PPV", f"{base_ppv:.3f} mm/s", help="From sidebar parameters")

    with col_b:
        st.markdown("**Alternative Scenario**")
        alt_Q  = st.slider("Alt. Charge (kg)",     25.0, 300.0, max(25.0, params["charge_per_delay_kg"] * 0.7), 5.0)
        alt_D  = st.slider("Alt. Distance (m)",     30.0, 800.0, params["distance_m"], 10.0)
        alt_st = st.slider("Alt. Stemming (m)",     0.5,  3.5,   params["stemming_length_m"], 0.1)

    alt_params = dict(params)
    alt_params["charge_per_delay_kg"] = alt_Q
    alt_params["distance_m"]          = alt_D
    alt_params["stemming_length_m"]   = alt_st
    alt_params["scaled_distance"]     = alt_D / (alt_Q ** 0.5)

    alt_ppv = predict_ppv(alt_params, "XGBoost")
    delta   = alt_ppv - base_ppv

    st.metric(
        "Alternative PPV",
        f"{alt_ppv:.3f} mm/s",
        delta=f"{delta:+.3f} mm/s",
        delta_color="inverse",
    )

    # Side-by-side bar
    fig = go.Figure()
    for label, val, col in [
        ("Baseline", base_ppv, "#58a6ff"),
        ("Alternative", alt_ppv, "#f0a500"),
        ("DGMS Safe Limit", DGMS_SAFE, "#00c853"),
    ]:
        fig.add_trace(go.Bar(name=label, x=[label], y=[val], marker_color=col))

    fig.update_layout(
        **plotly_layout(dark),
        barmode="group",
        title="PPV Comparison: Baseline vs Alternative",
        yaxis_title="PPV (mm/s)",
        height=340,
        showlegend=False,
    )
    st.plotly_chart(fig, use_container_width=True)

    # Distance sweep comparison
    distances = np.linspace(20, 600, 200)
    base_curve = [predict_ppv({**params, "distance_m": d,
                                "scaled_distance": d / (params["charge_per_delay_kg"] ** 0.5)},
                               "XGBoost") for d in distances]
    alt_curve  = [predict_ppv({**alt_params, "distance_m": d,
                                "scaled_distance": d / (alt_Q ** 0.5)},
                               "XGBoost") for d in distances]

    fig2 = go.Figure()
    fig2.add_trace(go.Scatter(x=distances, y=base_curve, name="Baseline", line=dict(color="#58a6ff", width=2)))
    fig2.add_trace(go.Scatter(x=distances, y=alt_curve,  name="Alternative", line=dict(color="#f0a500", width=2)))
    fig2.add_hline(y=DGMS_SAFE, line_dash="dash", line_color="#00c853",
                   annotation_text="DGMS Safe Limit")
    fig2.update_layout(
        **plotly_layout(dark),
        title="PPV Attenuation Curves: Baseline vs Alternative",
        xaxis_title="Distance (m)",
        yaxis_title="PPV (mm/s)",
        height=360,
    )
    st.plotly_chart(fig2, use_container_width=True)


# ── Tab 6: Dataset Upload ─────────────────────────────────────────────────────
def tab_upload(dark):
    st.markdown('<div class="section-header">Batch Dataset Upload & Prediction</div>',
                unsafe_allow_html=True)

    st.write("Upload a CSV file containing blast parameters for batch PPV prediction.")
    st.caption(f"Required columns: `{', '.join(FEATURE_COLS)}`")

    uploaded = st.file_uploader("Upload CSV", type=["csv"])

    if uploaded:
        df = pd.read_csv(uploaded)
        st.success(f"File loaded: {df.shape[0]} rows × {df.shape[1]} columns")

        ok, msg = validate_upload(df)
        if not ok:
            st.error(f"Validation failed: {msg}")
            return

        # Handle missing values
        n_missing = df[FEATURE_COLS].isnull().sum().sum()
        if n_missing > 0:
            st.warning(f"{n_missing} missing values detected — filled with column medians.")
            df[FEATURE_COLS] = df[FEATURE_COLS].fillna(df[FEATURE_COLS].median())

        model_choice = st.selectbox("Model for batch prediction",
                                    ["XGBoost", "RandomForest", "SVR", "MLP", "LinearRegression"])

        if st.button("Run Batch Prediction"):
            with st.spinner("Running predictions..."):
                results = batch_predict(df, model_choice)
                results["predicted_PPV_mms"] = np.expm1(results["predicted_PPV_mms"])
            st.dataframe(results, use_container_width=True)

            # Distribution chart
            fig = px.histogram(
                results, x="predicted_PPV_mms", color="risk_level",
                color_discrete_map=RISK_COLOURS,
                nbins=30,
                title="Distribution of Predicted PPV",
                labels={"predicted_PPV_mms": "Predicted PPV (mm/s)"},
            )
            fig.update_layout(**plotly_layout(dark), height=320)
            st.plotly_chart(fig, use_container_width=True)

            # Risk summary
            st.markdown('<div class="section-header">Risk Summary</div>', unsafe_allow_html=True)
            risk_counts = results["risk_level"].value_counts()
            col_r = st.columns(len(risk_counts))
            for i, (risk, cnt) in enumerate(risk_counts.items()):
                col_r[i].markdown(
                    f'<div class="metric-card" style="border-top:3px solid {RISK_COLOURS.get(risk,"#888")};">'
                    f'<div class="metric-value">{cnt}</div>'
                    f'<div class="metric-label">{risk}</div>'
                    f'</div>',
                    unsafe_allow_html=True,
                )

            # Download
            csv_buf = io.StringIO()
            results.to_csv(csv_buf, index=False)
            st.download_button(
                "⬇ Download Results CSV",
                csv_buf.getvalue(),
                "ppv_predictions.csv",
                "text/csv",
            )


# ── Tab 7: Adaptive Learning ──────────────────────────────────────────────────
def tab_adaptive(dark):
    st.markdown('<div class="section-header">Adaptive Learning — Retrain on Field Data</div>',
                unsafe_allow_html=True)

    st.info(
        "Upload field-measured blast data (must include `PPV_mms` column along with "
        "all feature columns) to retrain the XGBoost model and improve site-specific accuracy."
    )

    uploaded = st.file_uploader("Upload Training Data CSV", type=["csv"], key="adaptive")

    if uploaded:
        df = pd.read_csv(uploaded)
        required = FEATURE_COLS + ["PPV_mms"]
        missing  = [c for c in required if c not in df.columns]

        if missing:
            st.error(f"Missing columns: {', '.join(missing)}")
            return

        st.success(f"Loaded {df.shape[0]} field records.")
        st.dataframe(df.head(), use_container_width=True)

        epochs = st.slider("Retraining Iterations (n_estimators)", 50, 500, 200, 50)

        if st.button("🔄 Retrain Model"):
            with st.spinner("Retraining XGBoost on uploaded data..."):
                import joblib, numpy as np
                from xgboost import XGBRegressor

                X_new = df[FEATURE_COLS].fillna(df[FEATURE_COLS].median())
                y_new = np.log1p(df["PPV_mms"].clip(lower=0.01))

                model = XGBRegressor(
                    n_estimators=epochs, learning_rate=0.05, max_depth=6,
                    subsample=0.8, colsample_bytree=0.8,
                    random_state=42, verbosity=0, n_jobs=-1,
                )
                model.fit(X_new.values, y_new.values)

                os.makedirs("models", exist_ok=True)
                joblib.dump(model, "models/XGBoost_adaptive.pkl")

            st.success("Model retrained and saved as `models/XGBoost_adaptive.pkl`.")
            st.info(
                "Reload the application to use the updated model. "
                "The adaptive model will be used automatically for future predictions."
            )


# ── Tab 8: Report Generator ───────────────────────────────────────────────────
def tab_report(params, dark):
    st.markdown('<div class="section-header">Automated Blast Vibration Assessment Report</div>',
                unsafe_allow_html=True)

    unc  = predict_with_uncertainty(params, "XGBoost")
    ppv  = float(unc["prediction"]) # Enforce native float
    rec  = recommend(params, ppv)

    report_text = generate_report(params, ppv, unc, rec)

    st.code(report_text, language=None)

    st.download_button(
        "⬇ Download Report (.txt)",
        report_text,
        "blast_assessment_report.txt",
        "text/plain",
    )

    # Structured JSON for API use
    import json
    report_json = {
        "blast_parameters": params,
        "prediction": {"PPV_mms": ppv, "uncertainty": unc},
        # FIX: Wrap in native Python bool() to prevent 'bool_ is not JSON serializable'
        "compliance": {"risk_level": classify_risk(ppv),
                       "compliant": bool(ppv < DGMS_SAFE)},
        "recommendations": {
            "actions": rec.recommendations,
            "priority": rec.priority_action,
            "expected_ppv_after": float(rec.expected_ppv_after),
        },
    }
    
    with st.expander("View JSON Report"):
        st.json(report_json)

    st.download_button(
        "⬇ Download Report (.json)",
        json.dumps(report_json, indent=2),
        "blast_assessment_report.json",
        "application/json",
    )


# ── Main ──────────────────────────────────────────────────────────────────────
def main():
    inject_css(st.session_state.dark_mode)
    params, model_name = render_sidebar()
    dark = st.session_state.dark_mode

    st.markdown(
        '<h1 style="margin-bottom:0;">⚡ BlastIQ — Intelligent PPV Safety Dashboard</h1>',
        unsafe_allow_html=True,
    )
    st.caption(
        "ML-Based Prediction of Blast-Induced Peak Particle Velocity | "
        "CMRI Physics · DGMS Compliance · Adaptive Learning"
    )
    st.markdown("---")

    tabs = st.tabs([
        "📊 Prediction & Compliance",
        "🧠 Explainability",
        "🛡️ Safety Visualization",
        "🎯 Multi-Output",
        "🔬 Scenario Simulator",
        "📁 Dataset Upload",
        "🔄 Adaptive Learning",
        "📄 Report Generator",
    ])

    with tabs[0]: tab_prediction(params, model_name, dark)
    with tabs[1]: tab_explainability(params, dark)
    with tabs[2]: tab_safety(params, dark)
    with tabs[3]: tab_multi_output(params, dark)
    with tabs[4]: tab_simulator(params, dark)
    with tabs[5]: tab_upload(dark)
    with tabs[6]: tab_adaptive(dark)
    with tabs[7]: tab_report(params, dark)


if __name__ == "__main__":
    main()