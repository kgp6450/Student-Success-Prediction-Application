"""
Student Success Prediction App
Streamlit Application — Thrive ML Project
"""

import streamlit as st
import numpy as np
import joblib
import os

# ─────────────────────────────────────────────
# Page Configuration
# ─────────────────────────────────────────────
st.set_page_config(
    page_title="Student Success Prediction App",
    page_icon="🎓",
    layout="centered",
    initial_sidebar_state="collapsed",
)

# ─────────────────────────────────────────────
# Custom Dark-Theme CSS
# ─────────────────────────────────────────────
st.markdown("""
<style>
    /* ── Global ── */
    html, body, [data-testid="stAppViewContainer"] {
        background-color: #0f1117;
        color: #e0e0e0;
        font-family: 'Segoe UI', sans-serif;
    }

    /* ── Main container ── */
    [data-testid="stMainBlockContainer"] {
        padding: 2rem 2.5rem;
        max-width: 800px;
        margin: 0 auto;
    }

    /* ── Header banner ── */
    .header-banner {
        background: linear-gradient(135deg, #1a1f35 0%, #0d1b2a 100%);
        border: 1px solid #2a3a5c;
        border-radius: 16px;
        padding: 2rem 2.5rem;
        margin-bottom: 2rem;
        text-align: center;
    }
    .header-banner h1 {
        color: #4fc3f7;
        font-size: 2rem;
        font-weight: 700;
        margin: 0 0 0.4rem 0;
        letter-spacing: -0.5px;
    }
    .header-banner p {
        color: #90a4ae;
        font-size: 0.95rem;
        margin: 0;
    }

    /* ── Section cards ── */
    .section-card {
        background: #161b2e;
        border: 1px solid #1e2d45;
        border-radius: 12px;
        padding: 1.5rem 1.8rem;
        margin-bottom: 1.4rem;
    }
    .section-title {
        color: #4fc3f7;
        font-size: 0.8rem;
        font-weight: 700;
        letter-spacing: 2px;
        text-transform: uppercase;
        margin-bottom: 1rem;
        border-bottom: 1px solid #1e2d45;
        padding-bottom: 0.5rem;
    }

    /* ── Sliders & inputs ── */
    [data-testid="stSlider"] > div > div > div {
        background: #4fc3f7 !important;
    }

    /* ── Predict button ── */
    .stButton > button {
        width: 100%;
        background: linear-gradient(90deg, #0288d1, #4fc3f7);
        color: #0f1117;
        font-weight: 700;
        font-size: 1.05rem;
        letter-spacing: 0.5px;
        border: none;
        border-radius: 10px;
        padding: 0.75rem 0;
        margin-top: 0.5rem;
        transition: opacity 0.2s ease;
    }
    .stButton > button:hover {
        opacity: 0.88;
        color: #0f1117;
    }

    /* ── Result boxes ── */
    .result-pass {
        background: linear-gradient(135deg, #0a2e1a, #0d3b22);
        border: 1.5px solid #2e7d32;
        border-radius: 14px;
        padding: 1.6rem 2rem;
        text-align: center;
        margin-top: 1.5rem;
    }
    .result-fail {
        background: linear-gradient(135deg, #2e0a0a, #3b0d0d);
        border: 1.5px solid #c62828;
        border-radius: 14px;
        padding: 1.6rem 2rem;
        text-align: center;
        margin-top: 1.5rem;
    }
    .result-emoji { font-size: 2.8rem; margin-bottom: 0.4rem; }
    .result-label {
        font-size: 1.5rem;
        font-weight: 700;
        margin-bottom: 0.3rem;
    }
    .result-label-pass { color: #66bb6a; }
    .result-label-fail { color: #ef5350; }
    .result-sub { color: #90a4ae; font-size: 0.92rem; }
    .predicted-score {
        font-size: 1rem;
        color: #b0bec5;
        margin-top: 0.6rem;
    }
    .predicted-score span {
        font-weight: 700;
        color: #4fc3f7;
        font-size: 1.15rem;
    }

    /* ── Metrics row ── */
    .metric-row {
        display: flex;
        gap: 1rem;
        margin-top: 1rem;
    }
    .metric-box {
        flex: 1;
        background: #1a2035;
        border: 1px solid #2a3a5c;
        border-radius: 10px;
        padding: 0.9rem;
        text-align: center;
    }
    .metric-val {
        font-size: 1.4rem;
        font-weight: 700;
        color: #4fc3f7;
    }
    .metric-lbl {
        font-size: 0.75rem;
        color: #78909c;
        margin-top: 2px;
    }

    /* ── Info note ── */
    .info-note {
        background: #101828;
        border-left: 3px solid #4fc3f7;
        border-radius: 0 8px 8px 0;
        padding: 0.7rem 1rem;
        color: #78909c;
        font-size: 0.82rem;
        margin-top: 1rem;
    }
</style>
""", unsafe_allow_html=True)


# ─────────────────────────────────────────────
# Load Model Artifacts
# ─────────────────────────────────────────────
@st.cache_resource
def load_models():
    clf     = joblib.load(r'C:\Users\eo930\Desktop\portfolio\ML_thrive\models\rf_classifier.pkl')
    reg     = joblib.load(r'C:\Users\eo930\Desktop\portfolio\ML_thrive\models\rf_regressor.pkl')
    scaler  = joblib.load(r'C:\Users\eo930\Desktop\portfolio\ML_thrive\models\scaler.pkl')
    features = joblib.load(r'C:\Users\eo930\Desktop\portfolio\ML_thrive\models\features.pkl')
    return clf, reg, scaler, features

models_ready = all(
    os.path.exists(f) for f in
    ['rf_classifier.pkl', 'rf_regressor.pkl', 'scaler.pkl', 'features.pkl']
)

# ─────────────────────────────────────────────
# Header
# ─────────────────────────────────────────────
st.markdown("""
<div class="header-banner">
    <h1>🎓 Student Success Prediction App</h1>
    <p>Enter a student's academic and social profile to predict their final grade outcome.</p>
</div>
""", unsafe_allow_html=True)

if not models_ready:
    st.error(
        "⚠️ Model files not found. Run the Jupyter notebook first to generate: "
        "`rf_classifier.pkl`, `rf_regressor.pkl`, `scaler.pkl`, `features.pkl`"
    )
    st.stop()

clf, reg, scaler, FEATURES = load_models()

# ─────────────────────────────────────────────
# Input Sections
# ─────────────────────────────────────────────

st.markdown('<div class="section-card"><div class="section-title">📚 Academic Information</div>', unsafe_allow_html=True)

col1, col2 = st.columns(2)

with col1:
    G1 = st.slider("1st Period Grade (G1)", min_value=0, max_value=20, value=10,
                   help="Grade from the first semester (0–20)")
    studytime = st.selectbox(
        "Weekly Study Time",
        options=[1, 2, 3, 4],
        format_func=lambda x: {1:"< 2 hours", 2:"2–5 hours", 3:"5–10 hours", 4:"> 10 hours"}[x],
        index=1
    )

with col2:
    G2 = st.slider("2nd Period Grade (G2)", min_value=0, max_value=20, value=10,
                   help="Grade from the second semester (0–20)")
    absences = st.slider("Number of Absences", min_value=0, max_value=93, value=4,
                         help="Total school absences this year")

failures = st.slider("Past Class Failures", min_value=0, max_value=4, value=0,
                     help="Number of classes previously failed (0 = none)")

st.markdown('</div>', unsafe_allow_html=True)

# ── Social Factors ──────────────────────────
st.markdown('<div class="section-card"><div class="section-title">🌍 Social & Personal Factors</div>', unsafe_allow_html=True)

col3, col4 = st.columns(2)

with col3:
    freetime = st.slider("Free Time After School", min_value=1, max_value=5, value=3,
                         help="1 = very low  →  5 = very high")
    health = st.slider("Health Status", min_value=1, max_value=5, value=3,
                       help="1 = very bad  →  5 = very good")

with col4:
    Medu = st.selectbox("Mother's Education Level",
        options=[0,1,2,3,4],
        format_func=lambda x: {0:"None",1:"Primary (4th grade)",2:"5th–9th grade",
                                3:"Secondary",4:"Higher Education"}[x],
        index=2)
    Fedu = st.selectbox("Father's Education Level",
        options=[0,1,2,3,4],
        format_func=lambda x: {0:"None",1:"Primary (4th grade)",2:"5th–9th grade",
                                3:"Secondary",4:"Higher Education"}[x],
        index=2)

col5, col6 = st.columns(2)
with col5:
    goout = st.slider("Going Out with Friends", min_value=1, max_value=5, value=3,
                      help="1 = very low  →  5 = very high")
with col6:
    Dalc = st.slider("Workday Alcohol Use", min_value=1, max_value=5, value=1,
                     help="1 = very low  →  5 = very high")

Walc = st.slider("Weekend Alcohol Use", min_value=1, max_value=5, value=1,
                 help="1 = very low  →  5 = very high")

st.markdown('</div>', unsafe_allow_html=True)


# ─────────────────────────────────────────────
# Prediction Logic
# ─────────────────────────────────────────────
def build_input_vector(features_list):
    """Map user inputs to the correct feature order."""
    mapping = {
        'studytime': studytime,
        'absences':  absences,
        'G1':        G1,
        'G2':        G2,
        'freetime':  freetime,
        'health':    health,
        'failures':  failures,
        'Medu':      Medu,
        'Fedu':      Fedu,
        'goout':     goout,
        'Dalc':      Dalc,
        'Walc':      Walc,
    }
    return np.array([[mapping[f] for f in features_list]])


if st.button("🔮  Predict Student Outcome"):

    raw_input = build_input_vector(FEATURES)
    scaled_input = scaler.transform(raw_input)

    prediction  = clf.predict(scaled_input)[0]          # 0 = Fail, 1 = Pass
    probability = clf.predict_proba(scaled_input)[0]     # [P(fail), P(pass)]
    predicted_g3 = reg.predict(scaled_input)[0]          # Predicted G3 score

    pass_prob = probability[1] * 100
    fail_prob = probability[0] * 100

    if prediction == 1:
        st.markdown(f"""
        <div class="result-pass">
            <div class="result-emoji">✅</div>
            <div class="result-label result-label-pass">Good Standing — Likely to Pass</div>
            <div class="result-sub">This student shows a strong academic profile.</div>
            <div class="predicted-score">Predicted Final Grade (G3): <span>{predicted_g3:.1f} / 20</span></div>
        </div>
        """, unsafe_allow_html=True)
    else:
        st.markdown(f"""
        <div class="result-fail">
            <div class="result-emoji">⚠️</div>
            <div class="result-label result-label-fail">High Risk — At Risk of Failing</div>
            <div class="result-sub">This student may need academic support and intervention.</div>
            <div class="predicted-score">Predicted Final Grade (G3): <span>{predicted_g3:.1f} / 20</span></div>
        </div>
        """, unsafe_allow_html=True)

    # Confidence metrics
    st.markdown(f"""
    <div class="metric-row">
        <div class="metric-box">
            <div class="metric-val">{pass_prob:.1f}%</div>
            <div class="metric-lbl">Pass Probability</div>
        </div>
        <div class="metric-box">
            <div class="metric-val">{fail_prob:.1f}%</div>
            <div class="metric-lbl">Fail Probability</div>
        </div>
        <div class="metric-box">
            <div class="metric-val">{predicted_g3:.1f}</div>
            <div class="metric-lbl">Predicted G3 Score</div>
        </div>
    </div>
    """, unsafe_allow_html=True)

    # Key insight
    if G1 < 8 or G2 < 8:
        st.warning("📌 Low prior grades (G1/G2) are the strongest indicator of risk. "
                   "Consider tutoring or academic support programs.")
    if failures >= 2:
        st.warning("📌 Multiple past failures detected. Early intervention recommended.")
    if absences > 20:
        st.warning("📌 High absenteeism detected. Attendance monitoring may be needed.")

# ─────────────────────────────────────────────
# Footer note
# ─────────────────────────────────────────────
st.markdown("""
<div class="info-note">
    ℹ️ This prediction is based on a <strong>Random Forest model</strong> trained on the UCI Student Performance dataset.
    Predictions are probabilistic — use alongside teacher assessment, not as a sole determination.
</div>
""", unsafe_allow_html=True)
