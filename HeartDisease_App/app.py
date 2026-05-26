import streamlit as st
import joblib
import numpy as np

# ── Page config ────────────────────────────────────────────────────────────────
st.set_page_config(
    page_title="Heart Disease Risk Predictor",
    page_icon="🫀",
    layout="wide",
    initial_sidebar_state="collapsed",
)

# ── Custom CSS ──────────────────────────────────────────────────────────────────
st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=DM+Serif+Display&family=DM+Sans:wght@300;400;500;600&display=swap');

html, body, [class*="css"] {
    font-family: 'DM Sans', sans-serif;
}

/* Page background */
.stApp {
    background: #F7F4EF;
}

/* Hero banner */
.hero-banner {
    background: #1A1A2E;
    color: white;
    border-radius: 20px;
    padding: 2.5rem 3rem;
    margin-bottom: 2rem;
    position: relative;
    overflow: hidden;
}
.hero-banner::before {
    content: "🫀";
    position: absolute;
    right: 2rem;
    top: 50%;
    transform: translateY(-50%);
    font-size: 7rem;
    opacity: 0.08;
}
.hero-title {
    font-family: 'DM Serif Display', serif;
    font-size: 2.4rem;
    margin: 0 0 0.5rem 0;
    line-height: 1.2;
}
.hero-sub {
    font-size: 1rem;
    opacity: 0.7;
    max-width: 600px;
    line-height: 1.6;
    margin: 0;
}
.hero-badge {
    display: inline-block;
    background: rgba(255,255,255,0.15);
    border: 1px solid rgba(255,255,255,0.2);
    color: white;
    font-size: 0.72rem;
    letter-spacing: 0.1em;
    text-transform: uppercase;
    padding: 4px 12px;
    border-radius: 99px;
    margin-bottom: 1rem;
}

/* Section headers */
.section-header {
    font-family: 'DM Serif Display', serif;
    font-size: 1.25rem;
    color: #1A1A2E;
    margin: 1.8rem 0 0.3rem 0;
    padding-bottom: 0.4rem;
    border-bottom: 2px solid #1A1A2E;
}
.section-desc {
    font-size: 0.82rem;
    color: #666;
    margin-bottom: 1rem;
}

/* Feature info boxes */
.feature-info {
    background: white;
    border-radius: 12px;
    padding: 0.85rem 1rem;
    margin-bottom: 0.5rem;
    border-left: 4px solid #1A1A2E;
    font-size: 0.82rem;
    color: #444;
    line-height: 1.6;
}
.feature-info.high  { border-left-color: #E63946; }
.feature-info.med   { border-left-color: #F4A261; }
.feature-info.low   { border-left-color: #457B9D; }

.feature-title {
    font-weight: 600;
    color: #1A1A2E;
    font-size: 0.88rem;
    margin-bottom: 2px;
}
.impact-pill {
    display: inline-block;
    font-size: 0.68rem;
    font-weight: 600;
    letter-spacing: 0.05em;
    text-transform: uppercase;
    padding: 2px 8px;
    border-radius: 99px;
    margin-left: 6px;
}
.impact-high { background: #FDECEA; color: #C0392B; }
.impact-med  { background: #FEF5E7; color: #D35400; }
.impact-low  { background: #EAF4FB; color: #2980B9; }

/* Result cards */
.result-high {
    background: linear-gradient(135deg, #E63946 0%, #C0392B 100%);
    color: white;
    border-radius: 20px;
    padding: 2rem 2.5rem;
    text-align: center;
    margin-top: 1.5rem;
}
.result-low {
    background: linear-gradient(135deg, #2D6A4F 0%, #1B4332 100%);
    color: white;
    border-radius: 20px;
    padding: 2rem 2.5rem;
    text-align: center;
    margin-top: 1.5rem;
}
.result-icon   { font-size: 3.5rem; margin-bottom: 0.5rem; }
.result-label  { font-family: 'DM Serif Display', serif; font-size: 1.8rem; margin: 0; }
.result-prob   { font-size: 1rem; opacity: 0.85; margin-top: 0.4rem; }

/* Probability bar */
.prob-bar-container {
    background: rgba(255,255,255,0.2);
    border-radius: 99px;
    height: 10px;
    margin: 1rem 0;
    overflow: hidden;
}
.prob-bar-fill {
    height: 100%;
    border-radius: 99px;
    background: white;
    transition: width 0.5s ease;
}

/* How it works */
.how-card {
    background: white;
    border-radius: 14px;
    padding: 1.2rem 1.4rem;
    text-align: center;
    border: 1px solid #E8E2D9;
}
.how-num {
    width: 36px; height: 36px;
    background: #1A1A2E;
    color: white;
    border-radius: 50%;
    display: flex; align-items: center; justify-content: center;
    font-size: 0.9rem; font-weight: 600;
    margin: 0 auto 0.6rem auto;
}
.how-title { font-weight: 600; font-size: 0.9rem; color: #1A1A2E; margin-bottom: 4px; }
.how-desc  { font-size: 0.78rem; color: #666; line-height: 1.5; }

/* Threshold visualization */
.threshold-bar {
    display: flex;
    border-radius: 10px;
    overflow: hidden;
    height: 28px;
    margin: 0.6rem 0;
}
.thresh-low  { flex: 1; background: #2D6A4F; display: flex; align-items: center; padding-left: 12px; color: white; font-size: 0.78rem; font-weight: 600; }
.thresh-high { flex: 1; background: #E63946; display: flex; align-items: center; justify-content: flex-end; padding-right: 12px; color: white; font-size: 0.78rem; font-weight: 600; }

/* Factor summary chips */
.factor-chip {
    background: #F7F4EF;
    border: 1px solid #E8E2D9;
    border-radius: 10px;
    padding: 0.5rem 0.8rem;
    font-size: 0.78rem;
    margin-bottom: 6px;
}
.factor-chip b { color: #1A1A2E; }

/* Disclaimer */
.disclaimer {
    background: #FFF9E6;
    border: 1px solid #F4D03F;
    border-radius: 10px;
    padding: 0.8rem 1rem;
    font-size: 0.78rem;
    color: #7D6608;
    margin-top: 1rem;
    line-height: 1.6;
}

/* Override Streamlit defaults */
div[data-testid="stNumberInput"] label,
div[data-testid="stSelectbox"] label,
div[data-testid="stSlider"] label {
    font-weight: 500 !important;
    font-size: 0.88rem !important;
    color: #1A1A2E !important;
}
div.stButton > button {
    background: #1A1A2E !important;
    color: white !important;
    border: none !important;
    border-radius: 12px !important;
    padding: 0.75rem 2rem !important;
    font-size: 1rem !important;
    font-family: 'DM Sans', sans-serif !important;
    font-weight: 600 !important;
    width: 100% !important;
    cursor: pointer !important;
    letter-spacing: 0.02em !important;
}
div.stButton > button:hover {
    background: #E63946 !important;
    transition: all 0.2s ease !important;
}
</style>
""", unsafe_allow_html=True)

# ── Load model ──────────────────────────────────────────────────────────────────
@st.cache_resource
def load_model():
    model  = joblib.load('rf_model.pkl')
    scaler = joblib.load('scaler.pkl')
    return model, scaler

model, scaler = load_model()

# ── Hero banner ─────────────────────────────────────────────────────────────────
st.markdown("""
<div class="hero-banner">
    <div class="hero-badge">🔬 Clinical Decision Support Tool</div>
    <p class="hero-title">Heart Disease Risk Predictor</p>
    <p class="hero-sub">
        Enter 13 clinical features below to assess cardiovascular disease risk.
        Powered by a Random Forest model trained on the Heart Disease dataset.
        Each feature is explained to guide accurate input.
    </p>
</div>
""", unsafe_allow_html=True)


# ══════════════════════════════════════════════════════════════════════════════
# SECTION 1 — Patient Demographics
# ══════════════════════════════════════════════════════════════════════════════
st.markdown('<div class="section-header">👤 Patient Demographics</div>', unsafe_allow_html=True)
st.markdown('<div class="section-desc">Basic biological characteristics that set baseline cardiovascular risk.</div>', unsafe_allow_html=True)

col1, col2 = st.columns(2)

with col1:
    st.markdown("""
    <div class="feature-info high">
        <span class="feature-title">Age <span class="impact-pill impact-high">High impact</span></span><br>
        Arterial stiffness, plaque buildup, and reduced cardiac reserve all increase with age.
        Risk accelerates significantly after 45 (men) and 55 (women).
    </div>
    """, unsafe_allow_html=True)
    age = st.slider("Age (years)", 20, 80, 45)

with col2:
    st.markdown("""
    <div class="feature-info high">
        <span class="feature-title">Biological Sex <span class="impact-pill impact-high">High impact</span></span><br>
        Males face higher CAD risk at younger ages. After menopause, female risk rises sharply.
        Estrogen provides a protective effect that diminishes post-menopause.
    </div>
    """, unsafe_allow_html=True)
    sex = st.selectbox("Sex", [1, 0], format_func=lambda x: "Male" if x == 1 else "Female")


# ══════════════════════════════════════════════════════════════════════════════
# SECTION 2 — Chest & Cardiac Symptoms
# ══════════════════════════════════════════════════════════════════════════════
st.markdown('<div class="section-header">💔 Chest & Cardiac Symptoms</div>', unsafe_allow_html=True)
st.markdown('<div class="section-desc">Symptomatic indicators of coronary artery disease and ischemia.</div>', unsafe_allow_html=True)

col3, col4 = st.columns(2)

with col3:
    st.markdown("""
    <div class="feature-info high">
        <span class="feature-title">Chest Pain Type (cp) <span class="impact-pill impact-high">High impact</span></span><br>
        <b>0 — Typical angina:</b> Classic exertional chest pressure.<br>
        <b>1 — Atypical angina:</b> Chest pain without typical features.<br>
        <b>2 — Non-anginal pain:</b> Unrelated to cardiac cause.<br>
        <b>3 — Asymptomatic:</b> No pain.
    </div>
    """, unsafe_allow_html=True)
    cp = st.selectbox("Chest Pain Type", [0, 1, 2, 3],
        format_func=lambda x: {0:"0 — Typical angina", 1:"1 — Atypical angina",
                                2:"2 — Non-anginal pain", 3:"3 — Asymptomatic"}[x])

with col4:
    st.markdown("""
    <div class="feature-info high">
        <span class="feature-title">Exercise-Induced Angina (exang) <span class="impact-pill impact-high">High impact</span></span><br>
        Chest pain triggered by physical exertion signals that coronary arteries cannot
        supply enough blood when cardiac demand increases — a hallmark of obstructive CAD.
    </div>
    """, unsafe_allow_html=True)
    exang = st.selectbox("Exercise-Induced Angina", [0, 1],
        format_func=lambda x: "No" if x == 0 else "Yes — chest pain on exertion")


# ══════════════════════════════════════════════════════════════════════════════
# SECTION 3 — Blood Pressure & Metabolic
# ══════════════════════════════════════════════════════════════════════════════
st.markdown('<div class="section-header">🩸 Blood Pressure & Metabolic Markers</div>', unsafe_allow_html=True)
st.markdown('<div class="section-desc">Key laboratory values that reflect vascular health and metabolic status.</div>', unsafe_allow_html=True)

col5, col6, col7 = st.columns(3)

with col5:
    st.markdown("""
    <div class="feature-info med">
        <span class="feature-title">Resting Blood Pressure (trestbps) <span class="impact-pill impact-med">Medium impact</span></span><br>
        Systolic BP at rest (mm Hg). Hypertension (≥130) makes the heart work harder
        and accelerates vessel wall damage over time. Normal: &lt;120 mm Hg.
    </div>
    """, unsafe_allow_html=True)
    trestbps = st.slider("Resting Blood Pressure (mm Hg)", 80, 200, 120)

with col6:
    st.markdown("""
    <div class="feature-info med">
        <span class="feature-title">Serum Cholesterol (chol) <span class="impact-pill impact-med">Medium impact</span></span><br>
        Total cholesterol (mg/dl). Elevated LDL drives atherosclerotic plaque formation
        in coronary arteries. Desirable: &lt;200. Borderline: 200–239. High: ≥240.
    </div>
    """, unsafe_allow_html=True)
    chol = st.slider("Serum Cholesterol (mg/dl)", 100, 600, 220)

with col7:
    st.markdown("""
    <div class="feature-info low">
        <span class="feature-title">Fasting Blood Sugar (fbs) <span class="impact-pill impact-low">Lower impact</span></span><br>
        Whether fasting glucose exceeds 120 mg/dl (a diabetic indicator). Diabetes
        independently doubles cardiovascular risk via endothelial dysfunction.
    </div>
    """, unsafe_allow_html=True)
    fbs = st.selectbox("Fasting Blood Sugar > 120 mg/dl?", [0, 1],
        format_func=lambda x: "No (≤ 120 mg/dl)" if x == 0 else "Yes (> 120 mg/dl)")


# ══════════════════════════════════════════════════════════════════════════════
# SECTION 4 — ECG & Heart Rate
# ══════════════════════════════════════════════════════════════════════════════
st.markdown('<div class="section-header">📈 ECG & Heart Rate Findings</div>', unsafe_allow_html=True)
st.markdown('<div class="section-desc">Electrical activity of the heart at rest and during exercise stress testing.</div>', unsafe_allow_html=True)

col8, col9 = st.columns(2)

with col8:
    st.markdown("""
    <div class="feature-info med">
        <span class="feature-title">Resting ECG (restecg) <span class="impact-pill impact-med">Medium impact</span></span><br>
        <b>0 — Normal:</b> No abnormalities detected.<br>
        <b>1 — ST-T wave abnormality:</b> Flattening/inversion suggesting ischemia or electrolyte issues.<br>
        <b>2 — Left ventricular hypertrophy (LVH):</b> Thickened heart muscle from chronic pressure overload.
    </div>
    """, unsafe_allow_html=True)
    restecg = st.selectbox("Resting ECG Result", [0, 1, 2],
        format_func=lambda x: {0:"0 — Normal", 1:"1 — ST-T wave abnormality", 2:"2 — Left ventricular hypertrophy"}[x])

with col9:
    st.markdown("""
    <div class="feature-info high">
        <span class="feature-title">Maximum Heart Rate Achieved (thalach) <span class="impact-pill impact-high">High impact</span></span><br>
        Peak heart rate during stress test. A lower maximum HR for your age often signals
        poor cardiac fitness. Expected max ≈ 220 − age. Below 85% of expected is concerning.
    </div>
    """, unsafe_allow_html=True)
    thalach = st.slider("Max Heart Rate Achieved (bpm)", 60, 220, 150)


# ══════════════════════════════════════════════════════════════════════════════
# SECTION 5 — ST Segment Analysis
# ══════════════════════════════════════════════════════════════════════════════
st.markdown('<div class="section-header">🔬 ST Segment Analysis</div>', unsafe_allow_html=True)
st.markdown('<div class="section-desc">ECG changes during exercise that reveal hidden ischemia.</div>', unsafe_allow_html=True)

col10, col11 = st.columns(2)

with col10:
    st.markdown("""
    <div class="feature-info high">
        <span class="feature-title">ST Depression (oldpeak) <span class="impact-pill impact-high">High impact</span></span><br>
        Exercise-induced ST segment depression relative to rest (in mm). Values above 1.0
        suggest ischemia — the heart muscle isn't receiving enough blood during exertion.
        Higher values indicate more severe coronary obstruction.
    </div>
    """, unsafe_allow_html=True)
    oldpeak = st.slider("ST Depression (mm)", 0.0, 6.0, 1.0, step=0.1)

with col11:
    st.markdown("""
    <div class="feature-info med">
        <span class="feature-title">Slope of ST Segment (slope) <span class="impact-pill impact-med">Medium impact</span></span><br>
        Shape of the peak exercise ST segment:<br>
        <b>0 — Upsloping:</b> Generally favorable, lower risk.<br>
        <b>1 — Flat:</b> Intermediate concern, warrants monitoring.<br>
        <b>2 — Downsloping:</b> Most concerning, strongly associated with CAD.
    </div>
    """, unsafe_allow_html=True)
    slope = st.selectbox("Slope of ST Segment", [0, 1, 2],
        format_func=lambda x: {0:"0 — Upsloping (lower risk)", 1:"1 — Flat (moderate)", 2:"2 — Downsloping (higher risk)"}[x])


# ══════════════════════════════════════════════════════════════════════════════
# SECTION 6 — Vascular & Thalassemia Findings
# ══════════════════════════════════════════════════════════════════════════════
st.markdown('<div class="section-header">🫀 Vascular & Thalassemia Findings</div>', unsafe_allow_html=True)
st.markdown('<div class="section-desc">Fluoroscopy and nuclear imaging findings revealing structural heart and vascular status.</div>', unsafe_allow_html=True)

col12, col13 = st.columns(2)

with col12:
    st.markdown("""
    <div class="feature-info high">
        <span class="feature-title">Major Vessels Colored by Fluoroscopy (ca) <span class="impact-pill impact-high">High impact</span></span><br>
        Number of major coronary arteries with visible blockage on fluoroscopy (0–3).
        Each additional blocked vessel represents a significantly higher disease burden
        and surgical intervention likelihood. Zero vessels is most favorable.
    </div>
    """, unsafe_allow_html=True)
    ca = st.selectbox("Number of Major Vessels (0–3)", [0, 1, 2, 3],
        format_func=lambda x: f"{x} vessel{'s' if x != 1 else ''} with visible blockage")

with col13:
    st.markdown("""
    <div class="feature-info high">
        <span class="feature-title">Thalassemia (thal) <span class="impact-pill impact-high">High impact</span></span><br>
        Nuclear stress test result showing blood flow pattern:<br>
        <b>1 — Normal:</b> Uniform blood flow throughout myocardium.<br>
        <b>2 — Fixed defect:</b> Permanent scar tissue from prior heart attack.<br>
        <b>3 — Reversable defect:</b> Ischemia on stress — blood flow drops during exertion.
    </div>
    """, unsafe_allow_html=True)
    thal = st.selectbox("Thalassemia Result", [1, 2, 3],
        format_func=lambda x: {1:"1 — Normal blood flow", 2:"2 — Fixed defect (scar tissue)", 3:"3 — Reversable defect (ischemia)"}[x])


# ══════════════════════════════════════════════════════════════════════════════
# PREDICT BUTTON
# ══════════════════════════════════════════════════════════════════════════════
st.markdown("<br>", unsafe_allow_html=True)
predict_clicked = st.button("🫀 Calculate Heart Disease Risk")

if predict_clicked:
    input_data   = np.array([[age, sex, cp, trestbps, chol, fbs,
                               restecg, thalach, exang, oldpeak, slope, ca, thal]])
    input_scaled = scaler.transform(input_data)
    prediction   = model.predict(input_scaled)[0]
    # NOTE: In this dataset target=0 means DISEASE PRESENT, target=1 means NO DISEASE.
    # So probability of disease = predict_proba[:, 0] (probability of class 0).
    probability  = model.predict_proba(input_scaled)[0][0]
    prob_pct     = probability * 100

    # ── Result banner ───────────────────────────────────────────────────────
    if prediction == 0:  # 0 = disease present in this dataset
        st.markdown(f"""
        <div class="result-high">
            <div class="result-icon">⚠️</div>
            <p class="result-label">HIGH RISK of Heart Disease</p>
            <p class="result-prob">Estimated probability: <strong>{prob_pct:.1f}%</strong> &nbsp;·&nbsp; Model threshold: 50%</p>
            <div class="prob-bar-container">
                <div class="prob-bar-fill" style="width:{prob_pct:.1f}%"></div>
            </div>
            <p style="font-size:0.82rem; opacity:0.8; margin:0;">
                The model's decision trees voted majority <strong>disease present</strong>.
                Please consult a cardiologist for clinical evaluation.
            </p>
        </div>
        """, unsafe_allow_html=True)
    else:
        st.markdown(f"""
        <div class="result-low">
            <div class="result-icon">✅</div>
            <p class="result-label">LOW RISK of Heart Disease</p>
            <p class="result-prob">Estimated probability: <strong>{prob_pct:.1f}%</strong> &nbsp;·&nbsp; Model threshold: 50%</p>
            <div class="prob-bar-container">
                <div class="prob-bar-fill" style="width:{prob_pct:.1f}%"></div>
            </div>
            <p style="font-size:0.82rem; opacity:0.8; margin:0;">
                The model's decision trees voted majority <strong>no disease</strong>.
                Maintain a heart-healthy lifestyle and continue regular checkups.
            </p>
        </div>
        """, unsafe_allow_html=True)

    # ── Input summary ────────────────────────────────────────────────────────
    st.markdown("<br>", unsafe_allow_html=True)
    st.markdown("**Your entered values at a glance:**")
    cp_map    = {0:"Typical angina", 1:"Atypical angina", 2:"Non-anginal", 3:"Asymptomatic"}
    thal_map  = {1:"Normal", 2:"Fixed defect", 3:"Reversable defect"}
    slope_map = {0:"Upsloping", 1:"Flat", 2:"Downsloping"}
    ecg_map   = {0:"Normal", 1:"ST-T abnormality", 2:"LV hypertrophy"}

    chip_data = [
        ("Age", f"{age} yrs"), ("Sex", "Male" if sex==1 else "Female"),
        ("Chest pain", cp_map[cp]), ("Blood pressure", f"{trestbps} mm Hg"),
        ("Cholesterol", f"{chol} mg/dl"), ("Fasting BS", "High" if fbs else "Normal"),
        ("Resting ECG", ecg_map[restecg]), ("Max HR", f"{thalach} bpm"),
        ("Exercise angina", "Yes" if exang else "No"), ("ST depression", f"{oldpeak:.1f} mm"),
        ("ST slope", slope_map[slope]), ("Major vessels", str(ca)),
        ("Thalassemia", thal_map[thal]),
    ]
    cols = st.columns(4)
    for i, (label, val) in enumerate(chip_data):
        with cols[i % 4]:
            st.markdown(f"""
            <div class="factor-chip"><b>{label}</b><br>{val}</div>
            """, unsafe_allow_html=True)


# ══════════════════════════════════════════════════════════════════════════════
# HOW IT WORKS SECTION (always visible)
# ══════════════════════════════════════════════════════════════════════════════
st.markdown("<br><br>", unsafe_allow_html=True)
st.markdown('<div class="section-header">⚙️ How the Risk Score Is Calculated</div>', unsafe_allow_html=True)

hc1, hc2, hc3, hc4 = st.columns(4)
steps = [
    ("1", "Feature Scaling",
     "All 13 inputs are normalized via StandardScaler so no single variable dominates by raw magnitude."),
    ("2", "Random Forest",
     "100+ decision trees each independently classify the patient using random subsets of features."),
    ("3", "Vote Aggregation",
     "Votes are tallied. The majority class — disease (1) or no disease (0) — becomes the prediction."),
    ("4", "Probability Output",
     "The fraction of trees voting 'disease' is the risk probability shown as a percentage."),
]
for col, (num, title, desc) in zip([hc1, hc2, hc3, hc4], steps):
    with col:
        st.markdown(f"""
        <div class="how-card">
            <div class="how-num">{num}</div>
            <div class="how-title">{title}</div>
            <div class="how-desc">{desc}</div>
        </div>
        """, unsafe_allow_html=True)

# ── Threshold bar ────────────────────────────────────────────────────────────
st.markdown("<br>", unsafe_allow_html=True)
st.markdown("**Classification threshold — 50%**")
st.markdown("""
<div class="threshold-bar">
    <div class="thresh-low">✓ Low Risk &nbsp; (probability &lt; 50%)</div>
    <div class="thresh-high">⚠ High Risk &nbsp; (probability ≥ 50%)</div>
</div>
<p style="font-size:0.78rem; color:#888; margin-top:6px;">
    The model outputs prediction = 0 (no disease) when &lt;50% of trees vote disease, and prediction = 1 (disease) otherwise.
    The raw probability score gives finer granularity — e.g. 48% vs 52% are both near-threshold cases worth clinical attention.
</p>
""", unsafe_allow_html=True)

# ── Feature importance note ──────────────────────────────────────────────────
st.markdown("<br>", unsafe_allow_html=True)
st.markdown("**Key features by typical model importance (Heart disease dataset):**")

imp_col1, imp_col2 = st.columns(2)
with imp_col1:
    importance_items = [
        ("🔴 Very high", ["Thalassemia (thal)", "ST depression (oldpeak)", "Chest pain type (cp)"]),
        ("🟠 High",      ["Max heart rate (thalach)", "Major vessels (ca)", "Exercise angina (exang)"]),
    ]
    for level, features in importance_items:
        st.markdown(f"**{level}:** {', '.join(features)}")

with imp_col2:
    importance_items2 = [
        ("🟡 Medium", ["Age", "ST slope", "Sex", "Resting blood pressure"]),
        ("🔵 Lower",  ["Cholesterol", "Resting ECG", "Fasting blood sugar"]),
    ]
    for level, features in importance_items2:
        st.markdown(f"**{level}:** {', '.join(features)}")

# ── Disclaimer ───────────────────────────────────────────────────────────────
st.markdown("""
<div class="disclaimer">
    ⚠️ <strong>Medical Disclaimer:</strong> This tool is for educational and research purposes only.
    It is not a substitute for professional medical advice, diagnosis, or treatment.
    The model is trained on the Cleveland Heart Disease dataset (303 patients) and has known limitations.
    Always consult a qualified cardiologist for clinical decisions.
    &nbsp;|&nbsp; <strong>Data source:</strong> UCI ML Repository — Heart Disease Dataset
    &nbsp;|&nbsp; <strong>Model:</strong> Scikit-learn RandomForestClassifier + StandardScaler
</div>
""", unsafe_allow_html=True)