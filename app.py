"""
app.py
------
FactRadar — AI-powered Fake News Detection
Built by Vanisha Rathore | AI/ML Engineer
"""

import os
import sys
import pandas as pd
import streamlit as st
import plotly.graph_objects as go
import plotly.express as px
from datetime import datetime

# Ensure src/ is on the path
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "src"))
from predict import load_model, predict

# ──────────────────────────────────────────────
# Page Configuration
# ──────────────────────────────────────────────
st.set_page_config(
    page_title="FactRadar — Fake News Detector",
    page_icon="📡",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ──────────────────────────────────────────────
# Session State Init
# ──────────────────────────────────────────────
if "history" not in st.session_state:
    st.session_state.history = []
if "total_analyzed" not in st.session_state:
    st.session_state.total_analyzed = 0
if "total_fake" not in st.session_state:
    st.session_state.total_fake = 0
if "total_real" not in st.session_state:
    st.session_state.total_real = 0

# ──────────────────────────────────────────────
# CSS — Purple-Blue Techy Theme
# ──────────────────────────────────────────────
st.markdown("""
<style>
    @import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;600;700;800&display=swap');

    html, body, [class*="css"] {
        font-family: 'Inter', sans-serif;
    }

    /* ── Background ── */
    .stApp {
        background: linear-gradient(135deg, #0f0c29, #302b63, #24243e);
        min-height: 100vh;
    }

    /* ── Main Title ── */
    .main-title {
        font-size: 3rem;
        font-weight: 800;
        text-align: center;
        background: linear-gradient(90deg, #a78bfa, #60a5fa, #818cf8);
        -webkit-background-clip: text;
        -webkit-text-fill-color: transparent;
        letter-spacing: -1px;
        margin-bottom: 0.1rem;
    }
    .subtitle {
        text-align: center;
        color: #94a3b8;
        font-size: 1.05rem;
        margin-bottom: 0.5rem;
    }
    .byline {
        text-align: center;
        color: #7c3aed;
        font-size: 0.85rem;
        font-weight: 600;
        letter-spacing: 1px;
        text-transform: uppercase;
        margin-bottom: 2rem;
    }

    /* ── Metric Cards ── */
    .metric-card {
        background: linear-gradient(135deg, #1e1b4b88, #312e8188);
        border: 1px solid #4f46e566;
        border-radius: 16px;
        padding: 20px 16px;
        text-align: center;
        backdrop-filter: blur(10px);
    }
    .metric-value {
        font-size: 1.9rem;
        font-weight: 800;
        background: linear-gradient(90deg, #a78bfa, #60a5fa);
        -webkit-background-clip: text;
        -webkit-text-fill-color: transparent;
    }
    .metric-label {
        font-size: 0.8rem;
        color: #94a3b8;
        text-transform: uppercase;
        letter-spacing: 1px;
        margin-top: 4px;
    }

    /* ── Result Cards ── */
    .result-fake {
        background: linear-gradient(135deg, #ff000015, #dc262622);
        border: 2px solid #ef4444;
        border-radius: 20px;
        padding: 28px 36px;
        text-align: center;
        margin-top: 16px;
        box-shadow: 0 0 30px #ef444433;
    }
    .result-real {
        background: linear-gradient(135deg, #00ff8815, #10b98122);
        border: 2px solid #10b981;
        border-radius: 20px;
        padding: 28px 36px;
        text-align: center;
        margin-top: 16px;
        box-shadow: 0 0 30px #10b98133;
    }
    .result-label {
        font-size: 2.2rem;
        font-weight: 800;
        color: white;
        margin-bottom: 8px;
    }
    .result-sublabel {
        font-size: 1rem;
        color: #cbd5e1;
    }

    /* ── Text Area ── */
    .stTextArea textarea {
        background: #1e1b4b !important;
        border: 1px solid #4f46e5 !important;
        border-radius: 12px !important;
        color: #e2e8f0 !important;
        font-size: 0.95rem !important;
    }
    .stTextArea textarea:focus {
        border-color: #818cf8 !important;
        box-shadow: 0 0 0 3px #4f46e533 !important;
    }

    /* ── Buttons ── */
    .stButton > button {
        background: linear-gradient(90deg, #7c3aed, #2563eb) !important;
        color: white !important;
        border: none !important;
        border-radius: 12px !important;
        font-weight: 700 !important;
        font-size: 1rem !important;
        padding: 12px 32px !important;
        transition: all 0.3s ease !important;
        box-shadow: 0 4px 20px #7c3aed44 !important;
    }
    .stButton > button:hover {
        transform: translateY(-2px) !important;
        box-shadow: 0 8px 30px #7c3aed66 !important;
    }

    /* ── Tabs ── */
    .stTabs [data-baseweb="tab-list"] {
        background: #1e1b4b88;
        border-radius: 12px;
        padding: 4px;
        gap: 4px;
    }
    .stTabs [data-baseweb="tab"] {
        border-radius: 8px;
        color: #94a3b8 !important;
        font-weight: 600;
    }
    .stTabs [aria-selected="true"] {
        background: linear-gradient(90deg, #7c3aed, #2563eb) !important;
        color: white !important;
    }

    /* ── Sidebar ── */
    [data-testid="stSidebar"] {
        background: linear-gradient(180deg, #0f0c29, #1e1b4b) !important;
        border-right: 1px solid #4f46e533;
    }
    [data-testid="stSidebar"] * { color: #e2e8f0 !important; }

    /* ── About Card ── */
    .about-card {
        background: linear-gradient(135deg, #1e1b4b, #312e81);
        border: 1px solid #4f46e5;
        border-radius: 20px;
        padding: 32px;
        text-align: center;
        margin-bottom: 24px;
    }
    .about-avatar {
        width: 90px;
        height: 90px;
        border-radius: 50%;
        background: linear-gradient(135deg, #7c3aed, #2563eb);
        display: flex;
        align-items: center;
        justify-content: center;
        font-size: 2.5rem;
        margin: 0 auto 16px auto;
        border: 3px solid #818cf8;
    }
    .about-name {
        font-size: 1.5rem;
        font-weight: 800;
        background: linear-gradient(90deg, #a78bfa, #60a5fa);
        -webkit-background-clip: text;
        -webkit-text-fill-color: transparent;
        margin-bottom: 4px;
    }
    .about-role {
        color: #94a3b8;
        font-size: 0.9rem;
        letter-spacing: 1px;
        text-transform: uppercase;
    }

    /* ── History Table ── */
    .history-row-fake {
        background: #dc262611;
        border-left: 3px solid #ef4444;
        border-radius: 8px;
        padding: 10px 16px;
        margin-bottom: 8px;
        color: #fca5a5;
        font-size: 0.9rem;
    }
    .history-row-real {
        background: #10b98111;
        border-left: 3px solid #10b981;
        border-radius: 8px;
        padding: 10px 16px;
        margin-bottom: 8px;
        color: #6ee7b7;
        font-size: 0.9rem;
    }

    /* ── Misc ── */
    hr { border-color: #4f46e533 !important; }
    #MainMenu {visibility: hidden;}
    footer {visibility: hidden;}
    label { color: #94a3b8 !important; font-weight: 600 !important; }
    .stMetric { background: #1e1b4b88; border-radius: 12px; padding: 12px; }
</style>
""", unsafe_allow_html=True)


# ──────────────────────────────────────────────
# Load Model
# ──────────────────────────────────────────────
MODEL_PATH = os.path.join(os.path.dirname(__file__), "models", "fake_news_model.pkl")

@st.cache_resource(show_spinner="📡 Initializing FactRadar AI...")
def get_model():
    try:
        return load_model(MODEL_PATH)
    except FileNotFoundError:
        return None


# ──────────────────────────────────────────────
# Sidebar
# ──────────────────────────────────────────────
with st.sidebar:
    st.markdown("""
    <div style='text-align:center; padding: 16px 0 8px 0;'>
        <div style='font-size:2.5rem;'>📡</div>
        <div style='font-size:1.4rem; font-weight:800; background: linear-gradient(90deg,#a78bfa,#60a5fa);
             -webkit-background-clip:text; -webkit-text-fill-color:transparent;'>FactRadar</div>
        <div style='font-size:0.75rem; color:#64748b; letter-spacing:2px; text-transform:uppercase;'>AI News Detector</div>
    </div>
    """, unsafe_allow_html=True)

    st.markdown("---")
    st.markdown("### 📖 How it works")
    st.markdown("""
    1. 📝 **Paste** any news article
    2. 🔍 Click **Scan Article**
    3. 📊 Get **verdict + confidence**

    Uses **TF-IDF** + **Logistic Regression**
    trained on **44,898** labeled articles.
    """)

    st.markdown("---")
    st.markdown("### ⚙️ Model Specs")
    st.markdown("""
    - 🧠 **Algorithm:** Logistic Regression
    - 📚 **Vocabulary:** 100K terms
    - 🔗 **N-grams:** Unigrams + Bigrams
    - 🎯 **Accuracy:** 99.16%
    - 📦 **Train size:** 35,911 articles
    """)

    st.markdown("---")

    # Session Stats
    st.markdown("### 📊 Session Stats")
    s1, s2 = st.columns(2)
    s1.metric("Analyzed", st.session_state.total_analyzed)
    s2.metric("Fake Found", st.session_state.total_fake)

    st.markdown("---")
    st.caption("⚠️ For educational purposes only. Always verify news through trusted sources.")


# ──────────────────────────────────────────────
# Header
# ──────────────────────────────────────────────
st.markdown('<div class="main-title">📡 FactRadar</div>', unsafe_allow_html=True)
st.markdown('<div class="subtitle">AI-Powered Fake News Detection System</div>', unsafe_allow_html=True)
st.markdown('<div class="byline">Built by Vanisha Rathore · AI/ML Engineer</div>', unsafe_allow_html=True)

# ── Metric Cards Row ──
c1, c2, c3, c4 = st.columns(4)
with c1:
    st.markdown("""<div class="metric-card">
        <div class="metric-value">44,898</div>
        <div class="metric-label">📰 Articles Trained</div>
    </div>""", unsafe_allow_html=True)
with c2:
    st.markdown("""<div class="metric-card">
        <div class="metric-value">99.16%</div>
        <div class="metric-label">🎯 Model Accuracy</div>
    </div>""", unsafe_allow_html=True)
with c3:
    st.markdown("""<div class="metric-card">
        <div class="metric-value">99.13%</div>
        <div class="metric-label">⚡ F1 Score</div>
    </div>""", unsafe_allow_html=True)
with c4:
    st.markdown("""<div class="metric-card">
        <div class="metric-value">&lt; 1s</div>
        <div class="metric-label">🚀 Response Time</div>
    </div>""", unsafe_allow_html=True)

st.markdown("<br>", unsafe_allow_html=True)

# ──────────────────────────────────────────────
# Check Model
# ──────────────────────────────────────────────
model = get_model()
if model is None:
    st.error(
        "⚠️ **Model not found!** Run this first:\n"
        "```bash\npython src/train.py\n```"
    )
    st.stop()

# ──────────────────────────────────────────────
# Tabs
# ──────────────────────────────────────────────
tab1, tab2, tab3 = st.tabs(["🔍  Analyze Article", "🕘  History", "👤  About Me"])


# ════════════════════════════════════════════
# TAB 1 — Analyzer
# ════════════════════════════════════════════
with tab1:
    st.markdown("### 📰 Paste Your News Article")

    article_text = st.text_area(
        label="article_input",
        placeholder=(
            "Paste any news article here — headline, body, or both...\n\n"
            "Example: Federal Reserve holds interest rates steady as inflation cools toward the 2% target..."
        ),
        height=220,
        label_visibility="collapsed",
    )

    col_l, col_m, col_r = st.columns([1.5, 2, 1.5])
    with col_m:
        analyze_btn = st.button("📡 Scan Article", use_container_width=True, type="primary")

    if analyze_btn:
        if not article_text.strip():
            st.warning("⚠️ Please paste some article text first.")
        elif len(article_text.split()) < 10:
            st.warning("⚠️ Please provide at least 10 words for an accurate prediction.")
        else:
            with st.spinner("📡 Scanning article with FactRadar AI..."):
                try:
                    result = predict(article_text, model, preprocess=True)
                except Exception as e:
                    st.error(f"Prediction error: {e}")
                    st.stop()

            # Update session stats
            st.session_state.total_analyzed += 1
            if result["label_id"] == 0:
                st.session_state.total_fake += 1
            else:
                st.session_state.total_real += 1

            # Save to history
            st.session_state.history.append({
                "Time": datetime.now().strftime("%H:%M:%S"),
                "Preview": article_text[:80].replace("\n", " ") + "...",
                "Verdict": result["label"],
                "Confidence": f"{result['confidence']:.1%}",
                "label_id": result["label_id"],
            })

            st.markdown("---")
            st.markdown("### 📊 FactRadar Results")

            is_fake = result["label_id"] == 0

            # ── Left: Verdict | Right: Gauge ──
            left, right = st.columns([1, 1])

            with left:
                if is_fake:
                    st.markdown("""
                    <div class="result-fake">
                        <div class="result-label">🚨 FAKE NEWS</div>
                        <div class="result-sublabel">This article shows signs of being misleading or fabricated.</div>
                    </div>""", unsafe_allow_html=True)
                else:
                    st.markdown("""
                    <div class="result-real">
                        <div class="result-label">✅ REAL NEWS</div>
                        <div class="result-sublabel">This article appears credible and trustworthy.</div>
                    </div>""", unsafe_allow_html=True)

                st.markdown("<br>", unsafe_allow_html=True)

                # Probability bars
                st.markdown("#### 📈 Probability Breakdown")
                fa, fb = st.columns(2)
                with fa:
                    fake_pct = result["fake_prob"] * 100
                    st.metric("🚨 Fake", f"{fake_pct:.1f}%")
                    st.progress(result["fake_prob"])
                with fb:
                    real_pct = result["real_prob"] * 100
                    st.metric("✅ Real", f"{real_pct:.1f}%")
                    st.progress(result["real_prob"])

            with right:
                # Confidence gauge
                confidence_pct = result["confidence"] * 100
                needle_color = "#ef4444" if is_fake else "#10b981"

                fig = go.Figure(go.Indicator(
                    mode="gauge+number",
                    value=confidence_pct,
                    number={"suffix": "%", "font": {"size": 38, "color": needle_color}},
                    title={"text": "Confidence Score", "font": {"size": 16, "color": "#94a3b8"}},
                    gauge={
                        "axis": {"range": [0, 100], "tickcolor": "#475569", "tickwidth": 1},
                        "bar": {"color": needle_color},
                        "bgcolor": "#1e1b4b",
                        "borderwidth": 0,
                        "steps": [
                            {"range": [0, 50],  "color": "#1e293b"},
                            {"range": [50, 75], "color": "#1e1b4b"},
                            {"range": [75, 100],"color": "#312e81"},
                        ],
                        "threshold": {
                            "line": {"color": needle_color, "width": 4},
                            "thickness": 0.85,
                            "value": confidence_pct,
                        },
                    },
                ))
                fig.update_layout(
                    height=300,
                    margin=dict(t=50, b=10, l=30, r=30),
                    paper_bgcolor="rgba(0,0,0,0)",
                    font={"family": "Inter", "color": "#e2e8f0"},
                )
                st.plotly_chart(fig, use_container_width=True)

            # ── Verification Tips ──
            st.markdown("---")
            st.markdown("#### 💡 What should you do?")
            if is_fake:
                st.error(
                    "🔎 **Flagged as potentially fake.** Recommended steps:\n"
                    "- Cross-check with Reuters, AP News, or BBC\n"
                    "- Look for original sources and citations\n"
                    "- Verify on Snopes.com or FactCheck.org\n"
                    "- Check the publication domain and author credentials"
                )
            else:
                st.success(
                    "✅ **Appears credible!** Still good practice to:\n"
                    "- Confirm the original source URL\n"
                    "- Check the author's credentials\n"
                    "- Look for corroboration from multiple outlets"
                )

            # ── Download Report ──
            report_text = f"""
FactRadar — News Analysis Report
==================================
Generated  : {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}
Built by   : Vanisha Rathore | AI/ML Engineer

VERDICT    : {result['label']}
Confidence : {result['confidence']:.2%}
Fake Prob  : {result['fake_prob']:.2%}
Real Prob  : {result['real_prob']:.2%}

Article Preview:
{article_text[:300]}...
==================================
FactRadar — Powered by scikit-learn & Streamlit
            """.strip()

            st.markdown("<br>", unsafe_allow_html=True)
            col_dl1, col_dl2, col_dl3 = st.columns([1.5, 2, 1.5])
            with col_dl2:
                st.download_button(
                    label="📥 Download Analysis Report",
                    data=report_text,
                    file_name=f"factradar_report_{datetime.now().strftime('%Y%m%d_%H%M%S')}.txt",
                    mime="text/plain",
                    use_container_width=True,
                )


# ════════════════════════════════════════════
# TAB 2 — History
# ════════════════════════════════════════════
with tab2:
    st.markdown("### 🕘 Prediction History")
    st.caption("All articles analyzed during this session.")

    if not st.session_state.history:
        st.info("📭 No predictions yet. Go to **Analyze Article** tab to get started!")
    else:
        # Summary mini-metrics
        h1, h2, h3 = st.columns(3)
        h1.metric("Total Analyzed", st.session_state.total_analyzed)
        h2.metric("🚨 Fake Detected", st.session_state.total_fake)
        h3.metric("✅ Real Detected", st.session_state.total_real)

        st.markdown("<br>", unsafe_allow_html=True)

        # Donut chart of session results
        if st.session_state.total_analyzed > 0:
            fig_pie = go.Figure(go.Pie(
                labels=["Fake", "Real"],
                values=[st.session_state.total_fake, st.session_state.total_real],
                hole=0.6,
                marker_colors=["#ef4444", "#10b981"],
                textinfo="percent+label",
                textfont={"color": "white", "size": 13},
            ))
            fig_pie.update_layout(
                height=280,
                margin=dict(t=20, b=20, l=20, r=20),
                paper_bgcolor="rgba(0,0,0,0)",
                showlegend=False,
                font={"family": "Inter", "color": "#e2e8f0"},
            )
            pc1, pc2, pc3 = st.columns([1, 2, 1])
            with pc2:
                st.plotly_chart(fig_pie, use_container_width=True)

        st.markdown("#### 📋 Article Log")

        # Render each history entry
        for i, entry in enumerate(reversed(st.session_state.history)):
            css_class = "history-row-fake" if entry["label_id"] == 0 else "history-row-real"
            icon = "🚨" if entry["label_id"] == 0 else "✅"
            st.markdown(f"""
            <div class="{css_class}">
                <strong>{icon} {entry['Verdict']}</strong> &nbsp;·&nbsp; 
                Confidence: <strong>{entry['Confidence']}</strong> &nbsp;·&nbsp; 
                Time: {entry['Time']}<br>
                <span style='opacity:0.7; font-size:0.85rem;'>{entry['Preview']}</span>
            </div>
            """, unsafe_allow_html=True)

        st.markdown("<br>", unsafe_allow_html=True)
        if st.button("🗑️ Clear History"):
            st.session_state.history = []
            st.session_state.total_analyzed = 0
            st.session_state.total_fake = 0
            st.session_state.total_real = 0
            st.rerun()


# ════════════════════════════════════════════
# TAB 3 — About Me
# ════════════════════════════════════════════
with tab3:
    st.markdown("### 👤 About the Developer")

    ac1, ac2, ac3 = st.columns([1, 2, 1])
    with ac2:
        st.markdown("""
        <div class="about-card">
            <div class="about-avatar">👩‍💻</div>
            <div class="about-name">Vanisha Rathore</div>
            <div class="about-role">AI/ML Engineer</div>
            <br>
            <div style='color:#cbd5e1; font-size:0.95rem; line-height:1.7;'>
                Passionate about building intelligent systems that solve real-world problems.
                FactRadar is an end-to-end NLP project that detects misinformation 
                using classical machine learning techniques.
            </div>
        </div>
        """, unsafe_allow_html=True)

    st.markdown("---")

    # Project highlights
    st.markdown("### 🚀 Project Highlights")
    p1, p2, p3 = st.columns(3)

    with p1:
        st.markdown("""<div class="metric-card">
            <div style='font-size:2rem;'>🧠</div>
            <div class="metric-value" style='font-size:1.1rem;'>NLP Pipeline</div>
            <div class="metric-label">TF-IDF · Bigrams · Stopword Removal</div>
        </div>""", unsafe_allow_html=True)

    with p2:
        st.markdown("""<div class="metric-card">
            <div style='font-size:2rem;'>📊</div>
            <div class="metric-value" style='font-size:1.1rem;'>99.16% Accuracy</div>
            <div class="metric-label">Logistic Regression Classifier</div>
        </div>""", unsafe_allow_html=True)

    with p3:
        st.markdown("""<div class="metric-card">
            <div style='font-size:2rem;'>⚡</div>
            <div class="metric-value" style='font-size:1.1rem;'>Real-Time</div>
            <div class="metric-label">Instant predictions · &lt;1 second</div>
        </div>""", unsafe_allow_html=True)

    st.markdown("<br>", unsafe_allow_html=True)
    st.markdown("### 🛠️ Tech Stack")

    t1, t2, t3, t4 = st.columns(4)
    for col, icon, name, desc in [
        (t1, "🐍", "Python 3.x",      "Core language"),
        (t2, "🤖", "scikit-learn",     "ML framework"),
        (t3, "📝", "NLTK",            "Text processing"),
        (t4, "🌐", "Streamlit",        "Web interface"),
    ]:
        with col:
            st.markdown(f"""<div class="metric-card">
                <div style='font-size:1.6rem;'>{icon}</div>
                <div style='font-weight:700; color:#a78bfa; font-size:0.95rem;'>{name}</div>
                <div class="metric-label">{desc}</div>
            </div>""", unsafe_allow_html=True)

    st.markdown("<br>", unsafe_allow_html=True)
    st.markdown("### 📈 Dataset Overview")

    d1, d2, d3, d4 = st.columns(4)
    for col, val, label in [
        (d1, "23,481", "🚨 Fake Articles"),
        (d2, "21,417", "✅ Real Articles"),
        (d3, "44,898", "📦 Total Dataset"),
        (d4,  "80/20", "✂️ Train/Test Split"),
    ]:
        with col:
            st.markdown(f"""<div class="metric-card">
                <div class="metric-value">{val}</div>
                <div class="metric-label">{label}</div>
            </div>""", unsafe_allow_html=True)


# ──────────────────────────────────────────────
# Footer
# ──────────────────────────────────────────────
st.markdown("<br><br>", unsafe_allow_html=True)
st.markdown("""
<div style='text-align:center; color:#475569; font-size:0.82rem; padding:16px 0;
     border-top: 1px solid #4f46e533;'>
    📡 <strong style='color:#7c3aed;'>FactRadar</strong> &nbsp;·&nbsp;
    Built by <strong style='color:#818cf8;'>Vanisha Rathore</strong> &nbsp;·&nbsp;
    Powered by Python · scikit-learn · Streamlit &nbsp;·&nbsp;
    For educational purposes only
</div>
""", unsafe_allow_html=True)