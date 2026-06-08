"""
app.py  (UPGRADED)
------------------
FactRadar — AI-Powered Fake News Detection
Built by Vanisha Rathore | AI/ML Engineer

UPGRADES FROM ORIGINAL:
  - Ensemble prediction: LR + XGBoost (+ RoBERTa if available)
  - Explainable AI: LIME word highlighting + importance chart
  - URL Reputation Analyzer tab
  - Feedback loop (👍/👎) after every prediction
  - Dashboard tab with live stats
  - All original features preserved
"""

import os, sys
import pandas as pd
import streamlit as st
import plotly.graph_objects as go
import plotly.express as px
from datetime import datetime

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "src"))
from predict      import load_model, predict, load_ensemble_models, ensemble_predict
from explain      import get_lime_explanation
from url_analyzer import analyze_url
from feedback     import save_feedback, get_feedback_stats, load_feedback

# ── Page config ───────────────────────────────────────────────────────────────
st.set_page_config(
    page_title="FactRadar — Fake News Detector",
    page_icon="📡", layout="wide",
    initial_sidebar_state="expanded",
)

# ── Session state ─────────────────────────────────────────────────────────────
for key, default in [
    ("history", []), ("total_analyzed", 0),
    ("total_fake", 0), ("total_real", 0),
    ("pending_feedback", None), ("confidence_sum", 0.0),
]:
    if key not in st.session_state:
        st.session_state[key] = default

# ── CSS ───────────────────────────────────────────────────────────────────────
st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;600;700;800&display=swap');
html,body,[class*="css"]{font-family:'Inter',sans-serif;}
.stApp{background:linear-gradient(135deg,#0f0c29,#302b63,#24243e);min-height:100vh;}
.main-title{font-size:3rem;font-weight:800;text-align:center;
  background:linear-gradient(90deg,#a78bfa,#60a5fa,#818cf8);
  -webkit-background-clip:text;-webkit-text-fill-color:transparent;letter-spacing:-1px;}
.subtitle{text-align:center;color:#94a3b8;font-size:1.05rem;margin-bottom:.3rem;}
.byline{text-align:center;color:#7c3aed;font-size:.85rem;font-weight:600;
  letter-spacing:1px;text-transform:uppercase;margin-bottom:1.5rem;}
.metric-card{background:linear-gradient(135deg,#1e1b4b88,#312e8188);
  border:1px solid #4f46e566;border-radius:16px;padding:20px 16px;text-align:center;}
.metric-value{font-size:1.9rem;font-weight:800;background:linear-gradient(90deg,#a78bfa,#60a5fa);
  -webkit-background-clip:text;-webkit-text-fill-color:transparent;}
.metric-label{font-size:.8rem;color:#94a3b8;text-transform:uppercase;letter-spacing:1px;margin-top:4px;}
.result-fake{background:linear-gradient(135deg,#ff000015,#dc262622);border:2px solid #ef4444;
  border-radius:20px;padding:28px 36px;text-align:center;margin-top:16px;box-shadow:0 0 30px #ef444433;}
.result-real{background:linear-gradient(135deg,#00ff8815,#10b98122);border:2px solid #10b981;
  border-radius:20px;padding:28px 36px;text-align:center;margin-top:16px;box-shadow:0 0 30px #10b98133;}
.result-label{font-size:2.2rem;font-weight:800;color:white;margin-bottom:8px;}
.result-sublabel{font-size:1rem;color:#cbd5e1;}
.model-card{background:#1e1b4b88;border:1px solid #4f46e544;border-radius:12px;
  padding:14px 18px;margin-bottom:8px;}
.model-name{font-size:.8rem;color:#94a3b8;text-transform:uppercase;letter-spacing:1px;}
.model-verdict{font-size:1.1rem;font-weight:700;color:white;margin:4px 0;}
.model-conf{font-size:.85rem;color:#a78bfa;}
.xai-box{background:#1e1b4b88;border:1px solid #4f46e544;border-radius:12px;
  padding:16px;margin-top:12px;line-height:1.9;font-size:.95rem;color:#e2e8f0;}
.stTextArea textarea{background:#1e1b4b!important;border:1px solid #4f46e5!important;
  border-radius:12px!important;color:#e2e8f0!important;font-size:.95rem!important;}
.stButton>button{background:linear-gradient(90deg,#7c3aed,#2563eb)!important;
  color:white!important;border:none!important;border-radius:12px!important;
  font-weight:700!important;font-size:1rem!important;padding:12px 32px!important;
  box-shadow:0 4px 20px #7c3aed44!important;}
.stTabs [data-baseweb="tab-list"]{background:#1e1b4b88;border-radius:12px;padding:4px;gap:4px;}
.stTabs [data-baseweb="tab"]{border-radius:8px;color:#94a3b8!important;font-weight:600;}
.stTabs [aria-selected="true"]{background:linear-gradient(90deg,#7c3aed,#2563eb)!important;color:white!important;}
[data-testid="stSidebar"]{background:linear-gradient(180deg,#0f0c29,#1e1b4b)!important;border-right:1px solid #4f46e533;}
[data-testid="stSidebar"] *{color:#e2e8f0!important;}
hr{border-color:#4f46e533!important;}
#MainMenu{visibility:hidden;}footer{visibility:hidden;}
label{color:#94a3b8!important;font-weight:600!important;}
.history-row-fake{background:#dc262611;border-left:3px solid #ef4444;border-radius:8px;
  padding:10px 16px;margin-bottom:8px;color:#fca5a5;font-size:.9rem;}
.history-row-real{background:#10b98111;border-left:3px solid #10b981;border-radius:8px;
  padding:10px 16px;margin-bottom:8px;color:#6ee7b7;font-size:.9rem;}
.about-card{background:linear-gradient(135deg,#1e1b4b,#312e81);border:1px solid #4f46e5;
  border-radius:20px;padding:32px;text-align:center;margin-bottom:24px;}
.about-name{font-size:1.5rem;font-weight:800;background:linear-gradient(90deg,#a78bfa,#60a5fa);
  -webkit-background-clip:text;-webkit-text-fill-color:transparent;margin-bottom:4px;}
.about-role{color:#94a3b8;font-size:.9rem;letter-spacing:1px;text-transform:uppercase;}
</style>
""", unsafe_allow_html=True)


# ── Model loading ─────────────────────────────────────────────────────────────
MODEL_PATH  = os.path.join(os.path.dirname(__file__), "models", "fake_news_model.pkl")
MODELS_DIR  = os.path.join(os.path.dirname(__file__), "models")

@st.cache_resource(show_spinner="📡 Loading FactRadar ensemble models...")
def get_legacy_model():
    try:    return load_model(MODEL_PATH)
    except: return None

@st.cache_resource(show_spinner="📡 Loading ensemble artifacts...")
def get_ensemble():
    return load_ensemble_models(MODELS_DIR)

legacy_model = get_legacy_model()
ensemble     = get_ensemble()
has_ensemble = bool(ensemble.get("lr") and ensemble.get("xgb"))


# ── Sidebar ───────────────────────────────────────────────────────────────────
with st.sidebar:
    st.markdown("""
    <div style='text-align:center;padding:16px 0 8px 0;'>
      <div style='font-size:2.5rem;'>📡</div>
      <div style='font-size:1.4rem;font-weight:800;background:linear-gradient(90deg,#a78bfa,#60a5fa);
           -webkit-background-clip:text;-webkit-text-fill-color:transparent;'>FactRadar</div>
      <div style='font-size:.75rem;color:#64748b;letter-spacing:2px;text-transform:uppercase;'>AI News Detector</div>
    </div>""", unsafe_allow_html=True)
    st.markdown("---")

    # Ensemble status
    st.markdown("### 🤖 Active Models")
    lr_ok  = "🟢" if ensemble.get("lr")      else "🔴"
    xgb_ok = "🟢" if ensemble.get("xgb")     else "🔴"
    rob_ok = "🟢" if ensemble.get("roberta") else "⚪"
    st.markdown(f"{lr_ok} Logistic Regression  \n{xgb_ok} XGBoost  \n{rob_ok} RoBERTa *(optional)*")
    st.markdown("---")
    st.markdown("### 📖 How it works")
    st.markdown("""
    1. 📝 Paste any news article
    2. 🔍 Click **Scan Article**
    3. 📊 View ensemble verdict
    4. 💡 See word-level explanation
    5. 👍/👎 Give feedback
    """)
    st.markdown("---")
    st.markdown("### 📊 Session Stats")
    s1, s2 = st.columns(2)
    s1.metric("Analyzed", st.session_state.total_analyzed)
    s2.metric("Fake Found", st.session_state.total_fake)
    st.markdown("---")
    st.caption("⚠️ For educational purposes only.")


# ── Header ────────────────────────────────────────────────────────────────────
st.markdown('<div class="main-title">📡 FactRadar</div>', unsafe_allow_html=True)
st.markdown('<div class="subtitle">AI-Powered Fake News Detection — Ensemble Edition</div>', unsafe_allow_html=True)
st.markdown('<div class="byline">Built by Vanisha Rathore · AI/ML Engineer</div>', unsafe_allow_html=True)

# ── Metric cards ──────────────────────────────────────────────────────────────
c1,c2,c3,c4 = st.columns(4)
for col, val, label in [
    (c1, "44,898",  "📰 Articles Trained"),
    (c2, "99.70%",  "🎯 XGB Accuracy"),
    (c3, "3 Models","🤖 Ensemble Size"),
    (c4, "< 1s",    "⚡ Response Time"),
]:
    with col:
        st.markdown(f'<div class="metric-card"><div class="metric-value">{val}</div>'
                    f'<div class="metric-label">{label}</div></div>', unsafe_allow_html=True)

st.markdown("<br>", unsafe_allow_html=True)

if not legacy_model and not has_ensemble:
    st.error("⚠️ No models found. Run: `python src/train.py`")
    st.stop()

# ── Tabs ──────────────────────────────────────────────────────────────────────
tab1, tab2, tab3, tab4, tab5 = st.tabs([
    "🔍  Analyze", "🌐  URL Check", "📊  Dashboard", "🕘  History", "👤  About"
])


# ════════════════════════════════════════════════════════════════════════════
# TAB 1 — ANALYZE
# ════════════════════════════════════════════════════════════════════════════
with tab1:
    st.markdown("### 📰 Paste Your News Article")
    article_text = st.text_area(
        label="article", label_visibility="collapsed",
        placeholder="Paste any news article here — headline, body, or both...",
        height=220,
    )

    cl, cm, cr = st.columns([1.5,2,1.5])
    with cm:
        scan_btn = st.button("📡 Scan Article", use_container_width=True, type="primary")

    if scan_btn:
        if not article_text.strip():
            st.warning("⚠️ Please paste some article text first.")
        elif len(article_text.split()) < 10:
            st.warning("⚠️ Need at least 10 words for reliable prediction.")
        else:
            with st.spinner("📡 Running ensemble analysis..."):
                try:
                    if has_ensemble:
                        result = ensemble_predict(article_text, ensemble)
                        ens    = result["ensemble"]
                        indiv  = result["individual"]
                    else:
                        # Fallback to legacy single model
                        single = predict(article_text, legacy_model)
                        ens    = single
                        indiv  = {"lr": single}
                        result = {"ensemble": ens, "individual": indiv, "model_count": 1}
                except Exception as e:
                    st.error(f"Prediction error: {e}")
                    st.stop()

            # Update session
            st.session_state.total_analyzed += 1
            if ens["label_id"] == 0:
                st.session_state.total_fake += 1
            else:
                st.session_state.total_real += 1
            st.session_state.confidence_sum += ens["confidence"]

            st.session_state.history.append({
                "Time":       datetime.now().strftime("%H:%M:%S"),
                "Preview":    article_text[:80].replace("\n"," ") + "...",
                "Verdict":    ens["label"],
                "Confidence": f"{ens['confidence']:.1%}",
                "label_id":   ens["label_id"],
            })
            st.session_state.pending_feedback = {
                "text": article_text, "prediction": ens["label"],
                "confidence": ens["confidence"],
            }

            st.markdown("---")
            is_fake = ens["label_id"] == 0

            # ── Layout: left verdict | right gauge ───────────────────────
            left, right = st.columns([1.1, 0.9])

            with left:
                # Verdict card
                card_cls = "result-fake" if is_fake else "result-real"
                icon     = "🚨 FAKE NEWS" if is_fake else "✅ REAL NEWS"
                sub      = ("Likely misleading or fabricated."
                            if is_fake else "Appears credible and trustworthy.")
                st.markdown(f'<div class="{card_cls}"><div class="result-label">{icon}</div>'
                            f'<div class="result-sublabel">{sub}</div></div>',
                            unsafe_allow_html=True)
                st.markdown("<br>", unsafe_allow_html=True)

                # ── Individual model breakdown ────────────────────────────
                st.markdown("#### 🤖 Model Breakdown")
                model_display = {
                    "lr":      ("Logistic Regression", "🔵"),
                    "xgb":     ("XGBoost",             "🟠"),
                    "roberta": ("RoBERTa",              "🟣"),
                }
                for key, (name, dot) in model_display.items():
                    if key in indiv:
                        m = indiv[key]
                        bar_color = "#ef4444" if m["label_id"]==0 else "#10b981"
                        st.markdown(
                            f'<div class="model-card">'
                            f'<span class="model-name">{dot} {name}</span><br>'
                            f'<span class="model-verdict">{m["emoji"]} {m["label"]}</span>'
                            f'<span class="model-conf"> — {m["confidence"]:.1%} confidence</span>'
                            f'</div>',
                            unsafe_allow_html=True,
                        )

                # Ensemble final
                ens_color = "#ef4444" if is_fake else "#10b981"
                st.markdown(
                    f'<div style="background:linear-gradient(135deg,{ens_color}22,{ens_color}11);'
                    f'border:2px solid {ens_color};border-radius:12px;padding:14px 18px;margin-top:8px;">'
                    f'<span style="font-size:.8rem;color:#94a3b8;text-transform:uppercase;'
                    f'letter-spacing:1px;">⚡ Ensemble Final</span><br>'
                    f'<span style="font-size:1.2rem;font-weight:800;color:white;">'
                    f'{ens["emoji"]} {ens["label"]}</span>'
                    f'<span style="color:#a78bfa;font-size:.9rem;"> — {ens["confidence"]:.1%}</span>'
                    f'</div>',
                    unsafe_allow_html=True,
                )

                st.markdown("<br>", unsafe_allow_html=True)
                fa, fb = st.columns(2)
                with fa:
                    st.metric("🚨 Fake Prob", f"{ens['fake_prob']:.1%}")
                    st.progress(ens["fake_prob"])
                with fb:
                    st.metric("✅ Real Prob", f"{ens['real_prob']:.1%}")
                    st.progress(ens["real_prob"])

            with right:
                # Confidence gauge
                conf_pct    = ens["confidence"] * 100
                needle_clr  = "#ef4444" if is_fake else "#10b981"
                fig = go.Figure(go.Indicator(
                    mode="gauge+number", value=conf_pct,
                    number={"suffix":"%","font":{"size":38,"color":needle_clr}},
                    title={"text":"Ensemble Confidence","font":{"size":15,"color":"#94a3b8"}},
                    gauge={
                        "axis":{"range":[0,100],"tickcolor":"#475569","tickwidth":1},
                        "bar":{"color":needle_clr},
                        "bgcolor":"#1e1b4b","borderwidth":0,
                        "steps":[
                            {"range":[0,50],"color":"#1e293b"},
                            {"range":[50,75],"color":"#1e1b4b"},
                            {"range":[75,100],"color":"#312e81"},
                        ],
                        "threshold":{"line":{"color":needle_clr,"width":4},
                                     "thickness":0.85,"value":conf_pct},
                    },
                ))
                fig.update_layout(height=300, margin=dict(t=50,b=10,l=30,r=30),
                                  paper_bgcolor="rgba(0,0,0,0)",
                                  font={"family":"Inter","color":"#e2e8f0"})
                st.plotly_chart(fig, use_container_width=True)

                # Model confidence comparison bar chart
                model_names, model_confs, model_colors = [], [], []
                for key, (name, _) in model_display.items():
                    if key in indiv:
                        model_names.append(name)
                        model_confs.append(round(indiv[key]["confidence"]*100, 1))
                        model_colors.append("#ef4444" if indiv[key]["label_id"]==0 else "#10b981")
                if model_names:
                    fig2 = go.Figure(go.Bar(
                        x=model_names, y=model_confs,
                        marker_color=model_colors,
                        text=[f"{c}%" for c in model_confs],
                        textposition="outside",
                    ))
                    fig2.update_layout(
                        title={"text":"Model Confidence Comparison","font":{"color":"#94a3b8","size":13}},
                        yaxis={"range":[0,110],"color":"#475569"},
                        xaxis={"color":"#475569"},
                        plot_bgcolor="rgba(0,0,0,0)", paper_bgcolor="rgba(0,0,0,0)",
                        font={"family":"Inter","color":"#e2e8f0"},
                        height=240, margin=dict(t=40,b=20,l=10,r=10),
                    )
                    st.plotly_chart(fig2, use_container_width=True)

            # ── XAI Explanation ───────────────────────────────────────────
            st.markdown("---")
            st.markdown("#### 💡 Explainable AI — Why this verdict?")

            with st.spinner("Analyzing word importance..."):
                xai = get_lime_explanation(article_text, ensemble)

            col_xai1, col_xai2 = st.columns([1.2, 0.8])

            with col_xai1:
                st.markdown(f"**Method:** {xai['method']}")
                st.markdown("**Article with highlighted words:**")
                st.markdown(
                    f'<div class="xai-box">{xai["html_highlight"]}</div>',
                    unsafe_allow_html=True,
                )
                st.markdown("""
                <small style='color:#64748b;'>
                🔴 Red = pushes toward FAKE &nbsp;|&nbsp; 🟢 Green = pushes toward REAL
                </small>""", unsafe_allow_html=True)

            with col_xai2:
                if not xai["explanation_df"].empty:
                    df_xai = xai["explanation_df"]
                    colors = ["#ef4444" if d=="FAKE" else "#10b981"
                              for d in df_xai["direction"]]
                    fig3 = go.Figure(go.Bar(
                        x=df_xai["weight"],
                        y=df_xai["word"],
                        orientation="h",
                        marker_color=colors,
                    ))
                    fig3.update_layout(
                        title={"text":"Word Importance","font":{"color":"#94a3b8","size":13}},
                        xaxis={"color":"#475569","title":"Influence"},
                        yaxis={"color":"#e2e8f0"},
                        plot_bgcolor="rgba(0,0,0,0)", paper_bgcolor="rgba(0,0,0,0)",
                        font={"family":"Inter","color":"#e2e8f0"},
                        height=340, margin=dict(t=40,b=20,l=10,r=10),
                    )
                    st.plotly_chart(fig3, use_container_width=True)

                # Top word lists
                if xai["top_fake_words"]:
                    st.markdown("🚨 **Top suspicious words:**")
                    st.markdown(", ".join(
                        f'`{w}`' for w, _ in xai["top_fake_words"][:5]
                    ))
                if xai["top_real_words"]:
                    st.markdown("✅ **Top credibility signals:**")
                    st.markdown(", ".join(
                        f'`{w}`' for w, _ in xai["top_real_words"][:5]
                    ))

            # ── Feedback ──────────────────────────────────────────────────
            st.markdown("---")
            st.markdown("#### 🎯 Was this prediction correct?")
            fb_col1, fb_col2, fb_col3 = st.columns([1,1,3])
            with fb_col1:
                if st.button("👍 Correct", use_container_width=True):
                    pf = st.session_state.pending_feedback
                    if pf:
                        save_feedback(pf["text"], pf["prediction"],
                                      pf["confidence"], "correct")
                        st.success("✅ Feedback saved! Thank you.")
                        st.session_state.pending_feedback = None
            with fb_col2:
                if st.button("👎 Incorrect", use_container_width=True):
                    pf = st.session_state.pending_feedback
                    if pf:
                        save_feedback(pf["text"], pf["prediction"],
                                      pf["confidence"], "incorrect")
                        st.info("📝 Feedback noted. Helps improve the model!")
                        st.session_state.pending_feedback = None

            # ── Verification tips ─────────────────────────────────────────
            st.markdown("---")
            if is_fake:
                st.error("🔎 **Flagged as potentially fake.** Cross-check with Reuters, "
                         "AP News, BBC. Verify on Snopes.com or FactCheck.org.")
            else:
                st.success("✅ **Appears credible.** Still worth verifying the source URL "
                           "and checking author credentials.")

            # ── Download report ───────────────────────────────────────────
            model_lines = "\n".join(
                f"  {k.upper():<12}: {v['label']} ({v['confidence']:.1%})"
                for k, v in indiv.items()
            )
            report_text = f"""
FactRadar — Ensemble Analysis Report
=====================================
Generated  : {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}
Built by   : Vanisha Rathore | AI/ML Engineer

INDIVIDUAL MODELS:
{model_lines}

ENSEMBLE VERDICT : {ens['label']}
Ensemble Conf    : {ens['confidence']:.2%}
Fake Probability : {ens['fake_prob']:.2%}
Real Probability : {ens['real_prob']:.2%}

Article Preview:
{article_text[:400]}...
=====================================
FactRadar — Powered by scikit-learn, XGBoost & Streamlit
            """.strip()

            dl1, dl2, dl3 = st.columns([1.5,2,1.5])
            with dl2:
                st.download_button(
                    "📥 Download Report", report_text,
                    file_name=f"factradar_{datetime.now().strftime('%Y%m%d_%H%M%S')}.txt",
                    mime="text/plain", use_container_width=True,
                )


# ════════════════════════════════════════════════════════════════════════════
# TAB 2 — URL ANALYZER
# ════════════════════════════════════════════════════════════════════════════
with tab2:
    st.markdown("### 🌐 URL Reputation Analyzer")
    st.markdown("Enter a news article URL to check domain credibility.")

    url_input = st.text_input(
        label="url", label_visibility="collapsed",
        placeholder="https://www.reuters.com/article/...",
    )

    u1, u2, u3 = st.columns([1.5,2,1.5])
    with u2:
        url_btn = st.button("🔍 Analyze URL", use_container_width=True, type="primary")

    if url_btn:
        if not url_input.strip():
            st.warning("⚠️ Please enter a URL first.")
        else:
            with st.spinner("🌐 Analyzing domain reputation..."):
                try:
                    url_result = analyze_url(url_input)
                except ValueError as e:
                    st.error(str(e))
                    st.stop()
                except Exception as e:
                    st.error(f"Analysis failed: {e}")
                    st.stop()

            st.markdown("---")
            st.markdown("### 📊 Domain Analysis Results")

            score = url_result["score"]
            color = url_result["verdict_color"]

            res1, res2 = st.columns([1, 1])
            with res1:
                # Score gauge
                fig_url = go.Figure(go.Indicator(
                    mode="gauge+number", value=score,
                    number={"suffix":"/100","font":{"size":42,"color":color}},
                    title={"text":"Credibility Score","font":{"size":16,"color":"#94a3b8"}},
                    gauge={
                        "axis":{"range":[0,100],"tickcolor":"#475569"},
                        "bar":{"color":color},
                        "bgcolor":"#1e1b4b","borderwidth":0,
                        "steps":[
                            {"range":[0,25],"color":"#1e293b"},
                            {"range":[25,50],"color":"#292048"},
                            {"range":[50,75],"color":"#1e2d4b"},
                            {"range":[75,100],"color":"#1a3a2a"},
                        ],
                    },
                ))
                fig_url.update_layout(
                    height=280, margin=dict(t=50,b=10,l=30,r=30),
                    paper_bgcolor="rgba(0,0,0,0)",
                    font={"family":"Inter","color":"#e2e8f0"},
                )
                st.plotly_chart(fig_url, use_container_width=True)

            with res2:
                st.markdown(f"""
                <div class="metric-card" style="text-align:left; margin-bottom:12px;">
                  <div style="font-size:.8rem;color:#94a3b8;text-transform:uppercase;letter-spacing:1px;">Verdict</div>
                  <div style="font-size:1.4rem;font-weight:800;color:{color};">{url_result['verdict']}</div>
                </div>""", unsafe_allow_html=True)

                info_rows = [
                    ("🌐 Domain",     url_result["domain"]),
                    ("🔒 HTTPS",      "✅ Yes" if url_result["is_https"] else "🚨 No"),
                    ("📋 Trusted DB", "✅ Listed" if url_result["is_trusted"] else "❌ Not listed"),
                    ("📅 Domain Age", url_result["whois"].get("creation_date") or "Unknown"),
                    ("🏢 Registrar",  str(url_result["whois"].get("registrar","Unknown"))[:40]),
                ]
                for label, val in info_rows:
                    st.markdown(
                        f'<div style="display:flex;justify-content:space-between;'
                        f'padding:6px 0;border-bottom:1px solid #4f46e522;">'
                        f'<span style="color:#94a3b8;">{label}</span>'
                        f'<span style="color:#e2e8f0;font-weight:600;">{val}</span></div>',
                        unsafe_allow_html=True,
                    )

            # Reasons & warnings
            st.markdown("<br>", unsafe_allow_html=True)
            if url_result["reasons"]:
                st.markdown("#### ✅ Positive Signals")
                for r in url_result["reasons"]:
                    st.markdown(f"- {r}")
            if url_result["warnings"]:
                st.markdown("#### ⚠️ Warnings")
                for w in url_result["warnings"]:
                    st.markdown(f"- {w}")


# ════════════════════════════════════════════════════════════════════════════
# TAB 3 — DASHBOARD
# ════════════════════════════════════════════════════════════════════════════
with tab3:
    st.markdown("### 📊 Live Dashboard")

    # Feedback stats from CSV
    fb_stats = get_feedback_stats()

    # Combine session + feedback stats
    total_all = st.session_state.total_analyzed
    avg_conf  = (
        round(st.session_state.confidence_sum / total_all * 100, 1)
        if total_all else 0
    )

    d1,d2,d3,d4 = st.columns(4)
    for col, val, label in [
        (d1, total_all,                         "📰 Total Analyzed"),
        (d2, st.session_state.total_fake,        "🚨 Fake Detected"),
        (d3, st.session_state.total_real,        "✅ Real Detected"),
        (d4, f"{avg_conf}%",                     "📈 Avg Confidence"),
    ]:
        with col:
            st.markdown(f'<div class="metric-card"><div class="metric-value">{val}</div>'
                        f'<div class="metric-label">{label}</div></div>',
                        unsafe_allow_html=True)

    st.markdown("<br>", unsafe_allow_html=True)

    ch1, ch2 = st.columns(2)

    with ch1:
        st.markdown("#### Session — Fake vs Real")
        if total_all > 0:
            fig_d1 = go.Figure(go.Pie(
                labels=["Fake","Real"],
                values=[st.session_state.total_fake, st.session_state.total_real],
                hole=0.55, marker_colors=["#ef4444","#10b981"],
                textinfo="percent+label",
                textfont={"color":"white","size":13},
            ))
            fig_d1.update_layout(
                height=280, margin=dict(t=20,b=20,l=20,r=20),
                paper_bgcolor="rgba(0,0,0,0)", showlegend=False,
                font={"family":"Inter","color":"#e2e8f0"},
            )
            st.plotly_chart(fig_d1, use_container_width=True)
        else:
            st.info("No predictions yet this session.")

    with ch2:
        st.markdown("#### All-time Feedback Accuracy")
        if fb_stats["total"] > 0:
            fig_d2 = go.Figure(go.Pie(
                labels=["Correct","Incorrect"],
                values=[fb_stats["correct"], fb_stats["incorrect"]],
                hole=0.55, marker_colors=["#10b981","#ef4444"],
                textinfo="percent+label",
                textfont={"color":"white","size":13},
            ))
            fig_d2.update_layout(
                height=280, margin=dict(t=20,b=20,l=20,r=20),
                paper_bgcolor="rgba(0,0,0,0)", showlegend=False,
                font={"family":"Inter","color":"#e2e8f0"},
            )
            st.plotly_chart(fig_d2, use_container_width=True)

            f1,f2,f3 = st.columns(3)
            f1.metric("Total Feedback",  fb_stats["total"])
            f2.metric("✅ Correct",       fb_stats["correct"])
            f3.metric("User Accuracy",   f"{fb_stats['accuracy']}%")
        else:
            st.info("No feedback submitted yet. Use 👍/👎 after predictions.")

    # Model performance reference
    st.markdown("---")
    st.markdown("#### 🏆 Model Performance Reference")
    perf_df = pd.DataFrame({
        "Model":     ["Logistic Regression","XGBoost","Ensemble"],
        "Accuracy":  ["99.18%","99.70%","~99.7%"],
        "Precision": ["99.2%","99.7%","~99.7%"],
        "Recall":    ["99.1%","99.7%","~99.7%"],
        "F1 Score":  ["99.1%","99.7%","~99.7%"],
    })
    st.dataframe(perf_df, use_container_width=True, hide_index=True)

    # Recent feedback log
    if fb_stats["total"] > 0:
        st.markdown("---")
        st.markdown("#### 📋 Recent Feedback Log")
        fb_df = load_feedback().tail(10).iloc[::-1]
        st.dataframe(
            fb_df[["timestamp","prediction","confidence","user_feedback"]],
            use_container_width=True, hide_index=True,
        )


# ════════════════════════════════════════════════════════════════════════════
# TAB 4 — HISTORY
# ════════════════════════════════════════════════════════════════════════════
with tab4:
    st.markdown("### 🕘 Prediction History")
    if not st.session_state.history:
        st.info("📭 No predictions yet. Go to **Analyze** to get started!")
    else:
        h1,h2,h3 = st.columns(3)
        h1.metric("Total",         st.session_state.total_analyzed)
        h2.metric("🚨 Fake",       st.session_state.total_fake)
        h3.metric("✅ Real",       st.session_state.total_real)
        st.markdown("<br>", unsafe_allow_html=True)

        for entry in reversed(st.session_state.history):
            css = "history-row-fake" if entry["label_id"]==0 else "history-row-real"
            icon = "🚨" if entry["label_id"]==0 else "✅"
            st.markdown(
                f'<div class="{css}"><strong>{icon} {entry["Verdict"]}</strong>'
                f' · Confidence: <strong>{entry["Confidence"]}</strong>'
                f' · {entry["Time"]}<br>'
                f'<span style="opacity:.7;font-size:.85rem;">{entry["Preview"]}</span></div>',
                unsafe_allow_html=True,
            )

        st.markdown("<br>", unsafe_allow_html=True)
        if st.button("🗑️ Clear History"):
            st.session_state.history         = []
            st.session_state.total_analyzed  = 0
            st.session_state.total_fake      = 0
            st.session_state.total_real      = 0
            st.session_state.confidence_sum  = 0.0
            st.rerun()


# ════════════════════════════════════════════════════════════════════════════
# TAB 5 — ABOUT
# ════════════════════════════════════════════════════════════════════════════
with tab5:
    st.markdown("### 👤 About the Developer")
    ac1,ac2,ac3 = st.columns([1,2,1])
    with ac2:
        st.markdown("""
        <div class="about-card">
          <div style='font-size:3rem;'>👩‍💻</div>
          <div class="about-name">Vanisha Rathore</div>
          <div class="about-role">AI/ML Engineer</div>
          <br>
          <div style='color:#cbd5e1;font-size:.95rem;line-height:1.7;'>
            Passionate about building intelligent systems that solve real-world problems.
            FactRadar is an end-to-end NLP project featuring an ensemble ML model,
            explainable AI, and URL reputation analysis.
          </div>
        </div>""", unsafe_allow_html=True)

    st.markdown("---")
    st.markdown("### 🚀 Project Highlights")
    p1,p2,p3 = st.columns(3)
    for col, icon, title, desc in [
        (p1,"🤖","Ensemble ML","LR + XGBoost + RoBERTa soft voting"),
        (p2,"💡","Explainable AI","LIME word-level importance highlighting"),
        (p3,"🌐","URL Analyzer","WHOIS + domain credibility scoring"),
    ]:
        with col:
            st.markdown(f'<div class="metric-card"><div style="font-size:2rem;">{icon}</div>'
                        f'<div class="metric-value" style="font-size:1.1rem;">{title}</div>'
                        f'<div class="metric-label">{desc}</div></div>', unsafe_allow_html=True)

    st.markdown("<br>", unsafe_allow_html=True)
    st.markdown("### 🛠️ Tech Stack")
    t1,t2,t3,t4,t5 = st.columns(5)
    for col,icon,name,desc in [
        (t1,"🐍","Python 3.x","Core language"),
        (t2,"🤖","scikit-learn","LR + TF-IDF"),
        (t3,"⚡","XGBoost","Gradient boosting"),
        (t4,"📝","NLTK + LIME","NLP + XAI"),
        (t5,"🌐","Streamlit","Web interface"),
    ]:
        with col:
            st.markdown(f'<div class="metric-card"><div style="font-size:1.6rem;">{icon}</div>'
                        f'<div style="font-weight:700;color:#a78bfa;font-size:.9rem;">{name}</div>'
                        f'<div class="metric-label">{desc}</div></div>', unsafe_allow_html=True)

    st.markdown("<br>", unsafe_allow_html=True)
    st.markdown("### 📁 New Files in This Version")
    files_df = pd.DataFrame({
        "File":    ["src/explain.py","src/url_analyzer.py","src/feedback.py","retrain.py"],
        "Purpose": ["LIME explainability","URL reputation analysis",
                    "Feedback storage","Manual retraining script"],
        "Status":  ["🟢 New","🟢 New","🟢 New","🟢 New"],
    })
    st.dataframe(files_df, use_container_width=True, hide_index=True)


# ── Footer ────────────────────────────────────────────────────────────────────
st.markdown("<br><br>", unsafe_allow_html=True)
st.markdown("""
<div style='text-align:center;color:#475569;font-size:.82rem;padding:16px 0;
  border-top:1px solid #4f46e533;'>
  📡 <strong style='color:#7c3aed;'>FactRadar</strong> &nbsp;·&nbsp;
  Built by <strong style='color:#818cf8;'>Vanisha Rathore</strong> &nbsp;·&nbsp;
  Ensemble Edition — LR + XGBoost + LIME &nbsp;·&nbsp; For educational purposes only
</div>""", unsafe_allow_html=True)