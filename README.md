<div align="center">

# 📡 FactRadar
### AI-Powered Fake News Detection System

[![Python](https://img.shields.io/badge/Python-3.9%2B-blue?style=for-the-badge&logo=python)](https://python.org)
[![Streamlit](https://img.shields.io/badge/Streamlit-1.32%2B-FF4B4B?style=for-the-badge&logo=streamlit)](https://streamlit.io)
[![scikit-learn](https://img.shields.io/badge/scikit--learn-1.4%2B-F7931E?style=for-the-badge&logo=scikit-learn)](https://scikit-learn.org)
[![Accuracy](https://img.shields.io/badge/Accuracy-99.16%25-brightgreen?style=for-the-badge)](.)
[![License](https://img.shields.io/badge/License-MIT-purple?style=for-the-badge)](LICENSE)

**Built by [Vanisha Rathore](https://github.com/YOUR_USERNAME) · AI/ML Engineer**

[🔍 Live Demo](#-deployment) · [📖 Documentation](#-how-it-works) · [🚀 Quick Start](#-quick-start)

</div>

---

## 📌 Overview

**FactRadar** is an end-to-end Machine Learning project that classifies news articles as **Fake** or **Real** using Natural Language Processing. It features a professional dark-themed Streamlit web interface with real-time predictions, confidence scores, prediction history, and downloadable reports.

> 🎯 **99.16% accuracy** trained on 44,898 labeled news articles

---

## ✨ Features

| Feature | Description |
|---------|-------------|
| 📡 **Real-time Detection** | Instant fake/real classification with confidence score |
| 🤖 **Ensemble AI Engine** | Combines Logistic Regression, XGBoost, and RoBERTa predictions using soft voting
🔍 **Explainable AI (XAI)**|SHAP/LIME-powered explanations highlighting suspicious and influential words
🌐 **URL Reputation Analyzer**| Evaluates domain credibility using HTTPS checks, domain metadata, and trusted-source verification
| 📊 **Confidence Gauge** | Visual plotly gauge showing prediction certainty |
| 🕘 **Prediction History** | Session-based log of all analyzed articles |
| 📥 **Download Report** | Export analysis results as a `.txt` file |
| 👤 **About Page** | Project overview, tech stack, and dataset stats |
| 🔄  **Continuous Learning Feedback Loop**| Collects user feedback to improve future model retraining


---

## 🖥️ Screenshots

> **Home — Analyze Tab**

![Analyze Tab](screenshots/analyze.png)

> **Real News Result**

![Real Result](screenshots/real_result.png)

> **Fake News Result**

![Fake Result](screenshots/fake_result.png)

> **History Tab**

![History](screenshots/history.png)

> **URL reputation analyzer**

![URL Reputation Analyzer](screenshots/url.png)

---

## 🧠 How It Works

```
Raw Article Text
      ↓
  Preprocessing
  ├── Lowercase conversion
  ├── Remove URLs, HTML, punctuation
  ├── Remove stopwords (NLTK)
  └── Tokenization
      ↓
  TF-IDF Vectorization
  ├── 100,000 max features
  ├── Unigrams + Bigrams
  └── Sublinear TF normalization
      ↓
  Logistic Regression Classifier
      ↓
  Prediction: FAKE 🚨 or REAL ✅
  + Confidence Score (0–100%)
```

---

## 📁 Project Structure

```
FactRadar-Fake-News-Detection/
│
├── 📂 data/
│   ├── Fake.csv                  ← 23,481 fake news articles
│   └── True.csv                  ← 21,417 real news articles
│
├── 📂 models/
│   ├── fake_news_model.pkl       ← Trained model pipeline
│   └── confusion_matrix.png      ← Evaluation heatmap
│
├── 📂 src/
│   ├── preprocess.py             ← Data loading & text cleaning
│   ├── train.py                  ← Model training & evaluation
│   └── predict.py                ← Inference utilities
│
├── 📂 screenshots/               ← App screenshots for README
│
├── app.py                        ← Streamlit web application
├── requirements.txt              ← Python dependencies
├── README.md                     ← Project documentation
└── .gitignore
```

---

## 📊 Dataset

| File | Label | Articles |
|------|-------|----------|
| `Fake.csv` | 0 — Fake | 23,481 |
| `True.csv` | 1 — Real | 21,417 |
| **Total** | — | **44,898** |

Columns: `title`, `text`, `subject`, `date`

Source: [Fake and Real News Dataset — Kaggle](https://www.kaggle.com/clmentbisaillon/fake-and-real-news-dataset)

---

## ⚡ Quick Start

### Prerequisites
- Python 3.9 or higher
- pip

### 1. Clone the repository
```bash
git clone https://github.com/Vanishar9880/FactRadar-Fake-News-Detection.git
cd FactRadar-Fake-News-Detection
```

### 2. Create virtual environment
```bash
python -m venv .venv

# Activate on Windows
.venv\Scripts\activate

# Activate on macOS/Linux
source .venv/bin/activate
```

### 3. Install dependencies
```bash
pip install -r requirements.txt
```

### 4. Train the model
```bash
python src/train.py
```

Expected output:
```
[INFO] Dataset loaded: 44898 total articles (23481 fake, 21417 real)
[INFO] Training complete.
  Accuracy : 0.9916
  Precision: 0.9893
  Recall   : 0.9932
  F1 Score : 0.9913
✅ Training complete! F1 Score: 0.9913
```

### 5. Launch the app
```bash
streamlit run app.py
```

Open your browser at **http://localhost:8501** 🎉

---

## 📈 Model Performance

| Metric | Score |
|--------|-------|
| ✅ Accuracy | **99.16%** |
| 🎯 Precision | **98.93%** |
| 📡 Recall | **99.32%** |
| ⚡ F1 Score | **99.13%** |

### Confusion Matrix
![Confusion Matrix](models/confusion_matrix.png)

---

## 🛠️ Tech Stack

## 🛠️ Tech Stack

| Tool | Purpose |
|------|---------|
| Python | Core programming language |
| Streamlit | Interactive web application and user interface |
| Scikit-learn | Logistic Regression, TF-IDF, and ML utilities |
| XGBoost | Gradient boosting classifier for ensemble learning |
| Hugging Face Transformers | RoBERTa transformer model for advanced NLP |
| PyTorch | Deep learning framework powering RoBERTa |
| NLTK | Text preprocessing, stopword removal, and tokenization |
| Pandas | Data loading, cleaning, and manipulation |
| NumPy | Numerical computations and data processing |
| TF-IDF Vectorizer | Text feature extraction |
| SHAP | Explainable AI and feature importance visualization |
| LIME | Local prediction interpretability and word explanations |
| Plotly | Interactive charts, gauges, and analytics dashboard |
| WHOIS | Domain information and credibility analysis |
| tldextract | URL parsing and domain extraction |
| Pickle | Model serialization and storage |
| Git | Version control |
| GitHub | Source code hosting and collaboration |
| Streamlit Cloud | Application deployment and hosting |
| Kaggle Fake & Real News Dataset | Training and evaluation dataset |

---

## 🚀 Deployment

### Deploy on Streamlit Cloud (Free — Recommended)

1. Push your code to GitHub
2. Go to [share.streamlit.io](https://share.streamlit.io)
3. Click **"New app"**
4. Select your repository → set main file to `app.py`
5. Click **Deploy** — live in ~2 minutes ✅

### Deploy on Hugging Face Spaces (Free)

1. Go to [huggingface.co/spaces](https://huggingface.co/spaces)
2. Click **"Create new Space"**
3. Choose **Streamlit** as the SDK
4. Upload your project files
5. Live instantly ✅

---

## 🔮 Future Improvements

- [ ] 🌍 Multilingual Fake News Detection
- [ ] 📱 Mobile Responsive Interface
- [ ] 🌐 FastAPI REST API
- [ ] 📤 Batch CSV Analysis
- [ ] ☁️ Cloud-Based Model Retraining
- [ ] 🔔 Real-Time Fact Checking Alerts
---

## 📄 License

This project is licensed under the **MIT License** — feel free to use, modify, and distribute.

---

## 🙏 Acknowledgements

- Dataset: [Kaggle — Fake and Real News](https://www.kaggle.com/clmentbisaillon/fake-and-real-news-dataset)
- [scikit-learn](https://scikit-learn.org) · [NLTK](https://nltk.org) · [Streamlit](https://streamlit.io) · [Plotly](https://plotly.com)

---

<div align="center">

📡 **FactRadar** · Built by **Vanisha Rathore** · AI/ML Enthusiast

⭐ *Star this repo if you found it useful!*

</div>
