# 🛡️ CyberGuard SOC — Real-Time Cyber Threat Detection (V3)

CNN–LSTM–Attention fusion model with **binary and multi-class classification dashboards**.

## 🆕 What's New in V3
- **Binary Classification Dashboard** — after uploading a CSV you get:
  - Normal vs Attack doughnut chart with attack rate %
  - 5 KPI cards (total, normal, attack, avg confidence, high-risk count)
  - Confidence histogram (stacked normal/attack per bin)
  - Severity breakdown bars (High Risk / Medium / Low / Normal)
  - Average class probability bars
  - Full per-row table with downloadable CSV
- **Multi-Class Classification Dashboard** — tab-switched alongside binary:
  - Per attack-type bar chart (horizontal, colour-coded by severity)
  - Proportional doughnut chart (top 8 types + Other)
  - Per-class card grid with mini progress bars
  - Full per-row table with attack type, severity, confidence
  - Downloadable multi-class CSV
- Both dashboards load from a single `/api/predict` call — no extra backend changes needed

## 🚀 Quick Start
```bash
pip install -r requirements.txt
# Place cnn_lstm_attention_complete.pth in models/
python app.py
# Open http://localhost:5000
```

## 📊 Usage
1. Go to **Analyse File** in the sidebar
2. Drag & drop or browse for a CICIDS-format CSV
3. Click **Run Inference**
4. Switch between **Binary Classification** and **Multi-Class Classification** tabs

## 🏗️ Tech Stack
- Backend: Flask (Python), PyTorch
- Frontend: HTML + CSS + Chart.js 4
- Model: CNN–LSTM–Attention (35 features, seq_len=10)
- Datasets: CICIDS2017, CICIDS2018, Gotham2025
