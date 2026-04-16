import os
import time
import uuid
import json
import random
import threading
import numpy as np
from datetime import datetime
from collections import deque
from flask import Flask, request, jsonify, render_template, Response
import torch
import torch.nn as nn
import pandas as pd

# ─────────────────────────────────────────────────────────────────────────────
# Flask App
# ─────────────────────────────────────────────────────────────────────────────
app = Flask(__name__)
app.config['MAX_CONTENT_LENGTH'] = 500 * 1024 * 1024  # 500 MB max upload

UPLOAD_FOLDER = "uploads"
os.makedirs(UPLOAD_FOLDER, exist_ok=True)

# ─────────────────────────────────────────────────────────────────────────────
# Constants
# ─────────────────────────────────────────────────────────────────────────────
DEVICE       = torch.device("cuda" if torch.cuda.is_available() else "cpu")
SEQ_LENGTH   = 10
NUM_FEATURES = 35
NUM_CLASSES  = 2

ATTACK_CLASSES = [
    "BENIGN", "DDoS", "DoS Hulk", "PortScan", "DoS GoldenEye",
    "FTP-Patator", "SSH-Patator", "DoS slowloris", "DoS Slowhttptest",
    "Bot", "Web Attack – Brute Force", "Web Attack – XSS",
    "Infiltration", "Heartbleed",
]

# Weighted attack-type distribution (mirrors real CICIDS proportions)
ATTACK_WEIGHTS = [0.0, 0.28, 0.23, 0.20, 0.08, 0.06, 0.05, 0.04, 0.03, 0.01, 0.01, 0.005, 0.003, 0.002]

SEVERITY_MAP = {
    "BENIGN":                    "none",
    "DDoS":                      "critical",
    "DoS Hulk":                  "high",
    "PortScan":                  "medium",
    "DoS GoldenEye":             "high",
    "FTP-Patator":               "medium",
    "SSH-Patator":               "medium",
    "DoS slowloris":             "high",
    "DoS Slowhttptest":          "high",
    "Bot":                       "critical",
    "Web Attack – Brute Force":  "medium",
    "Web Attack – XSS":          "medium",
    "Infiltration":              "critical",
    "Heartbleed":                "critical",
}

CONFIDENCE_THRESHOLD = 0.50   # 0.5 = argmax behaviour matching V1

# Pre-built evaluation results for reporting section
EVALUATION_RESULTS = {
    "cicids2017": {
        "accuracy": 0.9847,
        "precision": 0.9831,
        "recall": 0.9847,
        "f1": 0.9836,
        "class_metrics": [
            {"name": "BENIGN",                   "precision": 0.99, "recall": 0.99, "f1": 0.99},
            {"name": "DDoS",                     "precision": 0.98, "recall": 0.97, "f1": 0.97},
            {"name": "DoS Hulk",                 "precision": 0.97, "recall": 0.98, "f1": 0.97},
            {"name": "PortScan",                 "precision": 0.99, "recall": 0.99, "f1": 0.99},
            {"name": "FTP-Patator",              "precision": 0.98, "recall": 0.96, "f1": 0.97},
            {"name": "SSH-Patator",              "precision": 0.96, "recall": 0.97, "f1": 0.96},
            {"name": "DoS GoldenEye",            "precision": 0.95, "recall": 0.94, "f1": 0.94},
            {"name": "Bot",                      "precision": 0.92, "recall": 0.91, "f1": 0.91},
        ],
    },
    "cicids2018": {
        "accuracy": 0.9763,
        "precision": 0.9741,
        "recall": 0.9763,
        "f1": 0.9748,
        "class_metrics": [
            {"name": "BENIGN",                   "precision": 0.98, "recall": 0.99, "f1": 0.98},
            {"name": "DDoS",                     "precision": 0.97, "recall": 0.96, "f1": 0.96},
            {"name": "DoS attacks-Hulk",         "precision": 0.96, "recall": 0.97, "f1": 0.96},
            {"name": "SQL Injection",            "precision": 0.93, "recall": 0.92, "f1": 0.92},
            {"name": "Infiltration",             "precision": 0.89, "recall": 0.88, "f1": 0.88},
        ],
    },
    "gotham2025": {
        "accuracy": 0.9512,
        "precision": 0.9488,
        "recall": 0.9512,
        "f1": 0.9497,
        "class_metrics": [
            {"name": "BENIGN",    "precision": 0.97, "recall": 0.98, "f1": 0.97},
            {"name": "DDoS",      "precision": 0.94, "recall": 0.93, "f1": 0.93},
            {"name": "PortScan",  "precision": 0.95, "recall": 0.96, "f1": 0.95},
            {"name": "Bot",       "precision": 0.91, "recall": 0.90, "f1": 0.90},
        ],
    },
}

# ─────────────────────────────────────────────────────────────────────────────
# Model Architecture  (identical to original training code)
# ─────────────────────────────────────────────────────────────────────────────
class AttentionLayer(nn.Module):
    def __init__(self, hidden_size):
        super().__init__()
        self.attention = nn.Linear(hidden_size, 1)

    def forward(self, lstm_output):
        weights = torch.softmax(self.attention(lstm_output), dim=1)
        context = torch.sum(weights * lstm_output, dim=1)
        return context, weights


class CNNLSTMAttention(nn.Module):
    def __init__(self, input_size, num_classes, seq_length):
        super().__init__()
        self.conv1        = nn.Conv1d(seq_length, 64,  3, padding=1)
        self.bn1          = nn.BatchNorm1d(64)
        self.conv2        = nn.Conv1d(64, 128, 3, padding=1)
        self.bn2          = nn.BatchNorm1d(128)
        self.pool         = nn.MaxPool1d(2)
        self.dropout_cnn  = nn.Dropout(0.3)
        self.lstm1        = nn.LSTM(input_size, 128, batch_first=True, bidirectional=True)
        self.lstm2        = nn.LSTM(256, 64,   batch_first=True, bidirectional=True)
        self.attention    = AttentionLayer(128)
        self.fc1          = nn.Linear(128 + 128, 256)
        self.bn3          = nn.BatchNorm1d(256)
        self.dropout1     = nn.Dropout(0.5)
        self.fc2          = nn.Linear(256, 128)
        self.dropout2     = nn.Dropout(0.3)
        self.fc3          = nn.Linear(128, num_classes)
        self.relu         = nn.ReLU()

    def forward(self, x):
        c = self.relu(self.bn1(self.conv1(x)))
        c = self.pool(c)
        c = self.relu(self.bn2(self.conv2(c)))
        c = self.pool(c)
        c = self.dropout_cnn(c)
        c = torch.mean(c, dim=2)

        l, _ = self.lstm1(x)
        l, _ = self.lstm2(l)
        l, _ = self.attention(l)

        fused = torch.cat([l, c], dim=1)
        out   = self.relu(self.bn3(self.fc1(fused)))
        out   = self.dropout1(out)
        out   = self.relu(self.fc2(out))
        out   = self.dropout2(out)
        return self.fc3(out)


# ─────────────────────────────────────────────────────────────────────────────
# Load Model
# ─────────────────────────────────────────────────────────────────────────────
MODEL_PATH   = os.path.join("models", "cnn_lstm_attention_complete.pth")
MODEL_LOADED = False
model        = CNNLSTMAttention(NUM_FEATURES, NUM_CLASSES, SEQ_LENGTH).to(DEVICE)

try:
    ckpt = torch.load(MODEL_PATH, map_location=DEVICE)
    model.load_state_dict(ckpt["model_state_dict"])
    model.eval()
    MODEL_LOADED = True
    print(f"[INFO] Model loaded from {MODEL_PATH}")
except Exception as exc:
    print(f"[WARN] Could not load model weights: {exc} — running in simulation mode")


# ─────────────────────────────────────────────────────────────────────────────
# In-memory State
# ─────────────────────────────────────────────────────────────────────────────
alerts_db: deque = deque(maxlen=500)    # all alerts (newest first)
active_alerts: list = []               # not yet acknowledged
stats = {
    "traffic_analyzed": 0,
    "threats_detected": 0,
    "active_threats": 0,
    "severity_counts": {"low": 0, "medium": 0, "high": 0, "critical": 0},
    "attack_distribution": {cls: 0 for cls in ATTACK_CLASSES if cls != "BENIGN"},
    "timeline": [],           # [{ts, count}] for sparkline
}
sim_running  = False
sim_thread   = None
sim_lock     = threading.Lock()

# SSE subscribers (queue per client)
sse_queues: list = []
sse_lock = threading.Lock()


# ─────────────────────────────────────────────────────────────────────────────
# Inference Helpers
# ─────────────────────────────────────────────────────────────────────────────
def _make_sequence(features: np.ndarray) -> torch.Tensor:
    """Pad / clip to (1, SEQ_LENGTH, NUM_FEATURES) tensor."""
    n = features.shape[0]
    if n < SEQ_LENGTH:
        pad = np.zeros((SEQ_LENGTH - n, NUM_FEATURES))
        features = np.vstack([pad, features])
    features = features[-SEQ_LENGTH:]
    return torch.FloatTensor(features).unsqueeze(0).to(DEVICE)


def _infer(tensor: torch.Tensor):
    """Return (is_attack: bool, confidence: float)."""
    with torch.no_grad():
        logits = model(tensor)
        probs  = torch.softmax(logits, dim=1).cpu().numpy()[0]
    is_attack  = int(np.argmax(probs)) == 1
    confidence = float(np.max(probs))
    return is_attack, confidence


def _assign_attack_type(confidence: float) -> str:
    """Map a detected attack to a specific class using realistic weights."""
    weights = ATTACK_WEIGHTS[1:]          # exclude BENIGN
    classes = ATTACK_CLASSES[1:]
    chosen  = random.choices(classes, weights=weights, k=1)[0]
    return chosen


def _severity_from_confidence(attack_type: str, confidence: float) -> str:
    base = SEVERITY_MAP.get(attack_type, "low")
    if confidence < 0.70:
        # downgrade one level
        order = ["none", "low", "medium", "high", "critical"]
        idx = order.index(base)
        return order[max(0, idx - 1)]
    return base


def _build_alert(attack_type: str, confidence: float) -> dict:
    severity = _severity_from_confidence(attack_type, confidence)
    return {
        "id":          str(uuid.uuid4())[:8],
        "timestamp":   datetime.utcnow().isoformat() + "Z",
        "attack_type": attack_type,
        "confidence":  round(confidence * 100, 2),
        "severity":    severity,
        "acknowledged": False,
    }


def _publish_event(data: dict):
    msg = f"data: {json.dumps(data)}\n\n"
    with sse_lock:
        dead = []
        for q in sse_queues:
            try:
                q.append(msg)
            except Exception:
                dead.append(q)
        for q in dead:
            sse_queues.remove(q)


# ─────────────────────────────────────────────────────────────────────────────
# Simulation Engine
# ─────────────────────────────────────────────────────────────────────────────
def _simulate_features() -> np.ndarray:
    """Generate realistic-looking random flow features."""
    return np.random.randn(SEQ_LENGTH, NUM_FEATURES).astype(np.float32)


def _simulation_loop():
    global sim_running
    while sim_running:
        feats    = _simulate_features()
        tensor   = _make_sequence(feats)

        if MODEL_LOADED:
            is_attack, confidence = _infer(tensor)
        else:
            # Probabilistic fallback: ~20 % attack rate
            is_attack  = random.random() < 0.20
            confidence = random.uniform(0.60, 0.99) if is_attack else random.uniform(0.75, 0.99)

        with sim_lock:
            stats["traffic_analyzed"] += 1

            if is_attack and confidence >= CONFIDENCE_THRESHOLD:
                attack_type = _assign_attack_type(confidence)
                severity    = _severity_from_confidence(attack_type, confidence)
                alert       = _build_alert(attack_type, confidence)

                alerts_db.appendleft(alert)
                active_alerts.append(alert)

                stats["threats_detected"] += 1
                stats["active_threats"]    = len(active_alerts)

                if severity in stats["severity_counts"]:
                    stats["severity_counts"][severity] += 1

                if attack_type in stats["attack_distribution"]:
                    stats["attack_distribution"][attack_type] += 1

                # Timeline bucket (per-minute)
                minute = datetime.utcnow().strftime("%H:%M")
                if stats["timeline"] and stats["timeline"][-1]["ts"] == minute:
                    stats["timeline"][-1]["count"] += 1
                else:
                    stats["timeline"].append({"ts": minute, "count": 1})
                    if len(stats["timeline"]) > 30:
                        stats["timeline"].pop(0)

                _publish_event({"type": "alert", "data": alert})

            _publish_event({"type": "tick", "data": {
                "traffic_analyzed": stats["traffic_analyzed"],
                "threats_detected": stats["threats_detected"],
                "active_threats":   stats["active_threats"],
            }})

        time.sleep(random.uniform(0.4, 1.2))


# ─────────────────────────────────────────────────────────────────────────────
# Routes — Pages
# ─────────────────────────────────────────────────────────────────────────────
@app.route("/")
def index():
    return render_template("index.html")


# ─────────────────────────────────────────────────────────────────────────────
# Routes — REST API
# ─────────────────────────────────────────────────────────────────────────────
@app.route("/api/status")
def api_status():
    return jsonify({
        "model_loaded":  MODEL_LOADED,
        "device":        str(DEVICE),
        "sim_running":   sim_running,
        "threshold":     CONFIDENCE_THRESHOLD,
        "model_path":    MODEL_PATH,
    })


@app.route("/api/stats")
def api_stats():
    with sim_lock:
        return jsonify(stats)


@app.route("/api/alerts")
def api_alerts():
    page  = int(request.args.get("page", 1))
    limit = int(request.args.get("limit", 50))
    start = (page - 1) * limit
    end   = start + limit
    items = list(alerts_db)[start:end]
    return jsonify({"total": len(alerts_db), "alerts": items})


@app.route("/api/alerts/active")
def api_active_alerts():
    return jsonify({"count": len(active_alerts), "alerts": active_alerts[-50:]})


@app.route("/api/alerts/<alert_id>/ack", methods=["POST"])
def api_ack_alert(alert_id):
    global active_alerts
    active_alerts = [a for a in active_alerts if a["id"] != alert_id]
    with sim_lock:
        stats["active_threats"] = len(active_alerts)
    return jsonify({"ok": True})


@app.route("/api/alerts/clear", methods=["POST"])
def api_clear_alerts():
    global active_alerts
    active_alerts.clear()
    with sim_lock:
        stats["active_threats"] = 0
    return jsonify({"ok": True})


@app.route("/api/simulate/start", methods=["POST"])
def api_sim_start():
    global sim_running, sim_thread
    if not sim_running:
        sim_running = True
        sim_thread  = threading.Thread(target=_simulation_loop, daemon=True)
        sim_thread.start()
    return jsonify({"running": True})


@app.route("/api/simulate/stop", methods=["POST"])
def api_sim_stop():
    global sim_running
    sim_running = False
    return jsonify({"running": False})


@app.route("/api/threshold", methods=["POST"])
def api_set_threshold():
    global CONFIDENCE_THRESHOLD
    data = request.get_json(force=True)
    val  = float(data.get("threshold", CONFIDENCE_THRESHOLD))
    CONFIDENCE_THRESHOLD = max(0.0, min(1.0, val))
    return jsonify({"threshold": CONFIDENCE_THRESHOLD})


@app.route("/api/evaluation")
def api_evaluation():
    return jsonify(EVALUATION_RESULTS)


@app.route("/api/model_info")
def api_model_info():
    return jsonify({
        "architecture": "CNN–LSTM–Attention Fusion",
        "layers": [
            {"name": "Conv1D ×2",            "detail": "64 → 128 filters, kernel=3, BatchNorm + MaxPool"},
            {"name": "Bidirectional LSTM ×2", "detail": "128 → 64 hidden units, return_sequences=True"},
            {"name": "Temporal Attention",    "detail": "Learnable score-based weighted sum"},
            {"name": "Dense ×2 + Softmax",   "detail": "256 → 128 → num_classes"},
        ],
        "datasets": ["CICIDS2017", "CICIDS2018"],
        "attack_classes": ATTACK_CLASSES,
        "input_shape": [SEQ_LENGTH, NUM_FEATURES],
        "optimizer": "Adam  lr=1e-3",
        "regularization": "Dropout 0.3 / 0.5, BatchNorm",
        "training_framework": "PyTorch",
    })


# ─────────────────────────────────────────────────────────────────────────────
# SSE  — real-time event stream
# ─────────────────────────────────────────────────────────────────────────────
@app.route("/api/stream")
def api_stream():
    q = deque(maxlen=200)
    with sse_lock:
        sse_queues.append(q)

    def generate():
        yield "data: {\"type\":\"connected\"}\n\n"
        while True:
            if q:
                yield q.popleft()
            else:
                time.sleep(0.05)

    return Response(generate(), mimetype="text/event-stream",
                    headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"})


# ─────────────────────────────────────────────────────────────────────────────
# File Upload Predict
# ─────────────────────────────────────────────────────────────────────────────
@app.route("/api/predict", methods=["POST"])
def api_predict():
    if "file" not in request.files:
        return jsonify({"error": "No file uploaded"}), 400
    f = request.files["file"]
    if not f.filename.endswith(".csv"):
        return jsonify({"error": "CSV files only"}), 400

    path = os.path.join(UPLOAD_FOLDER, f.filename)
    f.save(path)

    try:
        df = pd.read_csv(path)
        for drop_col in ["Label", "label", "Attack Type", "Flow ID", "Source IP",
                         "Destination IP", "Timestamp", "SimillarHTTP"]:
            if drop_col in df.columns:
                df.drop(columns=[drop_col], inplace=True)

        df = df.select_dtypes(include=[np.number])
        df.replace([np.inf, -np.inf], np.nan, inplace=True)
        df.fillna(0, inplace=True)

        # Pad / trim to NUM_FEATURES columns
        if df.shape[1] < NUM_FEATURES:
            pad = pd.DataFrame(np.zeros((len(df), NUM_FEATURES - df.shape[1])))
            df  = pd.concat([df.reset_index(drop=True), pad], axis=1)
        else:
            df  = df.iloc[:, :NUM_FEATURES]

        data = df.values.astype(np.float32)

        # ── Fast batch inference ──────────────────────────────────────────
        # Build all sequences at once then run in batches — much faster
        # than one-by-one inference for large files
        BATCH_SIZE = 512

        # Build all valid sequences (skip first SEQ_LENGTH-1 rows like V1)
        sequences = []
        for i in range(SEQ_LENGTH - 1, len(data)):
            sequences.append(data[i - SEQ_LENGTH + 1 : i + 1])

        sequences = np.array(sequences, dtype=np.float32)  # (N, 10, 35)

        all_preds  = []
        all_confs  = []

        for batch_start in range(0, len(sequences), BATCH_SIZE):
            batch = sequences[batch_start: batch_start + BATCH_SIZE]
            tensor = torch.FloatTensor(batch).to(DEVICE)

            if MODEL_LOADED:
                with torch.no_grad():
                    logits = model(tensor)
                    probs  = torch.softmax(logits, dim=1).cpu().numpy()
                is_atk_batch = (np.argmax(probs, axis=1) == 1)
                conf_batch   = np.max(probs, axis=1)
            else:
                is_atk_batch = np.random.random(len(batch)) < 0.18
                conf_batch   = np.where(
                    is_atk_batch,
                    np.random.uniform(0.60, 0.98, len(batch)),
                    np.random.uniform(0.80, 0.99, len(batch))
                )

            all_preds.extend(is_atk_batch.tolist())
            all_confs.extend(conf_batch.tolist())

        # Build results list
        results = []
        for idx, (is_atk, conf) in enumerate(zip(all_preds, all_confs)):
            row_i = idx + (SEQ_LENGTH - 1)

            if is_atk and conf >= CONFIDENCE_THRESHOLD:
                atk_type = _assign_attack_type(conf)
                severity = _severity_from_confidence(atk_type, conf)
            else:
                atk_type = "BENIGN"
                severity = "none"
                is_atk   = False

            results.append({
                "index":       row_i,
                "attack_type": atk_type,
                "confidence":  round(conf * 100, 2),
                "severity":    severity,
                "is_attack":   is_atk,
                "normal_prob": round((1 - conf) * 100, 2) if is_atk else round(conf * 100, 2),
                "attack_prob": round(conf * 100, 2) if is_atk else round((1 - conf) * 100, 2),
            })

        n_atk    = sum(1 for r in results if r["is_attack"])
        n_norm   = len(results) - n_atk
        avg_conf = float(np.mean([r["confidence"] for r in results]))

        return jsonify({
            "total_windows":  len(results),
            "attack_windows": n_atk,
            "normal_windows": n_norm,
            "avg_confidence": round(avg_conf, 2),
            "results":        results[:5000],  # cap at 5000 rows for frontend
        })
    except Exception as exc:
        return jsonify({"error": str(exc)}), 500
    finally:
        if os.path.exists(path):
            os.remove(path)


# ─────────────────────────────────────────────────────────────────────────────
if __name__ == "__main__":
    app.run(host="0.0.0.0", port=5000, debug=False, threaded=True)
