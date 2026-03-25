# 🫀 CardioAI — ECG Arrhythmia Detection System
## CNN + LSTM Deep Learning · Real-Time Streaming · Flask Web Application

---

## Project Overview

CardioAI is a complete biomedical AI system for detecting cardiac arrhythmias
from ECG signals using a hybrid **CNN + LSTM** deep learning architecture. The
application provides real-time ECG signal streaming, waveform visualization,
and beat-level arrhythmia classification.

---

## Folder Structure

```
ecg_classifier/
├── app.py                  # Flask backend (routes, inference, streaming)
├── gunicorn.conf.py        # Production server config
├── Procfile                # Render/Railway deployment
├── requirements.txt        # Python dependencies
├── .env.example            # Environment variable template
│
├── ml/
│   └── train_model.py      # CNN+LSTM model training script
│
├── models/                 # Generated after training
│   ├── ecg_cnn_lstm_best.h5
│   ├── scaler.pkl
│   └── metrics.json
│
├── data/                   # Place MIT-BIH CSVs here
│   ├── mitbih_train.csv    # Download from Kaggle
│   └── mitbih_test.csv
│
├── templates/
│   └── index.html          # Full-stack medical UI
│
└── uploads/                # Temporary file uploads (auto-cleared)
```

---

## Quick Start (Local)

### 1. Prerequisites
```bash
Python 3.9–3.11
pip install -r requirements.txt
```

### 2. (Optional) Get the MIT-BIH Dataset
```
https://www.kaggle.com/datasets/shayanfazeli/heartbeat
Download: mitbih_train.csv, mitbih_test.csv
Place both files in: ./data/
```
> If you skip this, the system uses high-quality synthetic ECG data for demo.

### 3. Train the Model
```bash
cd ecg_classifier
python ml/train_model.py
```
Training takes ~5–15 minutes on CPU (faster on GPU).
Outputs saved to `./models/`

### 4. Run the Application
```bash
python app.py
```
Open: http://localhost:5000

---

## Model Architecture

### Why CNN + LSTM?

| Component | Role | Biomedical Analogy |
|-----------|------|--------------------|
| Conv1D (64)  | Detect QRS morphology | Cardiologist scanning beat shape |
| Conv1D (128) | Higher-level beat patterns | Identifying P-wave, T-wave |
| Conv1D (256) | Abstract rhythm features | Inter-beat interval analysis |
| LSTM (128)   | Sequential dependencies | Rhythm regularity tracking |
| LSTM (64)    | Compact rhythm summary | Classifying rhythm disorder |
| Dense (2)    | Binary classification | Diagnosis: Normal / Arrhythmia |

### Signal Specifications
- **Sampling Rate**: 360 Hz (MIT-BIH standard)
- **Window Size**: 187 samples ≈ 0.52 seconds (one full heartbeat)
- **Preprocessing**: Z-score normalization, per-sample normalization
- **Input Shape**: (batch, 187, 1)

---

## API Endpoints

| Method | Endpoint | Description |
|--------|----------|-------------|
| GET    | `/`              | Main web UI |
| GET    | `/health`        | Server health + model status |
| GET    | `/model_info`    | Architecture & performance metrics |
| GET    | `/demo_ecg`      | Demo ECG + prediction |
| POST   | `/predict`       | JSON body: `{"signal": [...187 values...]}` |
| POST   | `/upload`        | Upload .csv or .npy ECG file |
| GET    | `/stream`        | SSE real-time ECG stream |

### Example Prediction Request
```bash
curl -X POST http://localhost:5000/predict \
  -H "Content-Type: application/json" \
  -d '{"signal": [0.1, 0.2, ..., 187 values]}'
```

Response:
```json
{
  "prediction": {
    "label": "Normal",
    "confidence": 0.9623,
    "probability_normal": 0.9623,
    "probability_arrhythmia": 0.0377,
    "risk_level": "Low"
  },
  "plot": "<base64-encoded PNG>",
  "signal_stats": { ... }
}
```

---

## Real-Time Streaming (SSE)

Connect to `/stream` to receive ECG windows as Server-Sent Events:

```javascript
const es = new EventSource('/stream?type=mixed&speed=500');
es.onmessage = (e) => {
  const data = JSON.parse(e.data);
  if (data.type === 'chunk')      { /* update waveform */ }
  if (data.type === 'prediction') { /* show diagnosis */ }
};
```

**Parameters:**
- `type`: `normal` | `arrhythmia` | `mixed`
- `speed`: milliseconds between windows (100–2000)

---

## Deployment

### Option 1: Render (Recommended — Free Tier)
```
1. Push this folder to GitHub
2. Create account at render.com
3. New Web Service → Connect GitHub repo
4. Build Command:  pip install -r requirements.txt && python ml/train_model.py
5. Start Command:  gunicorn app:app --config gunicorn.conf.py
6. Environment:    PORT=5000 (set in Render dashboard)
```

### Option 2: Railway
```
1. railway init
2. railway up
```

### Option 3: AWS EC2
```bash
# On EC2 (Ubuntu 22.04):
git clone <your-repo>
cd ecg_classifier
pip install -r requirements.txt
python ml/train_model.py              # Train or copy pre-trained model
gunicorn app:app --config gunicorn.conf.py --daemon
```

---

## Academic Notes (For Viva / Presentation)

### Key Points to Explain:
1. **Why CNN before LSTM?**  
   CNNs extract local morphological features (QRS complex shape) from each
   sample. LSTMs then learn temporal patterns across the feature sequence
   (rhythm irregularities). This mirrors human cardiologist analysis.

2. **Why 187 samples?**  
   At 360 Hz, 187 samples = ~520ms, capturing one complete PQRST cycle at
   typical resting heart rates (60–100 bpm). This is the MIT-BIH standard.

3. **Class imbalance handling?**  
   MIT-BIH is ~80% normal. We use `class_weight='balanced'` and monitor
   AUC-ROC rather than accuracy alone to avoid misleading metrics.

4. **Clinical significance:**  
   Early arrhythmia detection reduces stroke risk (AFib causes 25% of
   strokes), enables intervention for life-threatening VT/VF episodes.

---

## References
- Moody GB, Mark RG. The impact of the MIT-BIH Arrhythmia Database. IEEE EMBS, 2001.
- Goldberger AL et al. PhysioBank, PhysioToolkit, PhysioNet. Circulation, 2000.
- Yildirim O et al. Arrhythmia detection using deep convolutional neural networks. CMPB, 2018.
- Hannun AY et al. Cardiologist-level arrhythmia detection. Nature Medicine, 2019.
