"""
ECG Arrhythmia Detection — Flask Backend
=========================================
Routes:
  GET  /              → Main UI
  POST /predict       → Single ECG window prediction
  POST /upload        → Upload CSV/numpy ECG file
  GET  /stream        → Server-Sent Events real-time streaming
  GET  /demo_ecg      → Fetch demo ECG signal data
  GET  /model_info    → Model architecture & metrics
  POST /predict_batch → Batch prediction for uploaded files
"""

import os, sys, json, time, io, pickle, base64
import logging
from logging.handlers import RotatingFileHandler
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from flask import Flask, render_template, request, jsonify, Response, stream_with_context
from werkzeug.utils import secure_filename
import threading

# ── Ensure ml/ is importable ──
sys.path.insert(0, os.path.join(os.path.dirname(__file__), 'ml'))

# ── Paths ──
BASE_DIR   = os.path.dirname(os.path.abspath(__file__))
MODEL_DIR  = os.path.join(BASE_DIR, 'models')
DATA_DIR   = os.path.join(BASE_DIR, 'data')
UPLOAD_DIR = os.path.join(BASE_DIR, 'uploads')
os.makedirs(UPLOAD_DIR, exist_ok=True)

# Ensure logs dir
LOG_DIR = os.path.join(BASE_DIR, 'logs')
os.makedirs(LOG_DIR, exist_ok=True)


def setup_logging():
    logger = logging.getLogger()
    logger.setLevel(logging.INFO)

    fmt = logging.Formatter('%(asctime)s %(levelname)-8s %(name)s: %(message)s')

    # Console handler
    ch = logging.StreamHandler()
    ch.setFormatter(fmt)
    logger.addHandler(ch)

    # Rotating file handler
    fh = RotatingFileHandler(os.path.join(LOG_DIR, 'app.log'), maxBytes=5_000_000, backupCount=3)
    fh.setFormatter(fmt)
    logger.addHandler(fh)


setup_logging()
logger = logging.getLogger(__name__)

SEQUENCE_LENGTH = 187
SAMPLING_RATE   = 360   # Hz

app = Flask(__name__)
app.config['MAX_CONTENT_LENGTH'] = 16 * 1024 * 1024  # 16 MB upload limit
app.config['SECRET_KEY'] = os.environ.get('SECRET_KEY', 'ecg-demo-secret-key')

# ────────────────────────────────────────────────────────────
# MODEL LOADING
# ────────────────────────────────────────────────────────────

model  = None
scaler = None
model_loaded = False
model_load_error = None


def load_model_and_scaler():
    global model, scaler, model_loaded, model_load_error
    try:
        import tensorflow as tf
        logger.info("TensorFlow available — attempting to load model")
        model_path  = os.path.join(MODEL_DIR, 'ecg_cnn_lstm_best.h5')
        scaler_path = os.path.join(MODEL_DIR, 'scaler.pkl')
        
        if os.path.exists(model_path):
            model = tf.keras.models.load_model(model_path)
            logger.info(f"Loaded model from {model_path}")
        else:
            # Build a fresh untrained model for demo purposes
            logger.warning("No trained model found — building demo model")
            from train_model import build_cnn_lstm_model
            model = build_cnn_lstm_model()
        
        if os.path.exists(scaler_path):
            with open(scaler_path, 'rb') as f:
                scaler = pickle.load(f)
            logger.info(f"Loaded scaler from {scaler_path}")
        
        model_loaded = True
        logger.info("Model ready for inference")
    except Exception as e:
        model_load_error = str(e)
        logger.exception("Model load error")


# Load in background thread so Flask starts immediately
load_thread = threading.Thread(target=load_model_and_scaler)
load_thread.start()


# ────────────────────────────────────────────────────────────
# ECG SIGNAL UTILITIES
# ────────────────────────────────────────────────────────────

def preprocess_signal(signal: np.ndarray) -> np.ndarray:
    """
    Preprocess a raw ECG segment for model inference.
    1. Ensure correct length (pad/trim to SEQUENCE_LENGTH)
    2. Z-score normalize (remove baseline wander)
    3. Per-sample normalization
    4. Reshape to (1, SEQUENCE_LENGTH, 1)
    """
    # Ensure correct length
    if len(signal) > SEQUENCE_LENGTH:
        signal = signal[:SEQUENCE_LENGTH]
    elif len(signal) < SEQUENCE_LENGTH:
        signal = np.pad(signal, (0, SEQUENCE_LENGTH - len(signal)), mode='edge')
    
    signal = signal.astype(np.float32)
    
    # Z-score normalize using fitted scaler (if available)
    if scaler is not None:
        signal = scaler.transform(signal.reshape(1, -1)).flatten()
    
    # Per-sample normalization
    mean, std = signal.mean(), signal.std() + 1e-8
    signal = (signal - mean) / std
    
    return signal.reshape(1, SEQUENCE_LENGTH, 1)


def predict_ecg(signal: np.ndarray) -> dict:
    """
    Run inference on a single ECG window.
    Returns: {
        label: 'Normal' | 'Arrhythmia',
        confidence: float (0–1),
        probability_normal: float,
        probability_arrhythmia: float,
        risk_level: 'Low' | 'Medium' | 'High'
    }
    """
    if model is None:
        # Demo mode: rule-based prediction
        return _demo_prediction(signal)

    x = preprocess_signal(signal)

    # 🔑 SIGMOID OUTPUT → single probability
    p_arrhythmia = float(model.predict(x, verbose=0)[0][0])
    p_normal = 1.0 - p_arrhythmia

    label = 'Arrhythmia' if p_arrhythmia > 0.5 else 'Normal'
    confidence = max(p_normal, p_arrhythmia)

    if label == 'Arrhythmia':
        if confidence > 0.85:
            risk = 'High'
        elif confidence > 0.65:
            risk = 'Medium'
        else:
            risk = 'Low'
    else:
        risk = 'Low'

    return {
        'label':                  label,
        'confidence':             round(confidence, 4),
        'probability_normal':     round(p_normal, 4),
        'probability_arrhythmia': round(p_arrhythmia, 4),
        'risk_level':             risk
    }


def _demo_prediction(signal: np.ndarray) -> dict:
    """
    Heuristic-based demo prediction when model is not loaded.
    Uses R-peak amplitude variance and QRS width as proxies.
    """
    signal = signal.astype(np.float32)
    if signal.max() != signal.min():
        signal = (signal - signal.min()) / (signal.max() - signal.min())
    
    # Simple heuristics
    variance    = float(np.var(signal))
    peak_value  = float(np.max(signal))
    zero_cross  = int(np.sum(np.diff(np.sign(signal - signal.mean())) != 0))
    
    # Rough classification
    is_arrhythmia = (variance > 0.08) or (zero_cross > 30) or (peak_value < 0.4)
    
    if is_arrhythmia:
        p_arr  = min(0.9, 0.5 + variance * 2)
        p_norm = 1.0 - p_arr
        risk   = 'High' if p_arr > 0.8 else 'Medium'
    else:
        p_norm = min(0.95, 0.7 + peak_value * 0.2)
        p_arr  = 1.0 - p_norm
        risk   = 'Low'
    
    return {
        'label':                  'Arrhythmia' if is_arrhythmia else 'Normal',
        'confidence':             round(max(p_norm, p_arr), 4),
        'probability_normal':     round(p_norm, 4),
        'probability_arrhythmia': round(p_arr, 4),
        'risk_level':             risk
    }




def generate_ecg_plot(signal: np.ndarray, prediction: dict, 
                       show_annotations=True) -> str:
    """
    Generates an ECG waveform plot as a base64-encoded PNG.
    Highlights abnormal segments if arrhythmia is detected.
    """
    time_axis = np.linspace(0, len(signal) / SAMPLING_RATE * 1000, len(signal))  # ms
    
    fig, ax = plt.subplots(figsize=(10, 3.5), facecolor='#0a0e1a')
    ax.set_facecolor('#0a0e1a')
    
    # Grid (ECG paper style)
    ax.grid(True, color='#1a3a2a', linewidth=0.5, alpha=0.7)
    for spine in ax.spines.values():
        spine.set_color('#2a4a3a')
    
    # Color based on prediction
    is_arrhythmia = prediction['label'] == 'Arrhythmia'
    line_color    = '#ff4757' if is_arrhythmia else '#2ed573'
    fill_alpha    = 0.08
    
    # Plot ECG signal
    ax.plot(time_axis, signal, color=line_color, linewidth=1.5, zorder=3)
    ax.fill_between(time_axis, signal, signal.min(), alpha=fill_alpha, color=line_color)
    
    # Highlight abnormal segments (simple R-peak region highlighting)
    if is_arrhythmia and show_annotations:
        # Find regions of high activity
        threshold = np.mean(np.abs(signal)) + 1.5 * np.std(np.abs(signal))
        abnormal  = np.abs(signal) > threshold
        
        in_segment = False
        seg_start  = 0
        for i, is_abn in enumerate(abnormal):
            if is_abn and not in_segment:
                seg_start = i; in_segment = True
            elif not is_abn and in_segment:
                ax.axvspan(time_axis[seg_start], time_axis[i],
                           alpha=0.15, color='#ff4757', zorder=2)
                in_segment = False
    
    # Labels
    ax.set_xlabel('Time (ms)', color='#8899aa', fontsize=9)
    ax.set_ylabel('Amplitude (mV)', color='#8899aa', fontsize=9)
    ax.tick_params(colors='#8899aa', labelsize=8)
    
    title_color = '#ff4757' if is_arrhythmia else '#2ed573'
    risk_str    = f" [{prediction['risk_level']} Risk]" if is_arrhythmia else ""
    ax.set_title(
        f"ECG Signal — {prediction['label']}{risk_str}  "
        f"(Confidence: {prediction['confidence']*100:.1f}%)",
        color=title_color, fontsize=10, fontweight='bold'
    )
    
    plt.tight_layout(pad=0.5)
    
    buf = io.BytesIO()
    plt.savefig(buf, format='png', dpi=120, bbox_inches='tight',
                facecolor=fig.get_facecolor())
    plt.close(fig)
    buf.seek(0)
    return base64.b64encode(buf.read()).decode('utf-8')


# ────────────────────────────────────────────────────────────
# DEMO DATA GENERATOR (for streaming simulation)
# ────────────────────────────────────────────────────────────

def get_demo_ecg_samples():
    """Load pre-saved demo samples, or generate synthetic ones."""
    demo_path = os.path.join(DATA_DIR, 'demo_samples.pkl')
    if os.path.exists(demo_path):
        with open(demo_path, 'rb') as f:
            return pickle.load(f)
    
    # Generate synthetic
    sys.path.insert(0, os.path.join(BASE_DIR, 'ml'))
    from train_model import generate_realistic_ecg_beat
    
    normal     = [generate_realistic_ecg_beat(0) for _ in range(10)]
    arrhythmia = [generate_realistic_ecg_beat(1) for _ in range(10)]
    
    return {
        'normal':             [s.tolist() for s in normal],
        'arrhythmia':         [s.tolist() for s in arrhythmia],
        'normal_labels':      [0]*10,
        'arrhythmia_labels':  [1]*10
    }


# --- Health details helper for richer `/health` response ---
def _health_details():
    return {
        'model_loaded': model_loaded,
        'model_error': model_load_error,
        'model_present': os.path.exists(os.path.join(MODEL_DIR, 'ecg_cnn_lstm_best.h5')),
        'scaler_present': os.path.exists(os.path.join(MODEL_DIR, 'scaler.pkl'))
    }


# ────────────────────────────────────────────────────────────
# ROUTES
# ────────────────────────────────────────────────────────────

@app.route('/')
def index():
    """Serve the main ECG dashboard UI."""
    return render_template('index.html')


@app.route('/health')
def health():
    details = _health_details()
    status = 'ok' if details['model_loaded'] or details['model_error'] else 'starting'
    return jsonify({
        'status':       status,
        'details':      details
    })


@app.route('/model_info')
def model_info():
    """Return model architecture details and performance metrics."""
    metrics_path = os.path.join(MODEL_DIR, 'metrics.json')
    
    info = {
        'architecture': {
            'name':        'CNN + LSTM Hybrid',
            'layers': [
                {'type': 'Conv1D', 'filters': 64,  'kernel': 5, 'purpose': 'QRS morphology detection'},
                {'type': 'Conv1D', 'filters': 128, 'kernel': 3, 'purpose': 'Beat pattern extraction'},
                {'type': 'Conv1D', 'filters': 256, 'kernel': 3, 'purpose': 'Abstract feature learning'},
                {'type': 'LSTM',   'units':   128,              'purpose': 'Temporal sequence modelling'},
                {'type': 'LSTM',   'units':   64,               'purpose': 'Rhythm summary encoding'},
                {'type': 'Dense',  'units':   2,                'purpose': 'Binary classification'}
            ],
            'input_shape': [187, 1],
            'output':      'Softmax (2 classes)'
        },
        'dataset': {
            'name':          'MIT-BIH Arrhythmia Database',
            'sampling_rate': '360 Hz',
            'window_size':   '187 samples (~0.52s)',
            'classes':       ['Normal', 'Arrhythmia'],
            'source':        'https://physionet.org/content/mitdb/'
        },
        'model_loaded': model_loaded
    }
    
    if os.path.exists(metrics_path):
        with open(metrics_path) as f:
            info['performance'] = json.load(f)
    
    return jsonify(info)


@app.route('/demo_ecg')
def demo_ecg():
    """Return a demo ECG signal with its prediction."""
    ecg_type = request.args.get('type', 'random')
    
    samples = get_demo_ecg_samples()
    
    if ecg_type == 'normal':
        idx    = np.random.randint(0, len(samples['normal']))
        signal = np.array(samples['normal'][idx])
    elif ecg_type == 'arrhythmia':
        idx    = np.random.randint(0, len(samples['arrhythmia']))
        signal = np.array(samples['arrhythmia'][idx])
    else:
        # Random
        if np.random.random() > 0.4:
            idx    = np.random.randint(0, len(samples['normal']))
            signal = np.array(samples['normal'][idx])
        else:
            idx    = np.random.randint(0, len(samples['arrhythmia']))
            signal = np.array(samples['arrhythmia'][idx])
    
    prediction = predict_ecg(signal)
    plot_b64   = generate_ecg_plot(signal, prediction)
    
    return jsonify({
        'signal':     signal.tolist(),
        'prediction': prediction,
        'plot':       plot_b64,
        'time_axis':  np.linspace(0, len(signal)/SAMPLING_RATE*1000, len(signal)).tolist()
    })


@app.route('/predict', methods=['POST'])
def predict():
    """Predict arrhythmia from a posted ECG signal array."""
    data = request.get_json()
    if not data or 'signal' not in data:
        return jsonify({'error': 'No signal data provided'}), 400
    
    try:
        signal     = np.array(data['signal'], dtype=np.float32)
        prediction = predict_ecg(signal)
        plot_b64   = generate_ecg_plot(signal, prediction,
                                        show_annotations=data.get('show_annotations', True))
        
        return jsonify({
            'prediction': prediction,
            'plot':       plot_b64,
            'signal_stats': {
                'length':    int(len(signal)),
                'mean':      round(float(signal.mean()), 4),
                'std':       round(float(signal.std()), 4),
                'min':       round(float(signal.min()), 4),
                'max':       round(float(signal.max()), 4)
            }
        })
    except Exception as e:
        return jsonify({'error': str(e)}), 500


@app.route('/upload', methods=['POST'])
def upload():
    """
    Upload an ECG file (CSV or .npy) for analysis.
    
    Expected CSV format:
      - One row per ECG window (187 values)
      - OR single column of raw samples (segmented automatically)
    """
    if 'file' not in request.files:
        return jsonify({'error': 'No file uploaded'}), 400
    
    file = request.files['file']
    if file.filename == '':
        return jsonify({'error': 'Empty filename'}), 400
    
    filename = secure_filename(file.filename)
    filepath = os.path.join(UPLOAD_DIR, filename)
    file.save(filepath)
    
    try:
        if filename.endswith('.npy'):
            data = np.load(filepath)
        elif filename.endswith('.csv'):
            import pandas as pd
            df   = pd.read_csv(filepath, header=None)
            data = df.values.astype(np.float32)
        else:
            return jsonify({'error': 'Unsupported format. Use .csv or .npy'}), 400
        
        # Handle different shapes
        if data.ndim == 1:
            # Single signal — segment it
            n_windows = len(data) // SEQUENCE_LENGTH
            data = data[:n_windows * SEQUENCE_LENGTH].reshape(n_windows, SEQUENCE_LENGTH)
        elif data.shape[1] > SEQUENCE_LENGTH:
            data = data[:, :SEQUENCE_LENGTH]
        
        # Predict all windows
        results    = []
        n_arrhythmia = 0
        for i, row in enumerate(data[:50]):  # Cap at 50 windows
            pred = predict_ecg(row)
            results.append({
                'window':     i,
                'prediction': pred
            })
            if pred['label'] == 'Arrhythmia':
                n_arrhythmia += 1
        
        # Generate multi-window plot
        plot_b64 = _generate_multi_window_plot(data[:min(8, len(data))], results[:8])
        
        return jsonify({
            'filename':         filename,
            'n_windows':        len(results),
            'n_arrhythmia':     n_arrhythmia,
            'arrhythmia_ratio': round(n_arrhythmia / max(1, len(results)), 3),
            'results':          results,
            'plot':             plot_b64
        })
        
    except Exception as e:
        return jsonify({'error': str(e)}), 500
    finally:
        if os.path.exists(filepath):
            os.remove(filepath)


def _generate_multi_window_plot(signals, results):
    """Plot multiple ECG windows stacked vertically."""
    n = len(signals)
    fig, axes = plt.subplots(n, 1, figsize=(10, 1.8*n), facecolor='#0a0e1a')
    if n == 1: axes = [axes]
    
    for ax, signal, res in zip(axes, signals, results):
        ax.set_facecolor('#0a0e1a')
        t   = np.linspace(0, len(signal)/SAMPLING_RATE*1000, len(signal))
        col = '#ff4757' if res['prediction']['label'] == 'Arrhythmia' else '#2ed573'
        ax.plot(t, signal, color=col, linewidth=1.2)
        ax.grid(True, color='#1a3a2a', linewidth=0.3, alpha=0.5)
        ax.set_ylabel(f"W{res['window']}", color='#8899aa', fontsize=7)
        ax.tick_params(colors='#8899aa', labelsize=6)
        label = res['prediction']['label']
        conf  = res['prediction']['confidence'] * 100
        ax.set_title(f"{label}  ({conf:.0f}%)", color=col, fontsize=7, pad=1)
        for spine in ax.spines.values(): spine.set_color('#2a4a3a')
    
    axes[-1].set_xlabel('Time (ms)', color='#8899aa', fontsize=8)
    plt.tight_layout(pad=0.3)
    
    buf = io.BytesIO()
    plt.savefig(buf, format='png', dpi=100, bbox_inches='tight',
                facecolor=fig.get_facecolor())
    plt.close(fig)
    buf.seek(0)
    return base64.b64encode(buf.read()).decode('utf-8')


@app.route('/stream')
def stream():
    """
    Server-Sent Events (SSE) endpoint for real-time ECG streaming.
    Streams ECG windows one at a time with predictions.

    Query params:
      type: 'normal' | 'arrhythmia' | 'mixed' (default)
      speed: ms between windows (default 500)
    """
    ecg_type = request.args.get('type', 'mixed')
    speed    = max(100, min(2000, int(request.args.get('speed', 500))))

    samples  = get_demo_ecg_samples()

    def event_generator():
        """Yields SSE-formatted JSON events for each ECG window."""
        window_idx = 0

        normal_pool     = [np.array(s) for s in samples['normal']]
        arrhythmia_pool = [np.array(s) for s in samples['arrhythmia']]

        # Create a stream sequence
        if ecg_type == 'normal':
            pool = normal_pool * 5
        elif ecg_type == 'arrhythmia':
            pool = arrhythmia_pool * 5
        else:
            # Mixed: mostly normal with some arrhythmia
            pool = (normal_pool * 3 + arrhythmia_pool) * 2
            np.random.shuffle(pool)

        # Stream point-by-point within windows, predict per window
        for signal in pool:
            chunk_size = 20

            # Send signal data in chunks for smooth visualization
            for i in range(0, len(signal), chunk_size):
                chunk = signal[i:i + chunk_size]
                data = json.dumps({
                    'type':       'chunk',
                    'chunk':      chunk.tolist(),
                    'chunk_idx':  i,
                    'window_idx': window_idx
                })
                yield f"data: {data}\n\n"
                time.sleep(speed / 1000 / (len(signal) / chunk_size))

            # 🔐 SAFE prediction (prevents SSE crash)
            try:
                prediction = predict_ecg(signal)
                data = json.dumps({
                    'type':       'prediction',
                    'window_idx': window_idx,
                    'signal':     signal.tolist(),
                    'prediction': prediction
                })
                yield f"data: {data}\n\n"

            except Exception as e:
                error_data = json.dumps({
                    'type':       'error',
                    'window_idx': window_idx,
                    'message':    str(e)
                })
                yield f"data: {error_data}\n\n"

            window_idx += 1
            time.sleep(0.2)

        # End-of-stream marker
        yield f"data: {json.dumps({'type': 'done'})}\n\n"

    return Response(
        stream_with_context(event_generator()),
        mimetype='text/event-stream',
        headers={
            'Cache-Control': 'no-cache',
            'X-Accel-Buffering': 'no'
        }
    )



# ────────────────────────────────────────────────────────────
# ERROR HANDLERS
# ────────────────────────────────────────────────────────────

@app.errorhandler(404)
def not_found(e):
    return jsonify({'error': 'Not found'}), 404

@app.errorhandler(500)
def server_error(e):
    return jsonify({'error': 'Internal server error', 'detail': str(e)}), 500


# ────────────────────────────────────────────────────────────
# ENTRY POINT
# ────────────────────────────────────────────────────────────

if __name__ == '__main__':
    port  = int(os.environ.get('PORT', 5000))
    debug = os.environ.get('FLASK_ENV', 'production') == 'development'
    
    print(f"\n🫀 ECG Arrhythmia Detection Server")
    print(f"   URL:   http://localhost:{port}")
    print(f"   Debug: {debug}")
    print(f"   Model: {'Loaded' if model_loaded else 'Loading...'}\n")
    
    app.run(host='0.0.0.0', port=port, debug=debug, threaded=True)
