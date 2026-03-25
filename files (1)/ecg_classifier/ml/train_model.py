"""
ECG Arrhythmia Detection - CNN + LSTM Hybrid Model Training
===========================================================
Dataset: MIT-BIH Arrhythmia Dataset (preprocessed CSV from Kaggle)
Source:  https://www.kaggle.com/datasets/shayanfazeli/heartbeat
         (mitbih_train.csv, mitbih_test.csv)

Architecture Rationale (Biomedical Perspective):
-------------------------------------------------
1D-CNN: ECG signals are 1-dimensional time series. Convolutional filters
        act as learned morphological detectors — similar to how cardiologists
        visually scan for P-waves, QRS complexes, and T-waves. Multiple
        filters at different scales capture beat-level features.

LSTM:   After CNN feature extraction, sequential patterns across the signal
        window encode rhythm. LSTMs model temporal dependencies (e.g.,
        irregular R-R intervals indicating atrial fibrillation) that CNNs
        alone cannot capture.

This hybrid approach mirrors clinical practice: first detect individual
morphological abnormalities (CNN), then evaluate the rhythm over time (LSTM).

Signal Specifications:
- Sampling Rate: 360 Hz (MIT-BIH standard)
- Window Size:   187 samples (~0.52 seconds — captures one full heartbeat)
- Labels:        0 = Normal, 1-4 = Various Arrhythmia classes (grouped as 1)
"""

import os
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import json
import pickle
from datetime import datetime

# Deep Learning
import tensorflow as tf
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import (
    Conv1D, MaxPooling1D, LSTM, Dense, Dropout,
    BatchNormalization, Flatten, Reshape
)
from tensorflow.keras.callbacks import (
    EarlyStopping, ModelCheckpoint, ReduceLROnPlateau
)
from tensorflow.keras.utils import to_categorical
from sklearn.utils import class_weight
from sklearn.metrics import (
    classification_report, confusion_matrix,
    accuracy_score, f1_score, roc_auc_score
)
from sklearn.preprocessing import StandardScaler
import seaborn as sns

# ────────────────────────────────────────────────────────────
# CONFIGURATION
# ────────────────────────────────────────────────────────────
SEQUENCE_LENGTH = 187     # samples per ECG window (one heartbeat)
SAMPLING_RATE   = 360     # Hz — MIT-BIH standard
N_CLASSES       = 2       # Normal vs Arrhythmia (binary)
BATCH_SIZE      = 128
EPOCHS          = 30
LEARNING_RATE   = 0.001
MODEL_DIR       = os.path.join(os.path.dirname(__file__), '..', 'models')
DATA_DIR        = os.path.join(os.path.dirname(__file__), '..', 'data')

os.makedirs(MODEL_DIR, exist_ok=True)
os.makedirs(DATA_DIR, exist_ok=True)


# ────────────────────────────────────────────────────────────
# DATA GENERATION (Synthetic MIT-BIH-like data)
# Replace this section with actual CSV loading when available
# ────────────────────────────────────────────────────────────

def generate_realistic_ecg_beat(label, noise_level=0.02):
    """
    Generates a realistic synthetic ECG beat for demonstration.
    In production, replace with actual MIT-BIH CSV data.
    
    Normal beat:     Clean P-QRS-T complex
    Arrhythmia beat: Distorted morphology (wide QRS, inverted T, irregular)
    """
    t = np.linspace(0, 1, SEQUENCE_LENGTH)
    signal = np.zeros(SEQUENCE_LENGTH)
    
    if label == 0:  # Normal sinus rhythm
        # P-wave: small positive deflection before QRS
        p_center = int(0.15 * SEQUENCE_LENGTH)
        p_wave = 0.15 * np.exp(-0.5 * ((t - t[p_center]) / 0.04) ** 2)
        
        # QRS complex: sharp large deflection (R-peak dominant)
        qrs_center = int(0.35 * SEQUENCE_LENGTH)
        q_wave = -0.1 * np.exp(-0.5 * ((t - t[int(0.30 * SEQUENCE_LENGTH)]) / 0.015) ** 2)
        r_wave =  1.0 * np.exp(-0.5 * ((t - t[qrs_center]) / 0.012) ** 2)
        s_wave = -0.2 * np.exp(-0.5 * ((t - t[int(0.40 * SEQUENCE_LENGTH)]) / 0.015) ** 2)
        
        # T-wave: broad positive deflection after QRS
        t_center = int(0.65 * SEQUENCE_LENGTH)
        t_wave = 0.35 * np.exp(-0.5 * ((t - t[t_center]) / 0.08) ** 2)
        
        signal = p_wave + q_wave + r_wave + s_wave + t_wave
        noise = np.random.normal(0, noise_level, SEQUENCE_LENGTH)
        signal += noise
        
    else:  # Arrhythmia (simulating PVC, AFib-like patterns)
        arrhythmia_type = np.random.choice(['pvc', 'lbbb', 'rbbb'])
        
        if arrhythmia_type == 'pvc':
            # Premature Ventricular Contraction: wide, bizarre QRS
            qrs_center = int(np.random.uniform(0.25, 0.45) * SEQUENCE_LENGTH)
            signal = 1.4 * np.exp(-0.5 * ((t - t[qrs_center]) / 0.03) ** 2)
            signal -= 0.6 * np.exp(-0.5 * ((t - t[int((qrs_center/SEQUENCE_LENGTH + 0.08) * SEQUENCE_LENGTH)]) / 0.04) ** 2)
            
        elif arrhythmia_type == 'lbbb':
            # Left Bundle Branch Block: notched, wide QRS
            qrs_center = int(0.38 * SEQUENCE_LENGTH)
            signal  = 0.5 * np.exp(-0.5 * ((t - t[qrs_center]) / 0.025) ** 2)
            signal += 0.7 * np.exp(-0.5 * ((t - t[int(0.44 * SEQUENCE_LENGTH)]) / 0.025) ** 2)
            signal -= 0.3 * np.exp(-0.5 * ((t - t[int(0.32 * SEQUENCE_LENGTH)]) / 0.02) ** 2)
            # Inverted T-wave (negative)
            signal -= 0.25 * np.exp(-0.5 * ((t - t[int(0.68 * SEQUENCE_LENGTH)]) / 0.08) ** 2)
            
        else:  # rbbb
            # Right Bundle Branch Block: rsR' pattern
            qrs_center = int(0.38 * SEQUENCE_LENGTH)
            signal  =  0.9 * np.exp(-0.5 * ((t - t[qrs_center]) / 0.018) ** 2)
            signal -= 0.15 * np.exp(-0.5 * ((t - t[int(0.42 * SEQUENCE_LENGTH)]) / 0.015) ** 2)
            signal += 0.4  * np.exp(-0.5 * ((t - t[int(0.50 * SEQUENCE_LENGTH)]) / 0.020) ** 2)
        
        noise = np.random.normal(0, noise_level * 1.5, SEQUENCE_LENGTH)
        signal += noise
    
    # Normalize to [-1, 1]
    if signal.max() != signal.min():
        signal = 2 * (signal - signal.min()) / (signal.max() - signal.min()) - 1
    return signal


def load_or_generate_data():
    """
    Attempts to load actual MIT-BIH CSV data. Falls back to synthetic data.
    
    MIT-BIH CSV Format (Kaggle version):
    - 187 feature columns + 1 label column
    - Labels: 0=Normal, 1=SVEB, 2=VEB, 3=Fusion, 4=Unknown
    - We binarize: 0 = Normal, 1 = Arrhythmia (any non-zero class)
    """
    train_path = os.path.join(DATA_DIR, 'mitbih_train.csv')
    test_path  = os.path.join(DATA_DIR, 'mitbih_test.csv')
    
    if os.path.exists(train_path) and os.path.exists(test_path):
        print("✓ Loading actual MIT-BIH dataset...")
        train_df = pd.read_csv(train_path, header=None)
        test_df  = pd.read_csv(test_path,  header=None)
        
        X_train = train_df.iloc[:, :187].values.astype(np.float32)
        y_train = (train_df.iloc[:, 187].values != 0).astype(int)  # Binarize
        
        X_test  = test_df.iloc[:, :187].values.astype(np.float32)
        y_test  = (test_df.iloc[:, 187].values != 0).astype(int)
        
        print(f"  Train samples: {len(X_train):,} | Test samples: {len(X_test):,}")
    else:
        print("⚠ MIT-BIH CSV not found. Generating synthetic ECG data...")
        print("  Download from: https://www.kaggle.com/datasets/shayanfazeli/heartbeat")
        print("  Place mitbih_train.csv and mitbih_test.csv in the /data/ folder")
        
        # Generate balanced synthetic dataset
        n_per_class_train = 5000
        n_per_class_test  = 1000
        
        X_train, y_train = [], []
        X_test,  y_test  = [], []
        
        for label in [0, 1]:
            for _ in range(n_per_class_train):
                X_train.append(generate_realistic_ecg_beat(label))
                y_train.append(label)
            for _ in range(n_per_class_test):
                X_test.append(generate_realistic_ecg_beat(label, noise_level=0.03))
                y_test.append(label)
        
        X_train = np.array(X_train, dtype=np.float32)
        y_train = np.array(y_train, dtype=int)
        X_test  = np.array(X_test,  dtype=np.float32)
        y_test  = np.array(y_test,  dtype=int)
        
        # Shuffle
        idx_train = np.random.permutation(len(X_train))
        X_train, y_train = X_train[idx_train], y_train[idx_train]
        idx_test  = np.random.permutation(len(X_test))
        X_test, y_test = X_test[idx_test], y_test[idx_test]
    
    return X_train, y_train, X_test, y_test


# ────────────────────────────────────────────────────────────
# PREPROCESSING PIPELINE
# ────────────────────────────────────────────────────────────

def preprocess_ecg(X_train, X_test):
    """
    ECG-specific preprocessing:
    1. Z-score normalization: removes baseline wander (DC offset)
    2. Feature scaling fitted on training data only (no data leakage)
    3. Reshape for CNN input: (samples, timesteps, channels)
    """
    scaler = StandardScaler()
    
    # Normalize: zero mean, unit variance per sample dimension
    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled  = scaler.transform(X_test)
    
    # Additional per-sample normalization (removes amplitude variation)
    def normalize_per_sample(X):
        means = X.mean(axis=1, keepdims=True)
        stds  = X.std(axis=1, keepdims=True) + 1e-8
        return (X - means) / stds
    
    X_train_scaled = normalize_per_sample(X_train_scaled)
    X_test_scaled  = normalize_per_sample(X_test_scaled)
    
    # Reshape for 1D CNN: (n_samples, sequence_length, 1_channel)
    X_train_scaled = X_train_scaled.reshape(-1, SEQUENCE_LENGTH, 1)
    X_test_scaled  = X_test_scaled.reshape(-1, SEQUENCE_LENGTH, 1)
    
    # Save scaler for inference
    scaler_path = os.path.join(MODEL_DIR, 'scaler.pkl')
    with open(scaler_path, 'wb') as f:
        pickle.dump(scaler, f)
    
    print(f"✓ Preprocessing complete. Scaler saved to {scaler_path}")
    return X_train_scaled, X_test_scaled, scaler


# ────────────────────────────────────────────────────────────
# CNN + LSTM MODEL ARCHITECTURE
# ────────────────────────────────────────────────────────────

def build_cnn_lstm_model(sequence_length=187, n_classes=2):
    """
    Hybrid CNN-LSTM Architecture for ECG Arrhythmia Classification
    
    Block 1 (CNN Feature Extraction):
        Conv1D(64, kernel=5)  → Detect fine-grained beat features (QRS morphology)
        BatchNorm → Stabilizes training, acts as regularizer
        MaxPooling(2)         → Reduce temporal resolution, increase receptive field
        
    Block 2 (CNN Feature Refinement):
        Conv1D(128, kernel=3) → Higher-level morphological patterns
        BatchNorm + Dropout   → Regularization to prevent overfitting
        MaxPooling(2)
        
    Block 3 (CNN Deep Features):
        Conv1D(256, kernel=3) → Abstract feature representations
        BatchNorm + Dropout
        MaxPooling(2)
        
    LSTM Block (Temporal Pattern Learning):
        LSTM(128, return_sequences=True) → Learn sequential dependencies
        LSTM(64)                          → Compress temporal representation
        Dropout(0.4)                      → Prevent overfitting
        
    Classification Head:
        Dense(64, ReLU) → Non-linear decision boundary
        Dense(n_classes, Softmax) → Probabilistic output
    """
    model = Sequential([
        # ── CNN Block 1: Morphological Feature Extraction ──
        Conv1D(filters=64, kernel_size=5, activation='relu',
               padding='same', input_shape=(sequence_length, 1),
               name='conv1_features'),
        BatchNormalization(name='bn1'),
        MaxPooling1D(pool_size=2, name='pool1'),
        Dropout(0.2, name='drop1'),
        
        # ── CNN Block 2: Higher-Level Feature Refinement ──
        Conv1D(filters=128, kernel_size=3, activation='relu',
               padding='same', name='conv2_features'),
        BatchNormalization(name='bn2'),
        MaxPooling1D(pool_size=2, name='pool2'),
        Dropout(0.25, name='drop2'),
        
        # ── CNN Block 3: Deep Abstract Features ──
        Conv1D(filters=256, kernel_size=3, activation='relu',
               padding='same', name='conv3_features'),
        BatchNormalization(name='bn3'),
        MaxPooling1D(pool_size=2, name='pool3'),
        Dropout(0.3, name='drop3'),
        
        # ── LSTM Block: Temporal Dependency Learning ──
        # After pooling: sequence length ≈ 23 (187 / 2 / 2 / 2 = 23)
        LSTM(128, return_sequences=True, name='lstm1_temporal',
             recurrent_dropout=0.1),
        LSTM(64, return_sequences=False, name='lstm2_summary',
             recurrent_dropout=0.1),
        Dropout(0.4, name='drop_lstm'),
        
        # ── Classification Head ──
        Dense(64, activation='relu', name='fc_decision'),
        Dropout(0.3, name='drop_fc'),
        Dense(n_classes, activation='softmax', name='output_probabilities')
    ])
    
    model.compile(
        optimizer=tf.keras.optimizers.Adam(learning_rate=LEARNING_RATE),
        loss='categorical_crossentropy',
        metrics=['accuracy',
                 tf.keras.metrics.Precision(name='precision'),
                 tf.keras.metrics.Recall(name='recall'),
                 tf.keras.metrics.AUC(name='auc')]
    )
    return model


# ────────────────────────────────────────────────────────────
# TRAINING PIPELINE
# ────────────────────────────────────────────────────────────

def train_model():
    print("\n" + "="*60)
    print(" ECG ARRHYTHMIA DETECTION — CNN+LSTM TRAINING")
    print("="*60)
    
    # 1. Load Data
    X_train, y_train, X_test, y_test = load_or_generate_data()
    print(f"\n📊 Class Distribution:")
    print(f"   Train → Normal: {(y_train==0).sum():,} | Arrhythmia: {(y_train==1).sum():,}")
    print(f"   Test  → Normal: {(y_test==0).sum():,}  | Arrhythmia: {(y_test==1).sum():,}")
    
    # 2. Preprocess
    X_train_p, X_test_p, scaler = preprocess_ecg(X_train, X_test)
    
    # One-hot encode labels
    y_train_cat = to_categorical(y_train, num_classes=N_CLASSES)
    y_test_cat  = to_categorical(y_test,  num_classes=N_CLASSES)
    
    # Compute class weights to handle imbalance (MIT-BIH is ~80% normal)
    cw = class_weight.compute_class_weight(
        'balanced', classes=np.unique(y_train), y=y_train
    )
    class_weights = {i: cw[i] for i in range(len(cw))}
    print(f"\n⚖ Class Weights: {class_weights}")
    
    # 3. Build Model
    model = build_cnn_lstm_model(SEQUENCE_LENGTH, N_CLASSES)
    model.summary()
    
    # 4. Callbacks
    model_path = os.path.join(MODEL_DIR, 'ecg_cnn_lstm_best.h5')
    callbacks = [
        EarlyStopping(
            monitor='val_auc', patience=8, restore_best_weights=True,
            mode='max', verbose=1
        ),
        ModelCheckpoint(
            filepath=model_path, monitor='val_auc',
            save_best_only=True, mode='max', verbose=1
        ),
        ReduceLROnPlateau(
            monitor='val_loss', factor=0.5, patience=4,
            min_lr=1e-6, verbose=1
        )
    ]
    
    # 5. Train
    print(f"\n🚀 Training CNN+LSTM for up to {EPOCHS} epochs...")
    history = model.fit(
        X_train_p, y_train_cat,
        batch_size=BATCH_SIZE,
        epochs=EPOCHS,
        validation_split=0.15,
        callbacks=callbacks,
        class_weight=class_weights,
        verbose=1
    )
    
    # 6. Evaluate
    print("\n📈 Evaluating on Test Set...")
    y_pred_proba = model.predict(X_test_p)
    y_pred = np.argmax(y_pred_proba, axis=1)
    
    report = classification_report(
        y_test, y_pred,
        target_names=['Normal', 'Arrhythmia'],
        digits=4
    )
    print("\n" + report)
    
    # Save metrics
    metrics = {
        'accuracy':  float(accuracy_score(y_test, y_pred)),
        'f1_score':  float(f1_score(y_test, y_pred, average='weighted')),
        'roc_auc':   float(roc_auc_score(y_test, y_pred_proba[:, 1])),
        'report':    report,
        'timestamp': datetime.now().isoformat()
    }
    metrics_path = os.path.join(MODEL_DIR, 'metrics.json')
    with open(metrics_path, 'w') as f:
        json.dump(metrics, f, indent=2)
    
    # 7. Save training plots
    _save_training_plots(history, model_path.replace('.h5', '_training.png'))
    _save_confusion_matrix(y_test, y_pred, 
                           os.path.join(MODEL_DIR, 'confusion_matrix.png'))
    
    # 8. Save sample ECG signals for demo streaming
    _save_demo_samples(X_test, y_test, scaler)
    
    print(f"\n✅ Training Complete!")
    print(f"   Model saved:   {model_path}")
    print(f"   Metrics saved: {metrics_path}")
    print(f"   Accuracy:      {metrics['accuracy']:.4f}")
    print(f"   F1-Score:      {metrics['f1_score']:.4f}")
    print(f"   ROC-AUC:       {metrics['roc_auc']:.4f}")
    
    return model, history, metrics


def _save_training_plots(history, save_path):
    """Saves training history plots."""
    fig, axes = plt.subplots(2, 2, figsize=(12, 8))
    fig.suptitle('CNN+LSTM Training History', fontsize=14, fontweight='bold')
    
    metrics_to_plot = [
        ('accuracy', 'Accuracy'),
        ('loss',     'Loss'),
        ('auc',      'AUC'),
        ('precision','Precision')
    ]
    
    for ax, (metric, title) in zip(axes.flat, metrics_to_plot):
        if metric in history.history:
            ax.plot(history.history[metric],     label='Train', color='#2196F3', linewidth=2)
            ax.plot(history.history[f'val_{metric}'], label='Val', color='#FF5722', linewidth=2)
        ax.set_title(title); ax.legend(); ax.grid(alpha=0.3)
    
    plt.tight_layout()
    plt.savefig(save_path, dpi=150, bbox_inches='tight')
    plt.close()
    print(f"✓ Training plots saved to {save_path}")


def _save_confusion_matrix(y_true, y_pred, save_path):
    """Saves confusion matrix visualization."""
    cm = confusion_matrix(y_true, y_pred)
    fig, ax = plt.subplots(figsize=(6, 5))
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues',
                xticklabels=['Normal', 'Arrhythmia'],
                yticklabels=['Normal', 'Arrhythmia'], ax=ax)
    ax.set_ylabel('True Label', fontsize=12)
    ax.set_xlabel('Predicted Label', fontsize=12)
    ax.set_title('Confusion Matrix', fontsize=13, fontweight='bold')
    plt.tight_layout()
    plt.savefig(save_path, dpi=150, bbox_inches='tight')
    plt.close()
    print(f"✓ Confusion matrix saved to {save_path}")


def _save_demo_samples(X_test, y_test, scaler):
    """Saves a few demo ECG samples for real-time streaming demo."""
    demo_path = os.path.join(DATA_DIR, 'demo_samples.pkl')
    
    # Pick some representative samples
    normal_idx = np.where(y_test == 0)[0][:10]
    arrhy_idx  = np.where(y_test == 1)[0][:10]
    
    demo = {
        'normal':     X_test[normal_idx].tolist(),
        'arrhythmia': X_test[arrhy_idx].tolist(),
        'normal_labels':     [0]*10,
        'arrhythmia_labels': [1]*10
    }
    
    with open(demo_path, 'wb') as f:
        pickle.dump(demo, f)
    print(f"✓ Demo samples saved to {demo_path}")


# ────────────────────────────────────────────────────────────
# ENTRY POINT
# ────────────────────────────────────────────────────────────

if __name__ == '__main__':
    # Set seeds for reproducibility
    np.random.seed(42)
    tf.random.set_seed(42)
    
    model, history, metrics = train_model()
