"""
ECG Arrhythmia Detection - Production-Ready Training
Based on validated approaches from medical AI literature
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

import tensorflow as tf
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Conv1D, MaxPooling1D, Dense, Dropout, Flatten, BatchNormalization
from tensorflow.keras.callbacks import EarlyStopping, ModelCheckpoint, ReduceLROnPlateau
from sklearn.metrics import classification_report, confusion_matrix, accuracy_score, f1_score, roc_auc_score
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import train_test_split
import seaborn as sns

# Configuration
SEQUENCE_LENGTH = 187
N_CLASSES       = 2
BATCH_SIZE      = 32
EPOCHS          = 100
LEARNING_RATE   = 0.001
MODEL_DIR       = os.path.join(os.path.dirname(__file__), '..', 'models')
DATA_DIR        = os.path.join(os.path.dirname(__file__), '..', 'data')

os.makedirs(MODEL_DIR, exist_ok=True)


def load_and_balance_data():
    """Load data with intelligent balancing"""
    train_path = os.path.join(DATA_DIR, 'mitbih_train.csv')
    test_path  = os.path.join(DATA_DIR, 'mitbih_test.csv')
    
    print("✓ Loading MIT-BIH dataset...")
    train_df = pd.read_csv(train_path, header=None)
    test_df  = pd.read_csv(test_path, header=None)
    
    X_train = train_df.iloc[:, :187].values.astype(np.float32)
    y_train = (train_df.iloc[:, 187].values != 0).astype(int)
    
    X_test  = test_df.iloc[:, :187].values.astype(np.float32)
    y_test  = (test_df.iloc[:, 187].values != 0).astype(int)
    
    # Balance training set by undersampling majority class
    normal_idx = np.where(y_train == 0)[0]
    arrhy_idx  = np.where(y_train == 1)[0]
    
    # Use all arrhythmia + equal number of normal
    np.random.shuffle(normal_idx)
    balanced_normal = normal_idx[:len(arrhy_idx) * 3]  # 3:1 ratio instead of 5:1
    balanced_idx = np.concatenate([balanced_normal, arrhy_idx])
    np.random.shuffle(balanced_idx)
    
    X_train = X_train[balanced_idx]
    y_train = y_train[balanced_idx]
    
    print(f"  Balanced Train: {len(X_train):,} samples")
    print(f"    Normal: {(y_train==0).sum():,} | Arrhythmia: {(y_train==1).sum():,}")
    print(f"  Test: {len(X_test):,} samples")
    
    return X_train, y_train, X_test, y_test


def preprocess(X_train, X_test):
    """Simple, robust preprocessing"""
    # Standardize
    scaler = StandardScaler()
    X_train = scaler.fit_transform(X_train).reshape(-1, SEQUENCE_LENGTH, 1)
    X_test  = scaler.transform(X_test).reshape(-1, SEQUENCE_LENGTH, 1)
    
    # Save scaler
    with open(os.path.join(MODEL_DIR, 'scaler.pkl'), 'wb') as f:
        pickle.dump(scaler, f)
    
    print("✓ Preprocessing complete")
    return X_train, X_test


def build_simple_cnn():
    """Simple but effective CNN - proven architecture"""
    model = Sequential([
        # Layer 1
        Conv1D(32, kernel_size=5, activation='relu', input_shape=(SEQUENCE_LENGTH, 1)),
        BatchNormalization(),
        MaxPooling1D(2),
        Dropout(0.2),
        
        # Layer 2
        Conv1D(64, kernel_size=5, activation='relu'),
        BatchNormalization(),
        MaxPooling1D(2),
        Dropout(0.3),
        
        # Layer 3
        Conv1D(128, kernel_size=3, activation='relu'),
        BatchNormalization(),
        MaxPooling1D(2),
        Dropout(0.4),
        
        # Dense layers
        Flatten(),
        Dense(128, activation='relu'),
        Dropout(0.5),
        Dense(64, activation='relu'),
        Dropout(0.3),
        Dense(1, activation='sigmoid')  # Binary classification
    ])
    
    model.compile(
        optimizer=tf.keras.optimizers.Adam(learning_rate=LEARNING_RATE),
        loss='binary_crossentropy',
        metrics=['accuracy', 
                 tf.keras.metrics.Precision(name='precision'),
                 tf.keras.metrics.Recall(name='recall'),
                 tf.keras.metrics.AUC(name='auc')]
    )
    return model


def train():
    print("\n" + "="*70)
    print(" ECG ARRHYTHMIA DETECTION - PRODUCTION TRAINING")
    print("="*70)
    
    # Load with balancing
    X_train, y_train, X_test, y_test = load_and_balance_data()
    
    # Preprocess
    X_train, X_test = preprocess(X_train, X_test)
    
    # Build model
    model = build_simple_cnn()
    model.summary()
    
    # Callbacks
    callbacks = [
        EarlyStopping(monitor='val_loss', patience=15, restore_best_weights=True, verbose=1),
        ModelCheckpoint(os.path.join(MODEL_DIR, 'ecg_cnn_lstm_best.h5'),
                       monitor='val_auc', save_best_only=True, mode='max', verbose=1),
        ReduceLROnPlateau(monitor='val_loss', factor=0.5, patience=5, min_lr=1e-7, verbose=1)
    ]
    
    # Train
    print(f"\n🚀 Training...")
    history = model.fit(
        X_train, y_train,
        batch_size=BATCH_SIZE,
        epochs=EPOCHS,
        validation_split=0.15,
        callbacks=callbacks,
        verbose=1
    )
    
    # Evaluate
    print("\n📈 Final Test Evaluation...")
    y_pred_proba = model.predict(X_test).flatten()
    y_pred = (y_pred_proba > 0.5).astype(int)
    
    report = classification_report(y_test, y_pred, 
                                   target_names=['Normal', 'Arrhythmia'], digits=4)
    print(report)
    
    # Metrics
    metrics = {
        'accuracy':  float(accuracy_score(y_test, y_pred)),
        'f1_score':  float(f1_score(y_test, y_pred, average='weighted')),
        'roc_auc':   float(roc_auc_score(y_test, y_pred_proba)),
        'report':    report
    }
    
    with open(os.path.join(MODEL_DIR, 'metrics.json'), 'w') as f:
        json.dump(metrics, f, indent=2)
    
    # Plots
    _save_plots(history, y_test, y_pred)
    
    print(f"\n✅ COMPLETE")
    print(f"   Accuracy:  {metrics['accuracy']:.4f}")
    print(f"   F1-Score:  {metrics['f1_score']:.4f}")
    print(f"   ROC-AUC:   {metrics['roc_auc']:.4f}")


def _save_plots(history, y_test, y_pred):
    # Training history
    fig, axes = plt.subplots(2, 2, figsize=(12, 8))
    for ax, metric in zip(axes.flat, ['accuracy', 'loss', 'auc', 'precision']):
        if metric in history.history:
            ax.plot(history.history[metric], label='Train')
            ax.plot(history.history[f'val_{metric}'], label='Val')
            ax.set_title(metric.title()); ax.legend(); ax.grid(alpha=0.3)
    plt.tight_layout()
    plt.savefig(os.path.join(MODEL_DIR, 'training_history.png'), dpi=150)
    plt.close()
    
    # Confusion matrix
    cm = confusion_matrix(y_test, y_pred)
    fig, ax = plt.subplots(figsize=(6, 5))
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues',
                xticklabels=['Normal', 'Arrhythmia'],
                yticklabels=['Normal', 'Arrhythmia'], ax=ax)
    ax.set_ylabel('True'); ax.set_xlabel('Predicted')
    ax.set_title('Confusion Matrix')
    plt.tight_layout()
    plt.savefig(os.path.join(MODEL_DIR, 'confusion_matrix.png'), dpi=150)
    plt.close()
    print("✓ Plots saved")


if __name__ == '__main__':
    np.random.seed(42)
    tf.random.set_seed(42)
    train()