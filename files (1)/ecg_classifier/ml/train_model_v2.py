"""
ECG Arrhythmia Detection - IMPROVED CNN + LSTM Training
Fix for overfitting issue with better regularization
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
from tensorflow.keras.layers import (
    Conv1D, MaxPooling1D, LSTM, Dense, Dropout,
    BatchNormalization, GlobalAveragePooling1D
)
from tensorflow.keras.callbacks import EarlyStopping, ModelCheckpoint, ReduceLROnPlateau
from tensorflow.keras.utils import to_categorical
from tensorflow.keras.regularizers import l2
from sklearn.utils import class_weight
from sklearn.metrics import classification_report, confusion_matrix, accuracy_score, f1_score, roc_auc_score
from sklearn.preprocessing import StandardScaler
import seaborn as sns

# Configuration
SEQUENCE_LENGTH = 187
SAMPLING_RATE   = 360
N_CLASSES       = 2
BATCH_SIZE      = 64        # Reduced from 128
EPOCHS          = 50        # Increased
LEARNING_RATE   = 0.0005    # Reduced
MODEL_DIR       = os.path.join(os.path.dirname(__file__), '..', 'models')
DATA_DIR        = os.path.join(os.path.dirname(__file__), '..', 'data')

os.makedirs(MODEL_DIR, exist_ok=True)
os.makedirs(DATA_DIR, exist_ok=True)


def load_data():
    """Load MIT-BIH data"""
    train_path = os.path.join(DATA_DIR, 'mitbih_train.csv')
    test_path  = os.path.join(DATA_DIR, 'mitbih_test.csv')
    
    print("✓ Loading MIT-BIH dataset...")
    train_df = pd.read_csv(train_path, header=None)
    test_df  = pd.read_csv(test_path,  header=None)
    
    X_train = train_df.iloc[:, :187].values.astype(np.float32)
    y_train = (train_df.iloc[:, 187].values != 0).astype(int)
    
    X_test  = test_df.iloc[:, :187].values.astype(np.float32)
    y_test  = (test_df.iloc[:, 187].values != 0).astype(int)
    
    print(f"  Train: {len(X_train):,} | Test: {len(X_test):,}")
    print(f"  Normal: {(y_train==0).sum():,} | Arrhythmia: {(y_train==1).sum():,}")
    
    return X_train, y_train, X_test, y_test


def preprocess_ecg(X_train, X_test):
    """Improved preprocessing with robust normalization"""
    scaler = StandardScaler()
    
    # Fit on training data only
    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled  = scaler.transform(X_test)
    
    # Reshape for CNN
    X_train_scaled = X_train_scaled.reshape(-1, SEQUENCE_LENGTH, 1)
    X_test_scaled  = X_test_scaled.reshape(-1, SEQUENCE_LENGTH, 1)
    
    # Save scaler
    scaler_path = os.path.join(MODEL_DIR, 'scaler.pkl')
    with open(scaler_path, 'wb') as f:
        pickle.dump(scaler, f)
    
    print(f"✓ Preprocessing complete")
    return X_train_scaled, X_test_scaled, scaler


def build_improved_model(sequence_length=187, n_classes=2):
    """
    Improved architecture with:
    - L2 regularization
    - More aggressive dropout
    - Global pooling instead of flatten
    """
    model = Sequential([
        # Block 1
        Conv1D(64, kernel_size=5, activation='relu', padding='same',
               kernel_regularizer=l2(0.001), input_shape=(sequence_length, 1)),
        BatchNormalization(),
        MaxPooling1D(2),
        Dropout(0.3),
        
        # Block 2
        Conv1D(128, kernel_size=5, activation='relu', padding='same',
               kernel_regularizer=l2(0.001)),
        BatchNormalization(),
        MaxPooling1D(2),
        Dropout(0.4),
        
        # Block 3
        Conv1D(256, kernel_size=3, activation='relu', padding='same',
               kernel_regularizer=l2(0.001)),
        BatchNormalization(),
        GlobalAveragePooling1D(),  # Better than MaxPooling for generalization
        Dropout(0.5),
        
        # Dense layers
        Dense(128, activation='relu', kernel_regularizer=l2(0.001)),
        Dropout(0.5),
        Dense(64, activation='relu', kernel_regularizer=l2(0.001)),
        Dropout(0.4),
        Dense(n_classes, activation='softmax')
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


def train_model():
    print("\n" + "="*60)
    print(" ECG ARRHYTHMIA - IMPROVED TRAINING")
    print("="*60)
    
    # Load
    X_train, y_train, X_test, y_test = load_data()
    
    # Preprocess
    X_train_p, X_test_p, scaler = preprocess_ecg(X_train, X_test)
    
    # One-hot encode
    y_train_cat = to_categorical(y_train, num_classes=N_CLASSES)
    y_test_cat  = to_categorical(y_test,  num_classes=N_CLASSES)
    
    # Class weights
    cw = class_weight.compute_class_weight('balanced', classes=np.unique(y_train), y=y_train)
    class_weights = {i: cw[i] for i in range(len(cw))}
    print(f"⚖ Class Weights: {class_weights}")
    
    # Build model
    model = build_improved_model(SEQUENCE_LENGTH, N_CLASSES)
    model.summary()
    
    # Callbacks
    model_path = os.path.join(MODEL_DIR, 'ecg_cnn_lstm_best.h5')
    callbacks = [
        EarlyStopping(
            monitor='val_loss', patience=12, restore_best_weights=True, verbose=1
        ),
        ModelCheckpoint(
            filepath=model_path, monitor='val_loss',
            save_best_only=True, mode='min', verbose=1
        ),
        ReduceLROnPlateau(
            monitor='val_loss', factor=0.5, patience=5, min_lr=1e-7, verbose=1
        )
    ]
    
    # Train
    print(f"\n🚀 Training for up to {EPOCHS} epochs...")
    history = model.fit(
        X_train_p, y_train_cat,
        batch_size=BATCH_SIZE,
        epochs=EPOCHS,
        validation_split=0.2,  # Increased validation split
        callbacks=callbacks,
        class_weight=class_weights,
        verbose=1
    )
    
    # Evaluate
    print("\n📈 Final Evaluation...")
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
    
    with open(os.path.join(MODEL_DIR, 'metrics.json'), 'w') as f:
        json.dump(metrics, f, indent=2)
    
    # Plots
    _save_training_plots(history, os.path.join(MODEL_DIR, 'training_history.png'))
    _save_confusion_matrix(y_test, y_pred, os.path.join(MODEL_DIR, 'confusion_matrix.png'))
    
    print(f"\n✅ TRAINING COMPLETE")
    print(f"   Accuracy:  {metrics['accuracy']:.4f}")
    print(f"   F1-Score:  {metrics['f1_score']:.4f}")
    print(f"   ROC-AUC:   {metrics['roc_auc']:.4f}")
    
    return model, history, metrics


def _save_training_plots(history, save_path):
    fig, axes = plt.subplots(2, 2, figsize=(12, 8))
    fig.suptitle('Training History', fontsize=14, fontweight='bold')
    
    metrics_plot = [('accuracy', 'Accuracy'), ('loss', 'Loss'),
                    ('auc', 'AUC'), ('precision', 'Precision')]
    
    for ax, (metric, title) in zip(axes.flat, metrics_plot):
        if metric in history.history:
            ax.plot(history.history[metric], label='Train', linewidth=2)
            ax.plot(history.history[f'val_{metric}'], label='Val', linewidth=2)
        ax.set_title(title); ax.legend(); ax.grid(alpha=0.3)
    
    plt.tight_layout()
    plt.savefig(save_path, dpi=150, bbox_inches='tight')
    plt.close()


def _save_confusion_matrix(y_true, y_pred, save_path):
    cm = confusion_matrix(y_true, y_pred)
    fig, ax = plt.subplots(figsize=(6, 5))
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues',
                xticklabels=['Normal', 'Arrhythmia'],
                yticklabels=['Normal', 'Arrhythmia'], ax=ax)
    ax.set_ylabel('True'); ax.set_xlabel('Predicted')
    ax.set_title('Confusion Matrix', fontweight='bold')
    plt.tight_layout()
    plt.savefig(save_path, dpi=150)
    plt.close()


if __name__ == '__main__':
    np.random.seed(42)
    tf.random.set_seed(42)
    train_model()