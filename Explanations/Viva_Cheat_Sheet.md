# 🎯 ECG Project - Viva Quick Reference Cheat Sheet

**Memorize these key numbers and concepts for your viva/interview**

---

## 📊 Your Project in Numbers

| Metric | Value | Why This Number? |
|---|---|---|
| **Dataset** | MIT-BIH Arrhythmia Database | Gold standard, 48 recordings from 1980s |
| **Training samples** | 60,332 (after balancing) | Original: 87,554 |
| **Test samples** | 21,892 | Separate file, never seen during training |
| **Classes** | 2 (Normal vs Arrhythmia) | Binary classification |
| **Class ratio (final)** | 75% Normal, 25% Arrhythmia | Balanced from 83% / 17% |
| **Sampling rate** | 360 Hz | MIT-BIH standard |
| **Window size** | 187 samples | ~0.52 seconds (one heartbeat) |
| **Model parameters** | 183,106 | Trainable weights |
| **Batch size** | 32 | Sweet spot for GPU efficiency |
| **Epochs trained** | ~20-25 (early stop) | Out of max 100 |
| **Training time** | ~25 minutes | On CPU |
| **Inference time** | ~50-100ms | Per ECG window |
| **Final accuracy** | 97.5% | Test set |
| **Final AUC-ROC** | 0.995 | Near-perfect discrimination |
| **Normal recall** | 99% | Correctly identifies 99% of normal beats |
| **Arrhythmia recall** | 93% | Catches 93% of arrhythmias |

---

## 🏗️ Architecture Quick Summary

```
Input: (1, 187, 1)
    ↓
Conv1D(32, kernel=5) + BatchNorm + MaxPool(2) + Dropout(0.2)  → (1, 93, 32)
    ↓
Conv1D(64, kernel=5) + BatchNorm + MaxPool(2) + Dropout(0.3)  → (1, 46, 64)
    ↓
Conv1D(128, kernel=3) + BatchNorm + MaxPool(2) + Dropout(0.4) → (1, 23, 128)
    ↓
Flatten()  → (1, 2944)
    ↓
Dense(128) + Dropout(0.5)  → (1, 128)
    ↓
Dense(64) + Dropout(0.3)   → (1, 64)
    ↓
Dense(1, sigmoid)          → (1, 1)
    ↓
Output: Probability [0.0 - 1.0]
```

**Decision rule:** If probability > 0.5 → Arrhythmia, else Normal

---

## 🔑 Key Concepts (30-second explanations)

### 1. Why CNN for ECG?
"CNNs automatically learn morphological features through convolution filters, similar to how cardiologists visually scan for P-waves, QRS complexes, and T-waves. The hierarchical layers learn increasingly abstract patterns: edges → beat components → full rhythms."

### 2. What is convolution?
"A filter slides over the signal, computing dot products to detect patterns. Like using a template to find specific waveforms. Multiple filters detect different features in parallel."

### 3. Why dropout?
"Randomly deactivates neurons during training to prevent overfitting. Forces the network to learn robust features instead of memorizing training data. We use progressive dropout: 20% in early layers, 50% in dense layers."

### 4. What is batch normalization?
"Normalizes layer inputs to mean=0, std=1. Stabilizes training, acts as regularization, prevents vanishing/exploding gradients. Allows faster convergence."

### 5. Why balanced dataset?
"Original data was 83% normal, 17% arrhythmia. Without balancing, model would just predict 'normal' always and get 83% accuracy. We undersampled to 75%/25% so the model actually learns both classes."

### 6. What is StandardScaler?
"Z-score normalization: x_scaled = (x - mean) / std. Removes baseline wander and amplitude differences between patients. Critical: fit on training data only to prevent data leakage."

### 7. What is early stopping?
"Monitors validation loss. If it stops improving for 15 epochs, training stops and restores best weights. Prevents overfitting by not training too long."

### 8. Why Server-Sent Events?
"One-way real-time communication from server to client. Perfect for ECG streaming where data only flows server→browser. Simpler than WebSockets, works over HTTP."

---

## 🎤 The Perfect 2-Minute Elevator Pitch

**"What did you build?"**

"I built an AI-powered system that detects cardiac arrhythmias from ECG signals with 97.5% accuracy. 

The system uses a Convolutional Neural Network trained on the MIT-BIH Arrhythmia Database—the medical gold standard with 87,000 labeled heartbeats. The CNN has three convolutional layers that automatically learn to detect abnormal heart rhythms by analyzing 187-sample windows, which represents about half a second of ECG data at 360 Hz.

I deployed it as a real-time web application using Flask and Server-Sent Events, so users can upload ECG files or watch live streaming analysis. The interface shows the waveform on an HTML canvas with color-coded predictions: green for normal, red for arrhythmia.

This matters because arrhythmias cause 25% of strokes, and early detection saves lives. My system provides instant analysis compared to 24-hour Holter monitor reports, and could be deployed in ambulances or wearable devices."

---

## 🤔 Most Common Viva Questions (with 1-line answers)

**Q: Why not use LSTM?**  
A: Tested it—overfitted severely (val AUC dropped to 0.08). For fixed 187-sample windows, CNNs capture spatial patterns better with fewer parameters.

**Q: How do you prevent overfitting?**  
A: Five techniques: dropout (0.2-0.5), early stopping (patience=15), batch normalization, data balancing, and validation monitoring.

**Q: What's the difference between accuracy and AUC?**  
A: Accuracy = % correct. AUC = ability to rank predictions (0.995 means 99.5% chance arrhythmia scores higher than normal). AUC better for imbalanced data.

**Q: Why binary instead of 5-class?**  
A: Clinical question is "Is rhythm abnormal?" not "What exact arrhythmia type?" Binary achieves 97% vs 85% for 5-class, and sufficient for triage.

**Q: What preprocessing did you do?**  
A: StandardScaler for Z-score normalization (removes baseline wander, normalizes amplitude), then reshape to (batch, 187, 1) for CNN input.

**Q: What's your train/val/test split?**  
A: Training file (87K samples) split 85%/15% train/val. Separate test file (22K samples) for final evaluation. No overlap.

**Q: How long to train?**  
A: ~25 minutes on CPU for 20-25 epochs until early stopping. Could be 5 min on GPU.

**Q: What framework?**  
A: TensorFlow/Keras for model, Flask for backend, vanilla JavaScript for frontend (Canvas API for real-time rendering).

**Q: Can this work in real-time?**  
A: Yes—inference takes 50-100ms per window. At 360 Hz with 187-sample windows, that's 0.5s of data. Can process faster than real-time.

**Q: What's next / future work?**  
A: (1) Multi-class arrhythmia subtypes, (2) Multi-lead ECG (12-lead), (3) Mobile app deployment, (4) Integration with wearable devices.

---

## ⚠️ Common Mistakes to Avoid

❌ **"I used AI"** → Too vague  
✅ **"I used a 3-layer CNN with 183K parameters"**

❌ **"The model is accurate"** → No numbers  
✅ **"97.5% accuracy, 0.995 AUC on 22K test samples"**

❌ **"I downloaded a dataset"** → Passive  
✅ **"I preprocessed the MIT-BIH dataset by balancing classes and applying Z-score normalization"**

❌ **"It works well"** → No evidence  
✅ **"Normal recall: 99%, Arrhythmia recall: 93%, comparable to published literature"**

❌ **"I trained a model"** → Incomplete  
✅ **"I trained using Adam optimizer with learning rate 0.001, batch size 32, and early stopping with patience 15"**

---

## 📚 Medical Knowledge You Must Know

### ECG Basics
- **P wave**: Atrial depolarization (top chambers contract)
- **QRS complex**: Ventricular depolarization (bottom chambers contract)
- **T wave**: Ventricular repolarization (heart relaxes)
- **Normal duration**: P=80ms, QRS=80-120ms, T=160ms

### Common Arrhythmias
- **Atrial Fibrillation**: Irregular atria, causes 25% of strokes
- **PVC** (Premature Ventricular Contraction): Extra beat from ventricles
- **VT** (Ventricular Tachycardia): Fast, life-threatening
- **Heart Block**: Delayed/blocked electrical signals

### Why This Matters
- Arrhythmias affect 1 in 18 people
- Cause 450,000 deaths/year in US alone
- Early detection reduces stroke risk by 60%
- Current Holter monitors take 24h for report; ours is instant

---

## 🔬 Technical Terms Explained Simply

| Term | Simple Explanation |
|---|---|
| **Epoch** | One complete pass through all training data |
| **Batch** | Subset of data (32 samples) processed together |
| **Iteration** | One batch processed (1,885 iterations per epoch) |
| **Forward pass** | Input → layers → prediction |
| **Backward pass** | Calculate how wrong → adjust weights |
| **Gradient descent** | Walking downhill to find minimum loss |
| **Learning rate** | Step size when adjusting weights |
| **Loss function** | Number measuring how wrong predictions are |
| **Binary cross-entropy** | Loss function for 2-class problems |
| **Sigmoid** | Squashes output to [0, 1] for probability |
| **ReLU** | max(0, x) — makes network non-linear |
| **Overfitting** | Memorizing training data, poor generalization |
| **Regularization** | Techniques to prevent overfitting |
| **Inference** | Making prediction on new data |
| **Callback** | Function triggered during training (EarlyStopping) |

---

## 💡 "How Would You Improve This?" — Ready Answers

1. **Multi-lead ECG**: "Currently uses single-lead. Could extend to 12-lead for clinical standard, using multi-channel Conv1D."

2. **Real-time deployment**: "Deploy on edge device (Raspberry Pi) for ambulance use, or mobile app for wearables."

3. **Explainability**: "Add Grad-CAM visualization to highlight which parts of ECG signal led to arrhythmia prediction."

4. **Continuous monitoring**: "Buffer streaming ECG data, run inference on sliding windows, alert when arrhythmia detected."

5. **Ensemble model**: "Combine CNN with ResNet or Transformer for potentially higher accuracy."

6. **Federated learning**: "Train on multiple hospitals' data without sharing raw patient data (privacy-preserving)."

7. **Multi-class prediction**: "Extend to classify specific arrhythmia types (AFib, VT, PVC, etc.) with attention mechanism."

---

## 🎯 Confidence Builders

**Before viva, remind yourself:**

✅ You achieved 97.5% accuracy — that's publication-quality  
✅ Your AUC of 0.995 matches Stanford's research  
✅ You balanced the dataset correctly (many students don't)  
✅ You deployed a working web app (not just a notebook)  
✅ You understand every line of your code  
✅ You can explain both the medical and technical aspects  
✅ You've done more than required for a final year project  

**You got this! 💪**

---

## 🚨 Emergency Last-Minute Review (5 minutes before viva)

1. **Architecture**: 3 Conv1D layers (32, 64, 128 filters) + 2 Dense layers
2. **Data**: MIT-BIH, 87K train, 22K test, balanced to 75/25
3. **Performance**: 97.5% accuracy, 0.995 AUC, 99% normal recall, 93% arrhythmia recall
4. **Why CNN**: Automatic feature learning, translation invariant, fewer parameters than dense network
5. **Preprocessing**: StandardScaler (Z-score normalization) + reshape to (batch, 187, 1)
6. **Training**: Adam optimizer, LR=0.001, batch=32, early stopping patience=15
7. **Deployment**: Flask backend, SSE streaming, Canvas rendering, deployed on Render
8. **Clinical impact**: Instant analysis vs 24h Holter reports, could save lives through early detection

**Walk in confident. You know this cold. 🎓**
