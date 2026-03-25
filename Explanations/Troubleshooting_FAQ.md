# 🔧 ECG Project - Practical Troubleshooting FAQ

**Real solutions to problems you'll actually encounter**

---

## 🚀 Getting Started Issues

### "Python not found" (Windows)

**Problem:**
```
'python' is not recognized as an internal or external command
```

**Solution:**
1. Press Windows Key
2. Type "Environment Variables"
3. Edit System Environment Variables → Environment Variables
4. Under "Path", click Edit → New
5. Add: `C:\Users\YOUR_USERNAME\AppData\Local\Programs\Python\Python311\`
6. Add: `C:\Users\YOUR_USERNAME\AppData\Local\Programs\Python\Python311\Scripts\`
7. Click OK, close all terminals, open new one

---

### "Script execution disabled" (PowerShell)

**Problem:**
```
cannot be loaded because running scripts is disabled on this system
```

**Solution:**
```powershell
# Run PowerShell as Administrator
Set-ExecutionPolicy -ExecutionPolicy RemoteSigned -Scope CurrentUser
```

Or just use **Command Prompt (cmd)** instead:
```
Windows Key + R → type "cmd" → Enter
```

---

### "TensorFlow won't install" / Version conflicts

**Problem:**
```
ERROR: Could not find a version that satisfies the requirement tensorflow
```

**Cause:** Python 3.14 is too new

**Solution:**
```bash
# Use Python 3.11
py -3.11 -m venv ecg_env
ecg_env\Scripts\activate
pip install tensorflow==2.15.0
```

---

## 📊 Training Issues

### Model overfits (train 99%, val 85%)

**Symptoms:**
```
Epoch 20:
  train_acc: 0.9950
  val_acc:   0.8520  ← Gap too large!
```

**Solutions (in order of effectiveness):**

**1. Increase dropout:**
```python
# Change from:
Dropout(0.3)

# To:
Dropout(0.5)
```

**2. Reduce model size:**
```python
# Change from:
Conv1D(128, ...)

# To:
Conv1D(64, ...)
```

**3. Add data augmentation:**
```python
def augment_ecg(signal):
    # Add random noise
    noise = np.random.normal(0, 0.05, len(signal))
    return signal + noise

# During training
for signal in training_data:
    augmented = augment_ecg(signal)
```

**4. Use more data for validation:**
```python
validation_split=0.25  # Up from 0.15
```

---

### Model underfits (both train and val low ~85%)

**Symptoms:**
```
Epoch 30:
  train_acc: 0.8550
  val_acc:   0.8420
```

**Solutions:**

**1. Train longer:**
```python
epochs=100  # Up from 50
```

**2. Increase model capacity:**
```python
# More filters
Conv1D(128, ...)  # Up from 64
Dense(256, ...)   # Up from 128
```

**3. Reduce dropout:**
```python
Dropout(0.2)  # Down from 0.5
```

**4. Check data quality:**
```python
# Print sample signals
print(X_train[0])
# Should have variation, not all zeros/same values
```

---

### Loss becomes NaN

**Symptoms:**
```
Epoch 3: loss=nan
```

**Solutions:**

**Fix 1: Lower learning rate**
```python
Adam(learning_rate=0.0001)  # Down from 0.001
```

**Fix 2: Check for bad data**
```python
# Before training
X_train = np.nan_to_num(X_train, nan=0.0, posinf=1.0, neginf=-1.0)
print(f"Min: {X_train.min()}, Max: {X_train.max()}")
# Should be reasonable range like [-3, 3]
```

**Fix 3: Add gradient clipping**
```python
from tensorflow.keras.optimizers import Adam

optimizer = Adam(learning_rate=0.001, clipnorm=1.0)
model.compile(optimizer=optimizer, ...)
```

---

### Model predicts only one class

**Symptoms:**
```
All predictions: Normal (or all Arrhythmia)
Accuracy stuck at: 83% (majority class percentage)
```

**Diagnostic:**
```python
# Check predictions
y_pred = model.predict(X_test)
print(f"Unique predictions: {np.unique(y_pred > 0.5)}")
# If only [False] or only [True], model is broken
```

**Solutions:**

**1. Balance the dataset** (we already do this ✅)

**2. Check class weights:**
```python
# Add this to model.fit()
from sklearn.utils import class_weight

class_weights = class_weight.compute_class_weight(
    'balanced',
    classes=np.unique(y_train),
    y=y_train
)
class_weights_dict = {i: class_weights[i] for i in range(len(class_weights))}

model.fit(..., class_weight=class_weights_dict)
```

**3. Check activation function:**
```python
# Final layer MUST be sigmoid for binary classification
Dense(1, activation='sigmoid')  # NOT softmax!
```

**4. Verify labels exist:**
```python
print(f"Training labels: {np.bincount(y_train)}")
# Should show both classes: [50000, 15000] or similar
# NOT [65000, 0] ← This means labels are wrong
```

---

### Training is very slow (>2 hours)

**Cause:** Running on CPU

**Solutions:**

**1. Reduce batch size for memory:**
```python
batch_size=16  # Down from 32
```

**2. Use fewer samples for testing:**
```python
# Quick test with subset
X_train_small = X_train[:10000]
y_train_small = y_train[:10000]
```

**3. Reduce model size:**
```python
# Fewer filters
Conv1D(16, ...) instead of Conv1D(32, ...)
```

**4. Use Google Colab (free GPU):**
```
1. Go to colab.research.google.com
2. Upload train_model.py
3. Runtime → Change runtime type → GPU
4. Run training
5. Download models/ecg_cnn_lstm_best.h5
```

---

## 🌐 Flask App Issues

### "Port 5000 already in use"

**Problem:**
```
OSError: [Errno 48] Address already in use
```

**Solution 1: Use different port**
```bash
# Windows CMD
set PORT=5001
python app.py

# Windows PowerShell
$env:PORT=5001
python app.py

# Mac/Linux
PORT=5001 python app.py
```

**Solution 2: Kill process on port 5000**
```bash
# Windows
netstat -ano | findstr :5000
taskkill /PID <PID_NUMBER> /F

# Mac/Linux
lsof -ti:5000 | xargs kill -9
```

---

### "Model not found" when running app

**Problem:**
```
FileNotFoundError: [Errno 2] No such file or directory: 'models/ecg_cnn_lstm_best.h5'
```

**Solution:**
```bash
# Train the model first!
python ml/train_model_final.py

# Verify it exists
dir models  # Windows
ls models/  # Mac/Linux

# Should show: ecg_cnn_lstm_best.h5
```

---

### App loads but shows "Model Loading..." forever

**Problem:** Model loading failed silently

**Diagnostic:**
```python
# Add to app.py after load_model_and_scaler()
print(f"Model loaded: {model_loaded}")
print(f"Error: {model_load_error}")
```

**Common causes:**

**1. TensorFlow version mismatch**
```bash
# Model trained with TF 2.15, trying to load with TF 2.10
pip install tensorflow==2.15.0  # Match training version
```

**2. Corrupted model file**
```bash
# Delete and retrain
rm models/ecg_cnn_lstm_best.h5  # Mac/Linux
del models\ecg_cnn_lstm_best.h5  # Windows
python ml/train_model_final.py
```

---

### Predictions always show same result

**Problem:** Every ECG shows "Normal 95%" regardless of actual signal

**Diagnostic:**
```python
# In app.py predict_ecg function, add:
print(f"Input signal min/max: {signal.min()}, {signal.max()}")
print(f"After scaling: {signal_scaled.min()}, {signal_scaled.max()}")
print(f"Model output: {probability}")
```

**Common causes:**

**1. Scaler not loaded**
```python
# Check if scaler exists
if scaler is None:
    print("WARNING: Scaler not loaded!")
```

**2. Wrong preprocessing**
```python
# Should be:
signal = scaler.transform(signal.reshape(1, -1))
signal = signal.reshape(1, 187, 1)

# NOT:
signal = signal.reshape(1, 187, 1)  # Missing scaler!
```

---

### Canvas shows blank/black screen

**Problem:** ECG waveform doesn't render

**Diagnostic (open browser console F12):**
```javascript
console.log("Canvas element:", document.getElementById('rt-ecg-canvas'));
console.log("Renderer buffer:", renderer.buffer.length);
```

**Solutions:**

**1. Canvas ID mismatch**
```javascript
// In index.html, check:
<canvas id="rt-ecg-canvas"></canvas>  // Must match

// In JavaScript:
const renderer = new ECGRenderer('rt-ecg-canvas');  // Must match
```

**2. No data in buffer**
```javascript
// Test manually
renderer.addPoints([0.1, 0.2, 0.5, 0.8, 1.0, 0.6, 0.3]);
// Should see a line appear
```

**3. Canvas size not set**
```javascript
// In ECGRenderer constructor, add:
this.resize();
```

---

## 🚀 Deployment Issues (Render)

### Build fails with "No module named 'tensorflow'"

**Problem:**
```
ModuleNotFoundError: No module named 'tensorflow'
```

**Solution:**
```
# Check requirements.txt includes:
tensorflow==2.15.0
# or
tensorflow-cpu==2.15.0  # Lighter, recommended for free tier
```

---

### Build succeeds but app crashes on startup

**Problem:** Memory limit exceeded (512MB on free tier)

**Solution 1: Use CPU TensorFlow**
```
# requirements.txt
tensorflow-cpu==2.15.0  # 60% less memory than GPU version
```

**Solution 2: Reduce model size**
```python
# In train_model_final.py, use smaller model:
Conv1D(16, ...)  # Down from 32
Conv1D(32, ...)  # Down from 64
Conv1D(64, ...)  # Down from 128
```

**Solution 3: Clear memory after training**
```python
# At end of train_model_final.py:
import gc
del X_train, X_test, history
gc.collect()
```

---

### "Application error" on Render URL

**Diagnostic:**
```
1. Go to Render dashboard
2. Click your service
3. Click "Logs" tab
4. Look for error message
```

**Common errors:**

**1. Port binding error**
```python
# app.py must use Render's PORT
port = int(os.environ.get('PORT', 5000))
app.run(host='0.0.0.0', port=port)
```

**2. Gunicorn not installed**
```
# requirements.txt must include:
gunicorn>=21.2.0
```

**3. Start command wrong**
```
# In Render dashboard, Start Command should be:
gunicorn app:app --config gunicorn.conf.py

# NOT:
python app.py  # This won't work in production
```

---

### Model loads but predictions timeout

**Problem:** Free tier CPU is slow

**Solutions:**

**1. Increase timeout**
```python
# gunicorn.conf.py
timeout = 120  # 2 minutes instead of 30s
```

**2. Reduce inference batch size**
```python
# Don't batch predictions on free tier
prediction = model.predict(signal, batch_size=1)
```

**3. Cache frequent predictions**
```python
from functools import lru_cache

@lru_cache(maxsize=100)
def predict_ecg_cached(signal_tuple):
    signal = np.array(signal_tuple)
    return predict_ecg(signal)
```

---

## 📱 Browser/Frontend Issues

### "Failed to fetch" errors

**Problem:**
```
TypeError: Failed to fetch
```

**Solution 1: Check Flask is running**
```bash
# Terminal should show:
 * Running on http://0.0.0.0:5000
```

**Solution 2: Check URL in JavaScript**
```javascript
// Should be:
fetch('/demo_ecg?type=normal')  // Relative URL

// NOT:
fetch('http://localhost:5000/demo_ecg')  // Breaks in production
```

**Solution 3: Enable CORS**
```python
from flask_cors import CORS
CORS(app)
```

---

### Streaming stops after a few seconds

**Problem:** EventSource disconnects

**Diagnostic (browser console):**
```javascript
eventSource.onerror = (error) => {
    console.error('EventSource error:', error);
};
```

**Solutions:**

**1. Server timeout too short**
```python
# gunicorn.conf.py
timeout = 300  # 5 minutes for streaming
```

**2. Browser cache issue**
```javascript
// Add timestamp to prevent caching
const eventSource = new EventSource(`/stream?t=${Date.now()}`);
```

**3. Connection limits**
```
Max connections in browser: 6 per domain
Close previous streams before starting new one:

if (eventSource) eventSource.close();
eventSource = new EventSource('/stream');
```

---

## 💾 Data Issues

### "File not found: mitbih_train.csv"

**This is OK!** The script generates synthetic data automatically.

**To use real data:**
```
1. Download from: https://www.kaggle.com/datasets/shayanfazeli/heartbeat
2. Extract: mitbih_train.csv and mitbih_test.csv
3. Place in: ecg_classifier/data/
4. Retrain: python ml/train_model_final.py
```

---

### Uploaded CSV gives errors

**Problem:**
```
ValueError: could not convert string to float
```

**Cause:** CSV has headers or wrong format

**Solution:**
```python
# CSV should be:
# NO HEADER ROW
# 187 numbers per line, comma-separated

Example:
0.123,0.145,0.167,...(187 values total)
0.089,0.102,0.134,...(187 values total)
```

**Quick fix:**
```python
# In upload() function, add:
df = pd.read_csv(file, header=0)  # Skip first row if header exists
```

---

## 🐛 General Debugging Tips

### Print everything
```python
print(f"Shape: {X_train.shape}")
print(f"Range: {X_train.min()} to {X_train.max()}")
print(f"Labels: {np.unique(y_train, return_counts=True)}")
print(f"Model output: {prediction}")
```

### Use Python debugger
```python
import pdb

def predict_ecg(signal):
    pdb.set_trace()  # Execution pauses here
    # Type 'n' to step forward
    # Type 'p variable_name' to print variable
    # Type 'c' to continue
    ...
```

### Check TensorFlow version
```python
import tensorflow as tf
print(f"TensorFlow version: {tf.__version__}")
# Should be 2.15.x or 2.14.x
```

### Verify file paths
```python
import os
print(f"Current dir: {os.getcwd()}")
print(f"Models exist: {os.path.exists('models/ecg_cnn_lstm_best.h5')}")
```

---

## 🆘 Emergency Fixes

### "Everything is broken, start over?"

**Quick reset:**
```bash
# 1. Delete virtual environment
rm -rf ecg_env  # Mac/Linux
rmdir /s ecg_env  # Windows

# 2. Delete models
rm -rf models  # Mac/Linux
rmdir /s models  # Windows

# 3. Fresh install
python -m venv ecg_env
source ecg_env/bin/activate  # Mac/Linux
ecg_env\Scripts\activate  # Windows

pip install -r requirements.txt

# 4. Retrain
python ml/train_model_final.py

# 5. Run app
python app.py
```

---

### "I have a demo/viva in 30 minutes and it's not working!"

**Emergency checklist:**

```bash
✅ 1. Is Python installed? python --version
✅ 2. Is venv activated? (Should see (ecg_env) in terminal)
✅ 3. Dependencies installed? pip list | grep tensorflow
✅ 4. Model trained? ls models/ecg_cnn_lstm_best.h5
✅ 5. Flask running? python app.py (no errors?)
✅ 6. Open in browser? http://localhost:5000
✅ 7. Click "Normal ECG" → Does it work?
```

**If step fails, fix that step and continue.**

**Nuclear option (demo/viva in 5 minutes):**
```
1. Open index.html directly in browser (File → Open)
2. Remove all fetch() calls
3. Add fake demo data:
   const demoData = {
     prediction: {label: 'Normal', confidence: 0.95},
     signal: [0.1, 0.2, ...]  // 187 fake values
   };
4. Call updatePrediction(demoData.prediction) on button click
5. At least the UI works for demonstration!
```

---

## 📞 Getting Help

**If you're stuck:**

1. **Read the error message** — it usually tells you exactly what's wrong
2. **Google the error** — add "tensorflow" or "flask" to search
3. **Check GitHub Issues** — someone likely had same problem
4. **Ask on Stack Overflow** — provide error message + code snippet
5. **Use AI** (Claude/ChatGPT) — paste error + context

**Good question format:**
```
Problem: Model training gives loss=nan at epoch 3
What I tried: Reduced learning rate to 0.0001, still happens
Code: [paste relevant snippet]
Error: [paste full error message]
Environment: Python 3.11, TensorFlow 2.15, Windows 11
```

---

## ✅ Pre-Viva Test Checklist

Run through this 5 minutes before your viva:

```
□ Model trained and saved (check models/ folder)
□ Flask app starts without errors
□ Can load http://localhost:5000
□ "Normal ECG" button works
□ "Arrhythmia ECG" button works
□ "START STREAM" shows live waveform
□ Can upload a CSV file (make test file if needed)
□ Know your accuracy: 97.5%
□ Know your AUC: 0.995
□ Can explain what CNN does in 30 seconds
□ Can explain overfitting prevention in 30 seconds
□ Confident explaining architecture diagram
```

**If all checked → You're ready! 🎉**

---

Remember: Every expert was once a beginner who kept debugging. You've got this! 💪
