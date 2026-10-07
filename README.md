# 🚗 Driver Drowsiness Detection System Using Machine Learning

![Python](https://img.shields.io/badge/Python-3.11-blue?style=flat-square&logo=python)
![TensorFlow](https://img.shields.io/badge/TensorFlow-Keras-orange?style=flat-square&logo=tensorflow)
![OpenCV](https://img.shields.io/badge/OpenCV-5.0-green?style=flat-square&logo=opencv)
![dlib](https://img.shields.io/badge/dlib-20.0-red?style=flat-square)
![License](https://img.shields.io/badge/License-MIT-yellow?style=flat-square)
![Status](https://img.shields.io/badge/Status-Complete-brightgreen?style=flat-square)

> A real-time driver drowsiness detection system using facial landmark analysis, Eye Aspect Ratio (EAR), Mouth Aspect Ratio (MAR), and a Bidirectional LSTM neural network. Built as a Project-Based Learning (PBL) submission for the Machine Learning course at Chennai Institute of Technology.

---

## 📋 Table of Contents

- [Overview](#-overview)
- [Demo](#-demo)
- [Architecture](#-architecture)
- [Project Structure](#-project-structure)
- [Installation](#-installation)
- [Usage](#-usage)
- [How It Works](#-how-it-works)
- [Results](#-results)
- [Dataset](#-dataset)
- [Team](#-team)

---

## 🔍 Overview

Drowsy driving is responsible for thousands of road accidents every year. This project detects driver fatigue in real time using only a standard webcam — no wearable sensors required.

**Key features:**
- Real-time EAR and MAR extraction from a live webcam feed using dlib's 68-point facial landmark model
- 30-frame rolling window fed to a Bidirectional LSTM for temporal drowsiness classification
- Per-user calibration at startup so the system works across different faces without retraining
- Audible alarm (1000 Hz beep) and on-screen red banner when drowsiness is detected
- Modular 4-phase pipeline — each script is independently runnable and upgradeable

---

## 🎥 Demo

| Alert State | Drowsy State |
|---|---|
| EAR: 0.358 — Green banner | EAR: 0.229 — Red banner + Beep |
| Eyes open, normal blinking | Eyes closing, yawning detected |

```
Loading LSTM model...
  Model input shape: (None, 30, 2)
Loading dlib face detector...
All models loaded!

Calibrating to current user's face... (3 seconds)
  Baseline EAR: 0.2881

Warming up — need 30 frames before predictions...

  Alert  — confidence: 94.32%
  Alert  — confidence: 91.18%
  DROWSY DETECTED — confidence: 87.45%   ← + BEEP
```

---

## 🏗️ Architecture

```
WEBCAM INPUT
      ↓
OpenCV — captures frames at ~30fps
      ↓
dlib — detects face, finds 68 facial landmarks
      ↓
EAR + MAR calculation (Euclidean distance)
      ↓
Per-user calibration normalization
      ↓
Rolling deque buffer — stores last 30 frames
      ↓
Bidirectional LSTM model — classifies sequence
      ↓
OUTPUT:
  Alert  → Green banner, no sound
  Drowsy → Red banner + 1000 Hz beep alarm
```

**Offline Training Path:**
```
DDD Images + Personal Recordings
      ↓
dlib extracts EAR + MAR from every frame/image
      ↓
alert.csv / drowsy.csv
      ↓
30-frame sliding window sequences
      ↓
X_sequences.npy (samples × 30 × 2) + y_labels.npy
      ↓
Bidirectional LSTM training (Adam + BCE)
      ↓
drowsiness_model.h5
```

---

## 📁 Project Structure

```
drowsiness-detection/
│
├── phase1_feature_extraction.py      # Live EAR/MAR monitor with landmark overlay
├── phase2a_collect_data.py           # Webcam data recorder → CSV
├── phase2b_build_sequences.py        # CSV → 30-frame .npy sequences
├── phase3_train_lstm.py              # LSTM model training + evaluation
├── phase4_live_inference.py          # Live detection with alarm
├── kaggle_to_csv.py                  # Convert Kaggle DDD image folders → CSV
│
├── data/
│   ├── alert.csv                     # Personal alert recordings
│   ├── drowsy.csv                    # Personal drowsy recordings
│   ├── alert_kaggle.csv              # Kaggle DDD non-drowsy EAR/MAR records
│   ├── drowsy_kaggle.csv             # Kaggle DDD drowsy EAR/MAR records
│   ├── X_sequences.npy               # Training input (samples, 30, 2)
│   └── y_labels.npy                  # Training labels (0=alert, 1=drowsy)
│
├── drowsiness_model.h5               # Trained Bidirectional LSTM model
├── shape_predictor_68_face_landmarks.dat  # dlib facial landmark model
├── requirements.txt                  # Python dependencies
└── README.md
```

---

## ⚙️ Installation

### Prerequisites
- Python 3.11 (recommended — MediaPipe and dlib are stable on 3.11)
- A working webcam
- Windows / macOS / Linux

### Step 1: Clone the repository
```bash
git clone https://github.com/<your-username>/Drowsiness-Detection-System-using-Machine-Learning.git
cd Drowsiness-Detection-System-using-Machine-Learning
```

### Step 2: Create a virtual environment
```bash
python -m venv drowsy_env

# Windows:
drowsy_env\Scripts\activate

# macOS / Linux:
source drowsy_env/bin/activate
```

### Step 3: Install dependencies
```bash
pip install -r requirements.txt
```

### Step 4: Download the dlib facial landmark model
```bash
python -c "import urllib.request; print('Downloading...'); urllib.request.urlretrieve('https://github.com/italojs/facial-landmarks-recognition/raw/master/shape_predictor_68_face_landmarks.dat', 'shape_predictor_68_face_landmarks.dat'); print('Done!')"
```

This downloads the 99MB `shape_predictor_68_face_landmarks.dat` file into your project folder.

---

## 🚀 Usage

### Option A — Run the pre-trained model (fastest)

If you just want to try the live detection with the included trained model:

```bash
python phase4_live_inference.py
```

- Keep eyes open and look at the camera for the 3-second calibration
- The system starts detecting after filling a 30-frame buffer (~1 second)
- Press **q** to quit

---

### Option B — Train your own model from scratch

**Step 1: Check your webcam and EAR values**
```bash
python phase1_feature_extraction.py
```
Note your EAR value with eyes fully open — you'll use this as a reference.

**Step 2: Record alert data (5–10 minutes)**
```bash
python phase2a_collect_data.py --label 0 --output data/alert.csv --duration 600
```
Sit normally, eyes open, blink naturally.

**Step 3: Record drowsy data (5–10 minutes)**
```bash
python phase2a_collect_data.py --label 1 --output data/drowsy.csv --duration 600
```
Close eyes slowly, yawn, blink heavily — be exaggerated.

**Step 4 (Optional): Add Kaggle DDD dataset**

Download the [Driver Drowsiness Dataset (DDD)](https://www.kaggle.com/datasets/ismailnasri20/driver-drowsiness-dataset-ddd) from Kaggle, extract it to your project folder, then run:
```bash
python kaggle_to_csv.py
```

**Step 5: Build sequence dataset**
```bash
python phase2b_build_sequences.py
```

**Step 6: Train the LSTM**
```bash
python phase3_train_lstm.py
```

**Step 7: Run live inference**
```bash
python phase4_live_inference.py
```

---

## 🔬 How It Works

### Eye Aspect Ratio (EAR)

Measures how open or closed an eye is using 6 landmark points:

```
EAR = (‖p2−p6‖ + ‖p3−p5‖) / (2 × ‖p1−p4‖)

p1, p4 = horizontal eye corners
p2, p3, p5, p6 = vertical eyelid points

Alert:  EAR ≈ 0.25 – 0.35
Drowsy: EAR < 0.20
```

A single closed-eye frame could be a normal blink. The LSTM watches **30 frames (~1 second)** to distinguish a blink from microsleep.

### Mouth Aspect Ratio (MAR)

Detects yawning using 8 mouth landmark points:

```
MAR = (‖m2−m10‖ + ‖m4−m8‖) / (2 × ‖m0−m6‖)

Normal:  MAR < 0.40
Yawning: MAR > 0.60
```

### Bidirectional LSTM Model

```
Input  → (30 timesteps, 2 features: EAR + MAR)
         ↓
Bidirectional LSTM (64 units) — reads sequence forwards AND backwards
         ↓
Dropout (0.3)
         ↓
Bidirectional LSTM (32 units)
         ↓
Dropout (0.3)
         ↓
Dense (32, ReLU) + BatchNormalization
         ↓
Dropout (0.2)
         ↓
Dense (1, Sigmoid) → P(Drowsy) between 0 and 1
```

`P > 0.5` → **DROWSY** alert triggered

### Per-User Calibration

At startup the system measures the user's natural resting EAR for 3 seconds. Every frame is then normalized relative to this baseline so the model works for any face without retraining:

```python
norm_ear = (avg_ear / baseline_ear) * 0.28
norm_mar = (mar     / baseline_mar) * 0.35
```

---

## 📊 Results

| Metric | Value |
|---|---|
| **Test Accuracy** | **88.21%** |
| **Test Loss** | 0.2689 |
| **Precision (Alert)** | 0.85 |
| **Recall (Alert)** | 0.92 |
| **F1 (Alert)** | 0.89 |
| **Precision (Drowsy)** | 0.92 |
| **Recall (Drowsy)** | 0.84 |
| **F1 (Drowsy)** | 0.88 |
| **Macro F1** | **0.88** |

**Confusion Matrix (Test Set — 1,476 samples):**

|  | Predicted Alert | Predicted Drowsy |
|---|---|---|
| **Actual Alert** | TN = 676 | FP = 56 |
| **Actual Drowsy** | FN = 118 | TP = 626 |

**Training:** Stopped at epoch 13 (best weights from epoch 8). Early stopping patience = 5.

---

## 🗄️ Dataset

| Source | Description | Size |
|---|---|---|
| [Kaggle DDD](https://www.kaggle.com/datasets/ismailnasri20/driver-drowsiness-dataset-ddd) | Drowsy and Non-Drowsy face images | ~41,790 images |
| Personal recordings | Webcam sessions (alert + drowsy) | ~7,376 sequences |

Images are converted to EAR/MAR records using dlib. Sequences are built using a 30-frame sliding window. Final dataset shape: `(7376, 30, 2)`.

---

## 🔧 Requirements

```
opencv-python
dlib-bin
scipy
numpy
tensorflow
scikit-learn
pandas
```

Install all at once:
```bash
pip install -r requirements.txt
```

> **Note:** Use Python 3.11. MediaPipe and dlib have compatibility issues with Python 3.13+.

---

## ⚠️ Limitations

- Prototype only — not a certified safety device
- Performance drops with poor lighting, head rotation, sunglasses, or face occlusion
- Only two features (EAR and MAR) — no head pose or blink rate
- Training data from a small number of individuals
- Test split also serves as validation data during training (may cause slightly optimistic scores)

---

## 🔮 Future Work

- Add MediaPipe Face Landmarker, PERCLOS, blink rate, and head pose features
- CNN or Transformer-based temporal model for higher accuracy
- Night-time / infrared camera support
- Mobile app with voice alerts and fatigue session logs
- Embedded deployment on Raspberry Pi or NVIDIA Jetson
- Explainable AI (XAI) to show which features triggered the alert

---

## 👥 Team

| Name | Roll Number | Contribution |
|---|---|---|
| **B Lakshman** | 2104251040125 | Data collection, Kaggle DDD conversion, sequence building |
| **M Ahmed Aadil** | 2104251040503 | LSTM training, live inference, calibration, alarm system |

**Faculty Guide:** Dr. S. Pavithra, M.E., Ph.D. — Professor & Head, Dept. of CSE

**Institution:** Chennai Institute of Technology, Chennai
Affiliated to Anna University (Autonomous) — Academic Year 2026–27

---

## 📄 License

This project is licensed under the MIT License.

---

## 📚 References

1. Soukupová & Čech, "Real-time eye blink detection using facial landmarks," CVWW 2016.
2. Kazemi & Sullivan, "One millisecond face alignment with an ensemble of regression trees," CVPR 2014.
3. Hochreiter & Schmidhuber, "Long short-term memory," Neural Computation, 1997.
4. King, "Dlib-ml: A machine learning toolkit," JMLR 2009.
5. Kingma & Ba, "Adam: A method for stochastic optimization," ICLR 2015.
6. Ghoddoosian et al., "A realistic dataset and baseline temporal model for early drowsiness detection," CVPRW 2019.
7. "Driver Drowsiness Dataset (DDD)," Kaggle. https://www.kaggle.com/datasets/ismailnasri20/driver-drowsiness-dataset-ddd

---

*This project was built as a Project-Based Learning (PBL) submission for the Machine Learning course, Bachelor of Engineering in Computer Science and Engineering, Chennai Institute of Technology.*
