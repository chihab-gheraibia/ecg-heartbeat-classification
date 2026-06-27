# 🫀 ECG Heartbeat Classification — Full ML Pipeline with SHAP Explainability

![Python](https://img.shields.io/badge/Python-3.10+-blue?logo=python)
![Scikit-learn](https://img.shields.io/badge/Scikit--learn-1.3+-orange?logo=scikit-learn)
![XGBoost](https://img.shields.io/badge/XGBoost-2.0+-red)
![SHAP](https://img.shields.io/badge/SHAP-Explainability-purple)
![License](https://img.shields.io/badge/License-MIT-green)

> Binary and multi-class classification of ECG heartbeat signals with full explainability — the model autonomously learned to focus on the **P-wave**, **QRS complex**, and **T-wave** without ever being told what they are.

---

## 📌 Project Overview

This project builds a complete machine learning pipeline for cardiac arrhythmia detection using the [ECG Heartbeat Categorization Dataset](https://www.kaggle.com/datasets/shayanfazeli/heartbeat). It covers two classification tasks and goes beyond accuracy metrics by explaining *why* the model makes each prediction using SHAP values.

### Tasks
| Task | Dataset | Classes | Best Score |
|------|---------|---------|------------|
| **Multi-class arrhythmia** | MIT-BIH | Normal, Supraventricular, Ventricular, Fusion, Unknown | Macro F1: **0.74** |
| **Binary heart disease** | PTB Diagnostic | Normal vs Abnormal | ROC-AUC: **0.9938** |

---

## 🗂️ Repository Structure

```
ecg-heartbeat-classification/
│
├── notebooks/
│   └── ecg_heartbeat_classification.ipynb   # Full pipeline notebook
│
├── src/
│   ├── features.py      # Feature extraction from raw ECG signals
│   ├── models.py        # Model training and evaluation
│   └── explain.py       # SHAP explainability utilities
│
├── results/
│   ├── figures/         # All plots: EDA, confusion matrices, SHAP
│   └── models/          # Saved model files (.pkl)
│
├── requirements.txt
├── .gitignore
└── README.md
```

---

## 🔬 Pipeline

```
Raw ECG Signal (187 timesteps)
        │
        ▼
1. EDA ─────────── Class distribution, signal visualization,
                   mean waveform per class
        │
        ▼
2. Feature Extraction ── 17 features per signal
                         ├── Time domain: mean, std, skewness,
                         │   kurtosis, RMS, IQR, percentiles
                         └── Frequency domain: FFT mean, std,
                             max, energy + peak features
        │
        ▼
3. Modeling ────────── Random Forest + XGBoost
                       Class imbalance → sample weights
                       Stratified train/test split
        │
        ▼
4. Evaluation ──────── Macro F1, ROC-AUC, confusion matrices
        │
        ▼
5. SHAP Explainability ─ Feature-level importance (17 features)
                          Timestep-level importance (187 timesteps)
                          Medical interpretation
```

---

## 📊 Results

### MIT-BIH — Multi-class Arrhythmia Classification

| Model | Accuracy | Macro F1 |
|-------|----------|----------|
| Random Forest | 0.93 | **0.74** |
| XGBoost | 0.83 | 0.61 |

> Random Forest achieves 99.1% recall on Normal beats. The main challenge is minority classes (Fusion: 641 samples vs Normal: 72,471).

### PTB — Binary Heart Disease Detection

| Model | Accuracy | ROC-AUC |
|-------|----------|---------|
| RF on extracted features | 0.87 | 0.9297 |
| **RF on raw signal** | **0.97** | **0.9938** |

---

## 🧠 SHAP Findings — What the Model Learned

The most significant finding of this project is that the model, trained purely on raw ECG timesteps, **autonomously identified the three most clinically important regions of an ECG** without any domain knowledge encoded:

| SHAP Peak | Timestep | ECG Region | Clinical Significance |
|-----------|----------|------------|-----------------------|
| 🥇 Highest | ~5 | **P-wave** | Atrial depolarization — first indicator of rhythm abnormalities |
| 🥈 Second | ~30 | **QRS complex** | Ventricular contraction — most diagnostically critical waveform |
| 🥉 Third | ~110–120 | **T-wave** | Ventricular repolarization — ST-elevation/depression signals |

This aligns precisely with standard cardiology practice, where clinicians examine these exact three regions to diagnose arrhythmias and cardiac disease.

### SHAP Visualizations

**ECG Timestep Importance (PTB)**
> The model focuses most heavily on the early QRS spike, then the T-wave region — exactly where normal and abnormal signals diverge.

**Feature Importance (MIT-BIH)**
> Kurtosis and skewness dominate — the *shape* of the heartbeat spike matters more than its amplitude.

---

## 📦 Dataset

- **Source:** [Kaggle — ECG Heartbeat Categorization](https://www.kaggle.com/datasets/shayanfazeli/heartbeat)
- **MIT-BIH:** 109,446 samples · 5 classes · preprocessed from PhysioNet MIT-BIH Arrhythmia Database
- **PTB:** 14,552 samples · 2 classes · from PTB Diagnostic ECG Database
- Each sample: 187 ECG timesteps (one complete heartbeat segment, resampled at 125Hz)

---

## 🚀 Getting Started

### 1. Clone the repo
```bash
git clone https://github.com/chihab-gheraibia/ecg-heartbeat-classification.git
cd ecg-heartbeat-classification
```

### 2. Install dependencies
```bash
pip install -r requirements.txt
```

### 3. Download the dataset
```bash
pip install kaggle
kaggle datasets download -d shayanfazeli/heartbeat
unzip heartbeat.zip -d data/
```

### 4. Run the notebook
Open `notebooks/ecg_heartbeat_classification.ipynb` in Jupyter or Google Colab.

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/chihab-gheraibia/ecg-heartbeat-classification/blob/main/notebooks/ecg_heartbeat_classification.ipynb)

---

## 🛠️ Tech Stack

| Library | Purpose |
|---------|---------|
| `numpy`, `pandas` | Data handling |
| `scipy` | Signal processing, FFT, statistical features |
| `scikit-learn` | Random Forest, preprocessing, evaluation |
| `xgboost` | Gradient boosting classifier |
| `shap` | Model explainability |
| `matplotlib`, `seaborn` | Visualization |

---

## 📈 Future Work

- [ ] 1D CNN on raw signal (expected to push ROC-AUC > 0.999)
- [ ] LSTM / Transformer for temporal patterns
- [ ] Real-time inference API with FastAPI
- [ ] Grad-CAM visualization for deep learning models
- [ ] Cross-dataset generalization (train MIT-BIH → test PTB)

---

## 👤 Author

**Chihab Gheraibia**
- GitHub: [@chihab-gheraibia](https://github.com/chihab-gheraibia)

---

## 📄 License

This project is licensed under the MIT License.
