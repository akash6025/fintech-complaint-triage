# Fintech Customer Complaint Triage

An end-to-end, production-structured NLP project that automatically classifies incoming banking and fintech customer complaints into resolution departments using the **CFPB Consumer Complaint Database**.

## Problem Statement

Financial institutions process high volumes of customer complaints daily. Manual triage delays resolution and increases regulatory risk. This project implements a multi-class NLP classification pipeline that routes each complaint narrative into one of **6 core fintech/banking categories**:

1. Credit reporting
2. Debt collection
3. Credit card
4. Checking or savings account
5. Mortgage
6. Money transfer/virtual currency

## Architecture & Hybrid Workflow

To train deep learning and transformer models without requiring a local GPU, this project uses a **Hybrid Local (CPU) + Google Colab (Free T4 GPU)** workflow built strictly on the **TensorFlow / Keras** stack (`TF_USE_LEGACY_KERAS=1` with `tf-keras` for Hugging Face compatibility):

| Tier | Model | Environment | Key Details |
| :--- | :--- | :--- | :--- |
| **Tier 1 (Baseline)** | TF-IDF + Logistic Regression | Local CPU | Scikit-learn, `class_weight="balanced"` |
| **Tier 2 (Deep Learning)** | Bidirectional LSTM (BiLSTM) | Google Colab (T4 GPU) | TensorFlow/Keras, `EarlyStopping`, class weights |
| **Tier 3 (Production)** | DistilBERT (`distilbert-base-uncased`) | Google Colab (T4 GPU) | `TFAutoModelForSequenceClassification` |

## Project Structure

```text
fintech-complaint-triage/
├── api/                  # FastAPI backend service
├── data/
│   ├── raw/              # Raw CFPB dataset (gitignored)
│   └── processed/        # Stratified train/val/test splits (gitignored)
├── models/
│   ├── bilstm/           # Exported BiLSTM artifacts (gitignored)
│   └── distilbert/       # Exported DistilBERT artifacts (gitignored)
├── notebooks/            # Google Colab T4 GPU training notebooks
├── reports/              # Metrics JSONs, model_comparison.csv, and charts
├── src/                  # Data preparation, baseline training, and evaluation scripts
├── ui/                   # Streamlit triage dashboard
├── .gitignore
├── requirements.txt
└── README.md
```

## Setup

### 1. Create and Activate a Virtual Environment

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
```

### 2. Install Dependencies

```powershell
python -m pip install --upgrade pip
pip install -r requirements.txt
```

### 3. Legacy Keras Compatibility Note

For TensorFlow 2.16+ compatibility with Hugging Face `TFAutoModelForSequenceClassification`, set the following environment variable before importing `tensorflow` or `transformers` (configured automatically inside project scripts and notebooks):

```python
import os
os.environ["TF_USE_LEGACY_KERAS"] = "1"
```

## Roadmap

- **Phase 1:** Repository structure, `.gitignore`, `requirements.txt`, and `README.md`
- **Phase 2:** CFPB data cleaning, category mapping, and stratified 30k split (`src/data_prep.py`)
- **Phase 3:** Tier 1 TF-IDF + Logistic Regression baseline (`src/train_baseline.py`)
- **Phase 4:** Tier 2 BiLSTM training on Google Colab T4 GPU (`notebooks/train_bilstm_colab.ipynb`)
- **Phase 5:** Tier 3 DistilBERT fine-tuning on Google Colab T4 GPU (`notebooks/train_distilbert_colab.ipynb`)
- **Phase 6:** Unified model evaluation and comparison chart (`src/evaluate.py`)
- **Phase 7:** FastAPI serving layer (`api/main.py`)
- **Phase 8:** Streamlit triage dashboard (`ui/app.py`)
- **Phase 9:** Dockerization for Hugging Face Spaces & Streamlit Community Cloud deployment

## Deployment Targets (Free Tier)

- **Backend API:** FastAPI + Uvicorn in Docker on **Hugging Face Spaces** (Docker SDK, port `7860`)
- **Frontend UI:** **Streamlit Community Cloud**
