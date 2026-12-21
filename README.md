# Fintech Customer Complaint Triage

An end-to-end, production-structured NLP system that automatically classifies incoming banking and fintech customer complaints into resolution departments using the **CFPB Consumer Complaint Database**.

## Problem Statement

Financial institutions process high volumes of customer complaints daily. Manual triage delays resolution and increases regulatory risk. This project implements a multi-class NLP pipeline that routes each complaint narrative into one of **6 core fintech/banking categories**:

1. `Checking or savings account`
2. `Credit card`
3. `Credit reporting`
4. `Debt collection`
5. `Money transfer/virtual currency`
6. `Mortgage`

## Architecture & Hybrid Workflow

To train deep learning and transformer models without requiring a local GPU, this project uses a **Hybrid Local (CPU) + Google Colab (Free T4 GPU)** workflow built on the **TensorFlow / Keras** stack (`TF_USE_LEGACY_KERAS=1` with `tf-keras` for Hugging Face compatibility):

| Tier | Model | Environment | Key Details |
| :--- | :--- | :--- | :--- |
| **Tier 1 (Baseline)** | TF-IDF + Logistic Regression | Local CPU | Scikit-learn, `ngram_range=(1, 2)`, `class_weight="balanced"` |
| **Tier 2 (Deep Learning)** | Bidirectional LSTM (BiLSTM) | Google Colab (T4 GPU) | `tf-keras`, `EarlyStopping`, balanced class weights |
| **Tier 3 (Production)** | DistilBERT (`distilbert-base-uncased`) | Google Colab (T4 GPU) | `TFAutoModelForSequenceClassification`, `EarlyStopping` |

## Benchmark Results (Test Set: 2,036 Complaints)

| Tier | Model | Accuracy | Macro F1 | Weighted F1 | Avg Latency (ms) | P95 Latency (ms) |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: |
| **Tier 1 (Baseline)** | TF-IDF + Logistic Regression | **0.8448** | **0.8195** | **0.8472** | **0.95** | **1.42** |
| **Tier 2 (Deep Learning)** | BiLSTM (`tf-keras`) | 0.7770 | 0.7302 | 0.7790 | 41.57 | 60.72 |
| **Tier 3 (Production)** | DistilBERT (`distilbert-base-uncased`) | 0.8350 | 0.7945 | 0.8339 | 169.70 | 440.34 |

> **Key Takeaway:** On 9,501 imbalanced training complaints (where `Credit reporting` represents 3.1%), `TF-IDF + Logistic Regression` with `class_weight="balanced"` achieves the highest Macro F1 (`0.8195`) at sub-millisecond latency (`0.95 ms`), while `DistilBERT` provides strong contextual classification (`0.8350` accuracy, `0.7945` Macro F1) and serves as the deployed Transformer endpoint.

![Model Comparison](reports/model_comparison.png)
![Confusion Matrices](reports/confusion_matrices.png)

## Project Structure

```text
fintech-complaint-triage/
├── api/
│   ├── main.py               # FastAPI inference service (/health, /predict)
│   └── requirements.txt      # Lean backend dependencies for Docker/HF Spaces
├── data/
│   ├── raw/                  # Raw CFPB dataset (gitignored)
│   └── processed/            # Stratified train/val/test splits & colab_data.zip (gitignored)
├── models/
│   ├── bilstm/               # Exported BiLSTM artifacts (gitignored)
│   ├── distilbert/           # Exported DistilBERT artifacts (gitignored)
│   ├── label_encoder.pkl     # 6-class LabelEncoder
│   ├── tfidf_vectorizer.pkl  # Fitted TF-IDF vectorizer
│   └── baseline_logreg.pkl   # Trained Logistic Regression baseline
├── notebooks/
│   ├── train_bilstm_colab.ipynb
│   └── train_distilbert_colab.ipynb
├── reports/
│   ├── baseline_metrics.json
│   ├── bilstm_metrics.json
│   ├── distilbert_metrics.json
│   ├── model_comparison.csv
│   ├── model_comparison.png
│   └── confusion_matrices.png
├── src/
│   ├── data_prep.py          # CFPB cleaning, 6-class mapping & stratified split
│   ├── train_baseline.py     # Tier 1 TF-IDF + Logistic Regression
│   └── evaluate.py           # Unified comparison CSV & charts
├── ui/
│   ├── app.py                # Streamlit single & batch triage dashboard
│   └── requirements.txt      # Lean UI dependencies for Streamlit Community Cloud
├── .dockerignore
├── .gitignore
├── Dockerfile                # Port 7860 container for Hugging Face Spaces
├── README.md
└── requirements.txt          # Full local development dependencies
```

## Local Quickstart

### 1. Environment Setup

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
pip install -r requirements.txt
```

### 2. Data Preparation & Local Training

Place the CFPB CSV (with `Consumer complaint narrative`) at `data/raw/complaints.csv`, then run:

```powershell
python src/data_prep.py
python src/train_baseline.py
```

Upload `data/processed/colab_data.zip` to Google Drive (`MyDrive/fintech-complaint-triage/colab_data.zip`), run `notebooks/train_bilstm_colab.ipynb` and `notebooks/train_distilbert_colab.ipynb` on a Colab **T4 GPU**, extract the exported model `.zip` files into `models/bilstm/` and `models/distilbert/`, and place the metric JSONs in `reports/`, then run:

```powershell
python src/evaluate.py
```

### 3. Run the FastAPI Backend + Streamlit UI Locally

Terminal 1 (FastAPI):
```powershell
uvicorn api.main:app --host 0.0.0.0 --port 8000
```

Terminal 2 (Streamlit):
```powershell
streamlit run ui/app.py
```

- Swagger API Docs: `http://localhost:8000/docs`
- Streamlit Dashboard: `http://localhost:8501`

---

## Free-Tier Cloud Deployment

### Part 1: Deploy FastAPI Backend on Hugging Face Spaces (Docker SDK — 16 GB RAM Free)

1. Push your fine-tuned DistilBERT model to Hugging Face Hub using the final cell in `notebooks/train_distilbert_colab.ipynb` (`PUSH_TO_HUB = True`, e.g., `your-username/fintech-complaint-distilbert`).
2. Create a new Space on [huggingface.co/spaces](https://huggingface.co/spaces):
   - **SDK:** `Docker` (Blank template)
   - **Hardware:** `CPU basic` (16 GB RAM, free)
3. Push this repository to the Space (or connect via GitHub/HF Git remote). The root `Dockerfile` automatically builds `api/main.py` on port `7860`.
4. In the Space's **Settings -> Variables and secrets**, add:
   - **Variable:** `HF_MODEL_ID` = `your-username/fintech-complaint-distilbert`
   *(If your model repo is private, also add a **Secret** `HF_TOKEN`.)*
5. Once the Space status turns **Running**, verify `https://<your-space-name>.hf.space/health`.

### Part 2: Deploy Streamlit Dashboard on Streamlit Community Cloud

1. Push your repo to GitHub.
2. Go to [share.streamlit.io](https://share.streamlit.io/) and click **New app**:
   - **Repository:** `<your-github-username>/fintech-complaint-triage`
   - **Branch:** `main`
   - **Main file path:** `ui/app.py`
3. In **Advanced settings -> Secrets**, add:
   ```toml
   API_URL = "https://<your-space-name>.hf.space"
   ```
   *(And optionally point **Packages** / requirements to `ui/requirements.txt` for fast builds, or keep root `requirements.txt`.)*
4. Click **Deploy** — your live complaint triage dashboard will connect directly to your Hugging Face Spaces FastAPI backend.
