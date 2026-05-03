# 🧠 Mental Health Triage API

![Python](https://img.shields.io/badge/Python-3.10-blue)
![FastAPI](https://img.shields.io/badge/FastAPI-API-green)
![scikit-learn](https://img.shields.io/badge/scikit--learn-ML-orange)
![XGBoost](https://img.shields.io/badge/XGBoost-Boosting-red)
![Docker](https://img.shields.io/badge/Docker-Container-blue)
![Status](https://img.shields.io/badge/Status-Active-brightgreen)

A production-style REST API that classifies mental health statements into 
7 categories using machine learning. Built to demonstrate end-to-end ML 
engineering — from EDA and model selection to API deployment and containerisation.

> **Author:** Soumita Chowdhury | Senior ML Engineer  
> **Portfolio project** — demonstrates production ML engineering practices

---

## Problem Statement

Mental health professionals need to quickly triage patient statements to 
prioritise care. This API accepts a free-text statement and returns:
- A predicted mental health category
- A confidence score
- Full probability distribution across all 7 categories

The full probability distribution is a deliberate design decision — in a 
clinical context, knowing a model is 45% confident on Depression and 40% 
on Suicidal is more actionable than a single label. Downstream systems can 
apply confidence thresholds and flag uncertain predictions for human review.

---

## Categories

| Category | Description |
|---|---|
| Normal | No indicators of mental health concern |
| Depression | Persistent low mood, hopelessness, emptiness |
| Anxiety | Excessive worry, restlessness, panic |
| Suicidal | Suicidal ideation or self-harm indicators |
| Bipolar | Mood episodes, mania, depression cycles |
| Stress | Situational overwhelm, pressure, burnout |
| Personality Disorder | Unstable identity, relationships, emotions |

---

## Architecture

```
Input Text
    │
    ▼
[Preprocessing]
    │  lowercase · remove URLs · remove punctuation · remove stopwords
    ▼
[TF-IDF Vectorizer]
    │  max_features=10,000 · ngram_range=(1,2) · sublinear_tf=True
    ▼
[SVC Classifier]
    │  kernel=linear · probability=True
    ▼
[Prediction + Confidence Scores]
    │  predicted category · confidence · all 7 class probabilities
```

## Dataset

- **Source:** [Mental Health Corpus — Kaggle](https://www.kaggle.com/datasets/suchintikasarkar/sentiment-for-mental-health)
- **Size:** 52,681 statements after cleaning
- **Classes:** 7 (significant imbalance — Normal 31% vs Personality Disorder 2.3%)
- **Split:** 80% train / 20% test, stratified by class

---

## Model Selection

6 models were trained and evaluated. **Macro F1 was chosen over accuracy** 
due to 13x class imbalance — accuracy would favour the majority class (Normal).

| Model | Accuracy | Macro F1 | Weighted F1 |
|---|---|---|---|
| **SVC** ✅ | **0.7667** | **0.7273** | **0.7625** |
| XGBoost | 0.7592 | 0.7187 | 0.7538 |
| LogisticRegression | 0.7584 | 0.6978 | 0.7515 |
| GradientBoosting | 0.7267 | 0.6715 | 0.7167 |
| RandomForest | 0.7062 | 0.6140 | 0.6917 |
| MultinomialNB | 0.6807 | 0.5324 | 0.6657 |

### Key findings
- SVC with linear kernel performed best — linear kernels are well-suited 
  to high-dimensional sparse TF-IDF vectors
- Stopword removal slightly reduced top model performance — first-person 
  pronouns ("I", "me", "my") carry clinical signal in mental health text
- Suicidal statements are frequently misclassified as Depression (602 cases) — 
  a known limitation documented in the confusion matrix
- Full EDA and model exploration: `notebooks/model_exploration.ipynb`

---

## Project Structure

```
mental-health-triage-api/
├── data/                          # Raw dataset (not committed)
├── notebooks/
│   └── model_exploration.ipynb    # EDA + model comparison
├── src/
│   ├── __init__.py
│   ├── preprocess.py              # Text cleaning pipeline
│   ├── train.py                   # Model training + comparison
│   └── predict.py                 # Inference functions
├── models/                        # Saved artifacts (auto-generated)
├── app.py                         # FastAPI application
├── requirements.txt               # Dependencies
├── Dockerfile                     # Container definition
└── README.md
```

## Architecture

```
Input Text
    │
    ▼
[Preprocessing]
    │  lowercase · remove URLs · remove punctuation · remove stopwords
    ▼
[TF-IDF Vectorizer]
    │  max_features=10,000 · ngram_range=(1,2) · sublinear_tf=True
    ▼
[SVC Classifier]
    │  kernel=linear · probability=True
    ▼
[Prediction + Confidence Scores]
    │  predicted category · confidence · all 7 class probabilities
```

## Quick Start

### 1. Clone the repository
```bash
git clone https://github.com/soumita20/mental-health-triage-api.git
cd mental-health-triage-api
```

### 2. Set up virtual environment
```bash
python -m venv venv
source venv/Scripts/activate  # Windows
source venv/bin/activate       # Mac/Linux
```

### 3. Install dependencies
```bash
pip install -r requirements.txt
```

### 4. Download the dataset
Download from [Kaggle](https://www.kaggle.com/datasets/suchintikasarkar/sentiment-for-mental-health) 
and place as `data/mental_health.csv`

### 5. Train the model
```bash
python src/train.py
```

### 6. Start the API
```bash
uvicorn app:app --reload
```

### 7. Test the API
Open `http://127.0.0.1:8000/docs` for interactive Swagger UI

Or via curl:
```bash
curl -X POST "http://127.0.0.1:8000/predict" \
  -H "Content-Type: application/json" \
  -d "{\"text\": \"I have been feeling completely hopeless for weeks.\"}"
```

---

## API Endpoints

| Method | Endpoint | Description |
|---|---|---|
| GET | `/` | Root — confirms API is running |
| GET | `/health` | Health check — confirms model is loaded |
| POST | `/predict` | Classify a mental health statement |

### Example Request
```json
{
  "text": "I have been feeling completely hopeless and empty for weeks now."
}
```

### Example Response
```json
{
  "prediction": "Depression",
  "confidence": 0.4138,
  "all_scores": {
    "Anxiety": 0.0576,
    "Bipolar": 0.0146,
    "Depression": 0.4138,
    "Normal": 0.2345,
    "Personality disorder": 0.0082,
    "Stress": 0.0412,
    "Suicidal": 0.2300
  }
}
```

---

## Docker

```bash
# Build image
docker build -t mental-health-triage-api .

# Run container
docker run -p 8000:8000 mental-health-triage-api
```

---

## Known Limitations & Roadmap

### Current limitations
- Suicidal vs Depression confusion — 602 suicidal statements misclassified 
  as Depression in test set
- TF-IDF does not capture semantic similarity — "sad" and "depressed" are 
  unrelated features
- Class imbalance not yet addressed (13x ratio)

### Roadmap
- [ ] Phase 2 — LSTM with learned embeddings
- [ ] Phase 3 — DistilBERT fine-tuning
- [ ] Custom stopword list preserving first-person pronouns
- [ ] SMOTE or class weights for imbalance handling
- [ ] Confidence threshold logic for high-risk categories
- [ ] Frontend interface

## ⚠️ Disclaimer

This project is a portfolio demonstration and is not intended for 
clinical use. Mental health assessment requires qualified professionals. 
If you or someone you know is in crisis, please contact a mental health 
professional or emergency services immediately.

## Author

**Soumita Chowdhury**  

[GitHub](https://github.com/soumita20) | 
[LinkedIn](https://www.linkedin.com/in/soumita-chowdhury-93934617)