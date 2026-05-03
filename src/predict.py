import joblib
import numpy as np


def load_artifacts():
    """
    Load saved model, vectorizer, and label encoder from models/ directory.
    Called once when the API starts up — not on every request.
    """
    model      = joblib.load("models/best_model.pkl")
    vectorizer = joblib.load("models/tfidf_vectorizer.pkl")
    le         = joblib.load("models/label_encoder.pkl")
    return model, vectorizer, le


def predict_category(text: str, model, vectorizer, le) -> dict:
    """
    Given raw input text, return predicted mental health category
    and confidence scores for all classes.

    Returns:
        {
            "prediction": "Depression",
            "confidence": 0.87,
            "all_scores": {
                "Normal": 0.05,
                "Depression": 0.87,
                "Anxiety": 0.04,
                ...
            }
        }
    """
    if not text or not text.strip():
        raise ValueError("Input text cannot be empty.")

    # Vectorize input — use transform only, never fit
    text_vec = vectorizer.transform([text])

    # Get predicted class index
    pred_index = model.predict(text_vec)[0]

    # Get predicted class label
    prediction = le.inverse_transform([pred_index])[0]

    # Get confidence scores if model supports probability estimates
    if hasattr(model, "predict_proba"):
        proba        = model.predict_proba(text_vec)[0]
        confidence   = round(float(np.max(proba)), 4)
        all_scores   = {
            label: round(float(score), 4)
            for label, score in zip(le.classes_, proba)
        }
    else:
        # SVC with probability=False fallback
        confidence = None
        all_scores = {}

    return {
        "prediction": prediction,
        "confidence": confidence,
        "all_scores": all_scores
    }