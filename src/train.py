import os
import joblib
import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.svm import SVC
from sklearn.naive_bayes import MultinomialNB
from xgboost import XGBClassifier
from sklearn.metrics import classification_report, accuracy_score
from sklearn.preprocessing import LabelEncoder

# ── Model registry ──────────────────────────────────────────────────────────
MODELS = {
    "LogisticRegression": LogisticRegression(max_iter=1000, random_state=42),
    "RandomForest":       RandomForestClassifier(n_estimators=100, random_state=42),
    "SVC":                SVC(kernel="linear", probability=True, random_state=42),
    "MultinomialNB":      MultinomialNB(),
    "GradientBoosting":   GradientBoostingClassifier(n_estimators=100, random_state=42),
    "XGBoost":            XGBClassifier(eval_metric="mlogloss",
                                        random_state=42),
}


def vectorize(X_train, X_test):
    """
    Convert raw text to TF-IDF feature matrix.
    Fit on train only — transform both train and test.
    """
    vectorizer = TfidfVectorizer(
        max_features=10000,   # top 10k terms by TF-IDF score
        ngram_range=(1, 2),   # unigrams + bigrams
        sublinear_tf=True     # apply log normalization to term frequencies
    )
    X_train_vec = vectorizer.fit_transform(X_train)
    X_test_vec  = vectorizer.transform(X_test)
    return X_train_vec, X_test_vec, vectorizer


def encode_labels(y_train, y_test):
    """
    Encode string class labels to integers.
    Required for XGBoost.
    """
    le = LabelEncoder()
    y_train_enc = le.fit_transform(y_train)
    y_test_enc  = le.transform(y_test)
    return y_train_enc, y_test_enc, le


def train_and_compare(X_train, X_test, y_train, y_test):
    """
    Train all models, evaluate on test set, return results dataframe
    and the best model.
    """
    X_train_vec, X_test_vec, vectorizer = vectorize(X_train, X_test)
    y_train_enc, y_test_enc, le         = encode_labels(y_train, y_test)

    results = []
    trained_models = {}

    for name, model in MODELS.items():
        print(f"\nTraining {name}...")
        model.fit(X_train_vec, y_train_enc)
        y_pred = model.predict(X_test_vec)

        acc    = accuracy_score(y_test_enc, y_pred)
        report = classification_report(
                     y_test_enc, y_pred,
                     target_names=le.classes_,
                     output_dict=True
                 )

        results.append({
            "Model":        name,
            "Accuracy":     round(acc, 4),
            "Macro F1":     round(report["macro avg"]["f1-score"], 4),
            "Weighted F1":  round(report["weighted avg"]["f1-score"], 4),
        })

        trained_models[name] = model
        print(f"  Accuracy: {acc:.4f} | Macro F1: {report['macro avg']['f1-score']:.4f}")

    results_df = pd.DataFrame(results).sort_values("Macro F1", ascending=False)
    print("\n── Model Comparison ─────────────────────────────────────────")
    print(results_df.to_string(index=False))

    # Identify best model by Macro F1
    best_name  = results_df.iloc[0]["Model"]
    best_model = trained_models[best_name]
    print(f"\n✅ Best model: {best_name}")

    return best_model, best_name, vectorizer, le, results_df


def save_artifacts(model, vectorizer, le, model_name, models_dir="models"):
    """
    Save best model, vectorizer, and label encoder.
    models_dir can be overridden when calling from a subdirectory.
    """
    os.makedirs(models_dir, exist_ok=True)
    joblib.dump(model,      os.path.join(models_dir, "best_model.pkl"))
    joblib.dump(vectorizer, os.path.join(models_dir, "tfidf_vectorizer.pkl"))
    joblib.dump(le,         os.path.join(models_dir, "label_encoder.pkl"))
    print(f"\n💾 Saved: {model_name} → {models_dir}/")
    
def load_results(results_df):
    """
    Display model comparison results in a clean format.
    """
    return results_df.sort_values("Macro F1", ascending=False)


def get_detailed_report(model, X_test_vec, y_test_enc, le):
    """
    Return full classification report and predictions for best model.
    """
    y_pred = model.predict(X_test_vec)
    report = classification_report(
                 y_test_enc,
                 y_pred,
                 target_names=le.classes_
             )
    return y_pred, report


if __name__ == "__main__":
    import sys
    import os
    print(os.path.dirname(os.path.abspath(__file__)))
    sys.path.append(os.path.dirname(os.path.abspath(__file__)))
    from preprocess import load_and_clean, split_data

    df                                    = load_and_clean("data/mental_health.csv")
    X_train, X_test, y_train, y_test      = split_data(df)
    best_model, best_name, vectorizer, le, results_df = train_and_compare(
                                                X_train, X_test, y_train, y_test
                                            )
    save_artifacts(best_model, vectorizer, le, best_name)