import re
import string
import pandas as pd
from sklearn.model_selection import train_test_split
from nltk.corpus import stopwords
import nltk

nltk.download('stopwords', quiet=True)

STOPWORDS = set(stopwords.words('english'))

def clean_text(text: str) -> str:
    """
    Clean raw text input:
    - Lowercase
    - Remove URLs
    - Remove punctuation
    - Remove stopwords
    - Remove extra whitespace
    """
    if not isinstance(text, str):
        return ""
    text = text.lower()
    text = re.sub(r"http\S+|www\S+", "", text)      # remove URLs
    text = re.sub(r"[%s]" % re.escape(string.punctuation), " ", text)  # remove punctuation
    tokens = text.split()
    tokens = [t for t in tokens if t not in STOPWORDS]  # remove stopwords
    text = " ".join(tokens)
    text = re.sub(r"\s+", " ", text).strip()         # remove extra whitespace
    return text


def load_and_clean(filepath: str):
    """
    Load CSV, clean text column, return cleaned dataframe.
    Expects columns: 'statement' and 'status'
    """
    df = pd.read_csv(filepath)

    # Show basic info
    print(f"Dataset shape: {df.shape}")
    print(f"Columns: {df.columns.tolist()}")
    print(f"\nClass distribution:\n{df['status'].value_counts()}")
    print(f"\nMissing values:\n{df.isnull().sum()}")

    # Drop nulls
    df = df.dropna(subset=['statement', 'status'])

    # Clean text
    df['cleaned'] = df['statement'].apply(clean_text)

    return df


def split_data(df, test_size=0.2, random_state=42):
    """
    Split into train and test sets.
    Returns X_train, X_test, y_train, y_test
    """
    X = df['cleaned']
    y = df['status']

    X_train, X_test, y_train, y_test = train_test_split(
        X, y,
        test_size=test_size,
        random_state=random_state,
        stratify=y        # ensures class balance is preserved in both splits
    )

    print(f"\nTrain size: {len(X_train)} | Test size: {len(X_test)}")
    return X_train, X_test, y_train, y_test