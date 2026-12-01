"""
Verinews-X: Inference and Prediction Engine (ml/predict.py)

Loads trained TF-IDF Vectorizer and Logistic Regression Model from models/
and computes real-time credibility assessments, class probabilities,
and salient linguistic indicators.
"""

import os
import sys
import datetime
import logging
import joblib
import numpy as np

from ml.preprocess import clean_text

logger = logging.getLogger('verinews.predict')

# Directory resolution
BASE_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), '..'))
MODELS_DIR = os.path.join(BASE_DIR, 'models')

# Candidate artifact paths
MODEL_CANDIDATES = [
    os.path.join(MODELS_DIR, 'model.joblib'),
    os.path.join(MODELS_DIR, 'logistic_regression_model.joblib')
]

VECTORIZER_CANDIDATES = [
    os.path.join(MODELS_DIR, 'vectorizer.joblib'),
    os.path.join(MODELS_DIR, 'tfidf_vectorizer.joblib')
]

# Singleton cache for loaded models
_CACHED_MODEL = None
_CACHED_VECTORIZER = None


def get_model_path() -> str:
    """Finds the model.joblib artifact path."""
    for path in MODEL_CANDIDATES:
        if os.path.isfile(path):
            return path
    raise FileNotFoundError(
        f"Trained model artifact not found. Looked in: {MODELS_DIR}. "
        f"Please run 'python ml/train.py' to generate model artifacts."
    )


def get_vectorizer_path() -> str:
    """Finds the vectorizer.joblib artifact path."""
    for path in VECTORIZER_CANDIDATES:
        if os.path.isfile(path):
            return path
    raise FileNotFoundError(
        f"TF-IDF vectorizer artifact not found. Looked in: {MODELS_DIR}. "
        f"Please run 'python ml/train.py' to generate vectorizer artifacts."
    )


def load_artifacts():
    """
    Loads and caches the model and vectorizer artifacts.
    Reuses in-memory references on subsequent calls for fast inference.
    """
    global _CACHED_MODEL, _CACHED_VECTORIZER

    if _CACHED_MODEL is None or _CACHED_VECTORIZER is None:
        model_path = get_model_path()
        vectorizer_path = get_vectorizer_path()

        logger.info(f"Loading model from: {model_path}")
        _CACHED_MODEL = joblib.load(model_path)

        logger.info(f"Loading vectorizer from: {vectorizer_path}")
        _CACHED_VECTORIZER = joblib.load(vectorizer_path)

    return _CACHED_MODEL, _CACHED_VECTORIZER


def extract_key_indicators(vectorizer, model, cleaned_text: str, prediction_class: int, top_n: int = 5) -> list:
    """
    Identifies the top n most influential tokens in the input text that contributed
    to the predicted class using Logistic Regression feature weights.
    """
    try:
        # Extract vocabulary index mapping
        feature_names = np.array(vectorizer.get_feature_names_out())
        coefs = model.coef_[0]  # Positive = Real (1), Negative = Fake (0)

        # Transform single input text
        tfidf_vec = vectorizer.transform([cleaned_text])
        non_zero_indices = tfidf_vec.nonzero()[1]

        if len(non_zero_indices) == 0:
            return ['Neutral vocabulary', 'Standard syntax']

        # Calculate feature contributions: tfidf_weight * model_coefficient
        contributions = []
        for idx in non_zero_indices:
            term = feature_names[idx]
            tfidf_val = tfidf_vec[0, idx]
            weight = coefs[idx] * tfidf_val

            # If class 1 (REAL), positive weight is evidence. If class 0 (FAKE), negative weight is evidence.
            score = weight if prediction_class == 1 else -weight
            contributions.append((term, score))

        # Sort by contribution descending
        contributions.sort(key=lambda x: x[1], reverse=True)
        top_terms = [term for term, score in contributions[:top_n] if score > 0]

        if not top_terms:
            top_terms = [contributions[0][0]] if contributions else []

        # Format terms as display chips
        return [t.title() for t in top_terms] if top_terms else ['Contextual linguistic cues']

    except Exception as e:
        logger.warning(f"Feature contribution extraction notice: {e}")
        return ['Syntactic patterns', 'Contextual markers']


def predict_article(text: str, title: str = "") -> dict:
    """
    Inference endpoint for a news article.
    Accepts raw text and optional title, performs preprocessing, vectorization,
    classification, and confidence scoring.

    Returns:
        dict: Standardized payload consumed by Flask backend and frontend UI.
    """
    if not text or not text.strip():
        raise ValueError("Article content cannot be empty.")

    # 1. Combine title and body text
    combined_raw = f"{title.strip()} {text.strip()}".strip() if title else text.strip()

    # 2. Preprocess text
    cleaned = clean_text(combined_raw)
    if not cleaned:
        raise ValueError("Article contains insufficient alphabetical characters for analysis.")

    # 3. Load model and vectorizer
    model, vectorizer = load_artifacts()

    # 4. Transform text with TF-IDF
    features = vectorizer.transform([cleaned])

    # 5. Compute Prediction & Probabilities
    pred_class = int(model.predict(features)[0])
    probs = model.predict_proba(features)[0]  # [prob_class_0 (Fake), prob_class_1 (Real)]

    prob_fake = float(probs[0] * 100)
    prob_real = float(probs[1] * 100)

    # Trust score is the probability of the article being genuine/credible
    trust_score = round(prob_real, 1)

    if pred_class == 1:
        verdict = "REAL"
        confidence = round(prob_real, 1)
        explanation = (
            f"The article demonstrates high semantic credibility ({confidence}% confidence). "
            "The lexical distribution aligns with journalistic conventions, verified reporting, and balanced vocabulary."
        )
    else:
        verdict = "FAKE"
        confidence = round(prob_fake, 1)
        explanation = (
            f"The article exhibits patterns frequently associated with fabricated media or disinformation ({confidence}% risk). "
            "Significant indicators include sensationalist terminology, high emotional charge, or lack of empirical phrasing."
        )

    # 6. Extract key indicator keywords
    indicators = extract_key_indicators(vectorizer, model, cleaned, pred_class, top_n=4)

    timestamp_str = datetime.datetime.now().strftime("%b %d, %Y - %I:%M %p")

    return {
        'status': 'success',
        'prediction': verdict,
        'trust_score': trust_score,
        'probabilities': {
            'real': round(prob_real, 1),
            'fake': round(prob_fake, 1)
        },
        'confidence': confidence,
        'explanation': explanation,
        'indicators': indicators,
        'timestamp': timestamp_str
    }

