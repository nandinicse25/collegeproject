"""
Verinews-X: Unit tests for ML module (tests/test_model.py)
"""

import os
import pytest
from ml.preprocess import clean_text
from ml.predict import predict_article, load_artifacts


def test_clean_text_removes_urls_and_punctuation():
    raw = "Breaking! Check https://example.com for 100% cure & secrets <br> now!"
    cleaned = clean_text(raw)
    assert "https" not in cleaned
    assert "example" not in cleaned
    assert "%" not in cleaned
    assert "<br>" not in cleaned
    assert "cure" in cleaned
    assert "secrets" in cleaned


def test_model_artifacts_load():
    model, vectorizer = load_artifacts()
    assert model is not None
    assert vectorizer is not None
    assert hasattr(model, 'predict')
    assert hasattr(vectorizer, 'transform')


def test_prediction_output_schema():
    sample_text = (
        "Reuters reports that European central bankers have scheduled a policy review "
        "following updated inflation figures published by standard statistical agencies."
    )
    result = predict_article(text=sample_text, title="European Central Bank Review")

    assert result['status'] == 'success'
    assert result['prediction'] in ['REAL', 'FAKE']
    assert 0.0 <= result['trust_score'] <= 100.0
    assert 'real' in result['probabilities']
    assert 'fake' in result['probabilities']
    assert isinstance(result['indicators'], list)
    assert len(result['indicators']) > 0


def test_empty_text_raises_value_error():
    with pytest.raises(ValueError):
        predict_article(text="")

