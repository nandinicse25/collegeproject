"""
Verinews-X: NLP Text Preprocessing Module (ml/preprocess.py)

Provides text cleaning, normalization, and sanitation functions for
both training and inference pipelines.
"""

import re


def clean_text(text: str) -> str:
    """
    Cleans raw news text by:
    - Converting to lowercase
    - Stripping URLs and hyperlinks
    - Removing HTML tags
    - Filtering out digits and non-alphabetic characters
    - Collapsing multiple whitespace into single spaces
    """
    if not isinstance(text, str):
        return ""

    # Convert to lowercase
    text = text.lower()

    # Remove URLs
    text = re.sub(r'https?://\S+|www\.\S+', '', text)

    # Remove HTML markup
    text = re.sub(r'<.*?>', '', text)

    # Remove non-alphabetical characters
    text = re.sub(r'[^a-zA-Z\s]', ' ', text)

    # Normalize whitespace
    text = re.sub(r'\s+', ' ', text).strip()

    return text

