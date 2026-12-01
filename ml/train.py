"""
Verinews-X: AI-Powered Fake News Detection and Verification System
Machine Learning Training Module (ml/train.py)

This module handles:
1. Dataset verification and loading from dataset/
2. Text preprocessing and normalization
3. Feature extraction using Scikit-learn TF-IDF Vectorizer
4. Supervised classification using Logistic Regression
5. Stratified train/test splitting and evaluation (accuracy, classification report, confusion matrix)
6. Model and vectorizer serialization to models/ for backend serving
"""

import os
import sys
import re
import argparse
import logging
import json
from datetime import datetime

import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
import joblib

# Setup logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s [%(levelname)s] %(message)s',
    datefmt='%Y-%m-%d %H:%M:%S'
)
logger = logging.getLogger('verinews.train')

# Base paths
BASE_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), '..'))
DATASET_DIR = os.path.join(BASE_DIR, 'dataset')
MODELS_DIR = os.path.join(BASE_DIR, 'models')

# Artifact filenames expected by the system
MODEL_PATH = os.path.join(MODELS_DIR, 'model.joblib')
VECTORIZER_PATH = os.path.join(MODELS_DIR, 'vectorizer.joblib')
LEGACY_MODEL_PATH = os.path.join(MODELS_DIR, 'logistic_regression_model.joblib')
LEGACY_VECTORIZER_PATH = os.path.join(MODELS_DIR, 'tfidf_vectorizer.joblib')
METADATA_PATH = os.path.join(MODELS_DIR, 'model_metadata.json')


def clean_text(text: str) -> str:
    """
    Cleans raw news text by removing URLs, punctuation, and extraneous whitespace,
    and converting to lowercase for consistent TF-IDF tokenization.
    """
    if not isinstance(text, str):
        return ""
    
    # Convert to lowercase
    text = text.lower()
    
    # Remove web URLs
    text = re.sub(r'https?://\S+|www\.\S+', '', text)
    
    # Remove HTML tags if present
    text = re.sub(r'<.*?>', '', text)
    
    # Remove special characters, digits and excessive punctuation
    text = re.sub(r'[^a-zA-Z\s]', ' ', text)
    
    # Standardize whitespace
    text = re.sub(r'\s+', ' ', text).strip()
    
    return text


def find_dataset(custom_path: str = None) -> str:
    """
    Locates an available labelled dataset file.
    Checks custom path, followed by default candidates in dataset/.
    Raises FileNotFoundError if no dataset exists.
    """
    if custom_path and os.path.isfile(custom_path):
        return os.path.abspath(custom_path)

    # Standard candidate file names in dataset directory
    candidates = [
        os.path.join(DATASET_DIR, 'news_data.csv'),
        os.path.join(DATASET_DIR, 'news.csv'),
        os.path.join(DATASET_DIR, 'train.csv'),
        os.path.join(DATASET_DIR, 'fake_or_real_news.csv')
    ]

    for candidate in candidates:
        if os.path.isfile(candidate):
            return candidate

    # Also check if True.csv and Fake.csv (ISOT dataset format) exist in dataset/
    true_csv = os.path.join(DATASET_DIR, 'True.csv')
    fake_csv = os.path.join(DATASET_DIR, 'Fake.csv')
    if os.path.isfile(true_csv) and os.path.isfile(fake_csv):
        return f"{true_csv};{fake_csv}"

    # No dataset found
    available_files = os.listdir(DATASET_DIR) if os.path.exists(DATASET_DIR) else []
    error_msg = (
        f"\n[ERROR] No labelled news dataset found in: {DATASET_DIR}\n"
        f"Available files in directory: {available_files if available_files else 'None (folder is empty)'}\n\n"
        f"To train the Verinews-X machine learning model, please place a labelled CSV dataset into:\n"
        f"  {os.path.join(DATASET_DIR, 'news_data.csv')}\n\n"
        f"Expected CSV format:\n"
        f"  - text or content column: news article body\n"
        f"  - title column (optional): news headline\n"
        f"  - label column: 1 / REAL (for verified real news) or 0 / FAKE (for fabricated news)\n"
    )
    raise FileNotFoundError(error_msg)


def load_dataset(dataset_spec: str) -> pd.DataFrame:
    """
    Loads and standardizes the news dataset into a unified DataFrame
    with 'text' and 'label' (0 for FAKE, 1 for REAL) columns.
    """
    logger.info(f"Loading dataset from: {dataset_spec}")

    # Handle separate True.csv and Fake.csv format
    if ';' in dataset_spec:
        true_file, fake_file = dataset_spec.split(';')
        df_true = pd.read_csv(true_file)
        df_fake = pd.read_csv(fake_file)

        df_true['label'] = 1  # REAL
        df_fake['label'] = 0  # FAKE

        df = pd.concat([df_true, df_fake], ignore_index=True)
    else:
        df = pd.read_csv(dataset_spec)

    logger.info(f"Raw dataset shape: {df.shape}")
    logger.info(f"Available columns: {list(df.columns)}")

    # Standardize column names
    col_mapping = {col.lower().strip(): col for col in df.columns}

    # Identify text column
    text_col = None
    for candidate in ['text', 'content', 'article', 'body', 'news']:
        if candidate in col_mapping:
            text_col = col_mapping[candidate]
            break

    # Identify title column (if present)
    title_col = None
    for candidate in ['title', 'headline', 'header']:
        if candidate in col_mapping:
            title_col = col_mapping[candidate]
            break

    # Identify label column
    label_col = None
    for candidate in ['label', 'target', 'class', 'status']:
        if candidate in col_mapping:
            label_col = col_mapping[candidate]
            break

    if not text_col and not title_col:
        raise ValueError(
            f"Unable to find news text/title column. Columns found: {list(df.columns)}. "
            f"Expected at least 'text' or 'title'."
        )

    if not label_col:
        raise ValueError(
            f"Unable to find label/target column. Columns found: {list(df.columns)}. "
            f"Expected a column named 'label', 'target', or 'class'."
        )

    # Combine title and text if both exist for maximum semantic context
    if title_col and text_col:
        df['combined_text'] = df[title_col].fillna('') + " " + df[text_col].fillna('')
    elif text_col:
        df['combined_text'] = df[text_col].fillna('')
    else:
        df['combined_text'] = df[title_col].fillna('')

    # Clean missing values
    df = df.dropna(subset=[label_col])
    df = df[df['combined_text'].str.strip() != '']

    # Standardize labels to binary integers: 0 = FAKE, 1 = REAL
    def parse_label(val):
        if pd.isna(val):
            return None
        val_str = str(val).strip().upper()
        if val_str in ['1', 'REAL', 'TRUE', 'CREDIBLE', 'GENUINE', 'VERIFIED']:
            return 1
        elif val_str in ['0', 'FAKE', 'FALSE', 'MISLEADING', 'UNVERIFIED', 'HOAX']:
            return 0
        else:
            try:
                numeric_val = int(float(val_str))
                return 1 if numeric_val == 1 else 0
            except ValueError:
                return None

    df['standardized_label'] = df[label_col].apply(parse_label)
    df = df.dropna(subset=['standardized_label'])
    df['standardized_label'] = df['standardized_label'].astype(int)

    real_count = (df['standardized_label'] == 1).sum()
    fake_count = (df['standardized_label'] == 0).sum()

    logger.info(f"Processed valid samples: {len(df)}")
    logger.info(f"Class distribution: REAL = {real_count} ({real_count / len(df) * 100:.1f}%), "
                f"FAKE = {fake_count} ({fake_count / len(df) * 100:.1f}%)")

    if real_count < 5 or fake_count < 5:
        raise ValueError(
            f"Dataset does not contain enough representation for both classes. "
            f"Found: REAL={real_count}, FAKE={fake_count}."
        )

    return df[['combined_text', 'standardized_label']].rename(
        columns={'combined_text': 'text', 'standardized_label': 'label'}
    )


def train_model(dataset_path: str = None, test_size: float = 0.2, random_state: int = 42):
    """
    Executes end-to-end model training:
    - Loads verified labelled data
    - Performs NLP text cleaning
    - Transforms text using Scikit-learn TF-IDF Vectorizer
    - Fits Logistic Regression classifier
    - Calculates genuine, uncompromised test metrics
    - Serializes model and vectorizer artifacts to models/
    """
    print("\n" + "=" * 70)
    print("  VERINEWS-X: MACHINE LEARNING MODEL TRAINING PIPELINE")
    print("=" * 70 + "\n")

    # Step 1: Locate and verify dataset existence
    resolved_path = find_dataset(dataset_path)
    logger.info(f"Using dataset: {resolved_path}")

    # Step 2: Load and validate dataset
    df = load_dataset(resolved_path)

    # Step 3: Text Preprocessing
    logger.info("Applying NLP text cleaning to dataset...")
    df['cleaned_text'] = df['text'].apply(clean_text)
    df = df[df['cleaned_text'].str.strip() != '']

    X = df['cleaned_text']
    y = df['label']

    # Step 4: Stratified Train / Test Split
    logger.info(f"Splitting dataset: {int((1 - test_size) * 100)}% Train, {int(test_size * 100)}% Test")
    X_train, X_test, y_train, y_test = train_test_split(
        X, y,
        test_size=test_size,
        random_state=random_state,
        stratify=y
    )

    logger.info(f"Training samples: {len(X_train)}, Testing samples: {len(X_test)}")

    # Step 5: TF-IDF Text Vectorization
    logger.info("Fitting TF-IDF Vectorizer (ngram_range=(1,2), max_features=10000, sublinear_tf=True)...")
    vectorizer = TfidfVectorizer(
        max_features=10000,
        stop_words='english',
        ngram_range=(1, 2),
        sublinear_tf=True
    )
    X_train_tfidf = vectorizer.fit_transform(X_train)
    X_test_tfidf = vectorizer.transform(X_test)

    logger.info(f"Vocabulary size: {len(vectorizer.vocabulary_)} features")

    # Step 6: Logistic Regression Classification
    logger.info("Training Logistic Regression classifier (C=1.0, max_iter=1000, solver='lbfgs')...")
    model = LogisticRegression(
        C=1.0,
        max_iter=1000,
        random_state=random_state,
        solver='lbfgs'
    )
    model.fit(X_train_tfidf, y_train)

    # Step 7: Model Evaluation (Genuine calculated metrics)
    logger.info("Evaluating model performance on unseen test split...")
    y_pred = model.predict(X_test_tfidf)

    accuracy = accuracy_score(y_test, y_pred)
    report = classification_report(y_test, y_pred, target_names=['FAKE', 'REAL'], digits=4)
    conf_matrix = confusion_matrix(y_test, y_pred)

    print("\n" + "-" * 70)
    print("  MODEL EVALUATION RESULTS (TEST DATASET)")
    print("-" * 70)
    print(f"  Test Accuracy: {accuracy * 100:.2f}%\n")
    print("  Classification Report:")
    print(report)
    print("  Confusion Matrix:")
    print(f"    [[TN (Fake correct)={conf_matrix[0][0]}, FP (Fake as Real)={conf_matrix[0][1]}],")
    print(f"     [FN (Real as Fake)={conf_matrix[1][0]}, TP (Real correct)={conf_matrix[1][1]}]]")
    print("-" * 70 + "\n")

    # Step 8: Save Model Artifacts
    os.makedirs(MODELS_DIR, exist_ok=True)

    logger.info(f"Saving trained model to: {MODEL_PATH}")
    joblib.dump(model, MODEL_PATH)

    logger.info(f"Saving TF-IDF vectorizer to: {VECTORIZER_PATH}")
    joblib.dump(vectorizer, VECTORIZER_PATH)

    # Duplicate under explicit names for compatibility across modules
    joblib.dump(model, LEGACY_MODEL_PATH)
    joblib.dump(vectorizer, LEGACY_VECTORIZER_PATH)

    # Save metadata summary
    metadata = {
        'trained_at': datetime.now().isoformat(),
        'dataset_source': os.path.basename(resolved_path),
        'total_samples': len(df),
        'train_samples': len(X_train),
        'test_samples': len(X_test),
        'accuracy': round(float(accuracy), 4),
        'model_type': 'LogisticRegression',
        'vectorizer_type': 'TfidfVectorizer',
        'vocabulary_size': len(vectorizer.vocabulary_),
        'classes': {'0': 'FAKE', '1': 'REAL'}
    }
    with open(METADATA_PATH, 'w', encoding='utf-8') as f:
        json.dump(metadata, f, indent=4)

    logger.info(f"Saved model metadata to: {METADATA_PATH}")

    print("=" * 70)
    print("  TRAINING COMPLETE! ARTIFACTS READY FOR FLASK BACKEND")
    print(f"  Model File:      {MODEL_PATH}")
    print(f"  Vectorizer File: {VECTORIZER_PATH}")
    print(f"  Metadata:        {METADATA_PATH}")
    print("=" * 70 + "\n")

    return model, vectorizer, accuracy


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description="Train Verinews-X Fake News Classification Model")
    parser.add_argument(
        '--dataset',
        type=str,
        default=None,
        help="Path to custom CSV dataset. Defaults to searching dataset/ directory."
    )
    parser.add_argument(
        '--test-size',
        type=float,
        default=0.2,
        help="Proportion of dataset to reserve for test evaluation (default: 0.2)."
    )
    args = parser.parse_args()

    try:
        train_model(dataset_path=args.dataset, test_size=args.test_size)
    except FileNotFoundError as fnf_err:
        print(fnf_err)
        sys.exit(1)
    except Exception as err:
        logger.error(f"Training failed: {err}", exc_info=True)
        sys.exit(1)

