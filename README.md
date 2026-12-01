# Verinews-X: AI-Powered Fake News Detection and Verification System

Verinews-X is an academic mini-project designed to detect, classify, and verify news article credibility using Natural Language Processing (NLP) and Machine Learning (ML).

---

## 🚀 Key Features

* **Real-time Linguistic Analysis**: Uses TF-IDF (Term Frequency-Inverse Document Frequency) unigram and bigram tokenization with sublinear scaling.
* **Calibrated Machine Learning Classifier**: Supervised Scikit-learn Logistic Regression model trained over 38,000+ balanced real-world news articles.
* **Explainable AI (XAI) Indicators**: Dynamically extracts salient tokens and phrases that contributed mathematically to the verdict.
* **Responsive Dashboard**: Modern navy blue, white, and cyan single-page interface with animated SVG circular gauge, dual-split probability bar, and live sample loaders.
* **SQLite Audit Logging**: Automatically records every verification query with confidence scores, timestamps, and reloadable history.
* **Responsible AI Disclaimer**: Communicates probabilistic confidence rather than declaring absolute factual certainty.

---

## 🛠️ Technology Stack

* **Frontend**: HTML5, Modern CSS3 (Glassmorphism & Flex/Grid), Vanilla JavaScript (Async/Await Fetch API)
* **Backend**: Python 3.13, Flask Web Framework
* **Machine Learning**: Scikit-Learn (Logistic Regression, TF-IDF Vectorizer)
* **Data Processing**: Pandas, NumPy, Regex
* **Model Serialization**: Joblib
* **Database**: SQLite3
* **Testing**: Pytest

---

## 📁 Project Structure

```
verinews-x/
├── dataset/
│   ├── news_data.csv          # Consolidated training dataset (38,656 articles)
│   ├── prepare_data.py        # Cleansing and merge script
│   ├── True.csv               # Genuine news source (ISOT)
│   └── Fake.csv               # Fabricated news source (ISOT)
├── ml/
│   ├── __init__.py
│   ├── preprocess.py          # Regex text cleaning & normalization
│   ├── train.py               # TF-IDF + Logistic Regression training pipeline
│   └── predict.py             # Inference engine & feature attribution
├── models/
│   ├── model.joblib           # Trained Logistic Regression model
│   ├── vectorizer.joblib      # Trained TF-IDF Vectorizer
│   └── model_metadata.json    # Evaluation metrics & training metadata
├── database/
│   ├── __init__.py
│   ├── db.py                  # SQLite schema & query methods
│   └── verinews.db            # Local SQLite database
├── static/
│   ├── css/
│   │   └── style.css          # Navy blue & cyan responsive styling
│   └── js/
│       └── app.js             # Frontend API client and DOM controller
├── templates/
│   └── index.html             # Single-page web dashboard
├── tests/
│   ├── __init__.py
│   ├── test_model.py          # ML pipeline & preprocessing tests
│   └── test_api.py            # Flask endpoints & database integration tests
├── app.py                     # Flask application entry point
├── requirements.txt           # Python dependencies
└── README.md                  # Project documentation
```

---

## ⚙️ Installation & Setup

### 1. Clone or Open Workspace
Ensure you are in the project root directory:
```bash
cd "c:\Users\DELL\Desktop\verinews X"
```

### 2. Install Dependencies
```bash
pip install -r requirements.txt
```

---

## 🧠 Model Training

To retrain the machine learning model on `dataset/news_data.csv`:

```bash
python -m ml.train
```
*(or using Python launcher: `py -m ml.train`)*

The training pipeline will:
1. Split the dataset (80% training, 20% test).
2. Fit the `TfidfVectorizer` (10,000 max features, n-gram range `(1, 2)`).
3. Train the `LogisticRegression` model.
4. Output the true evaluation metrics (accuracy, classification report, and confusion matrix).
5. Save `model.joblib`, `vectorizer.joblib`, and `model_metadata.json` into the `models/` directory.

---

## 🌐 Running the Web Application

Start the local Flask development server:

```bash
python app.py
```
*(or `py app.py`)*

Open your browser and navigate to:
```
http://127.0.0.1:5000
```
or
```
http://127.0.0.1:5000/verifier
```

### Using the Verifier:
1. Click **"Genuine Sample"** or **"Fake Sample"** to auto-fill sample articles, or paste custom text into the textarea.
2. Click **"Analyze News"**.
3. View the **Verdict Badge**, **Trust Score Gauge**, **Probability Split Bar**, and **Key Linguistic Indicators**.
4. Check the **Recent Verifications** table below to see the SQLite audit trail.

---

## 🧪 Running Automated Tests

Run the full automated test suite:

```bash
pytest
```
*(or `py -m pytest`)*

All 11 unit and integration tests will execute, validating text normalization, artifact serialization, inference contracts, Flask route responses, and database logging.

---

## 📜 Academic Disclaimer

Verinews-X utilizes statistical machine learning pattern recognition. Predictions represent algorithmic confidence levels calculated from linguistic training patterns and must not be interpreted as absolute factual certifications. Cross-verification against established primary sources remains essential.

