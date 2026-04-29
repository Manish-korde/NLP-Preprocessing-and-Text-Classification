import pandas as pd
import numpy as np
import re
import os
import urllib.request
import zipfile
import joblib

import nltk
from nltk.tokenize import word_tokenize
from nltk.corpus import stopwords
from nltk.stem import WordNetLemmatizer

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, classification_report

import warnings
warnings.filterwarnings('ignore')

def download_data():
    if not os.path.exists('SMSSpamCollection'):
        print("Downloading dataset...")
        url = 'https://archive.ics.uci.edu/ml/machine-learning-databases/00228/smsspamcollection.zip'
        urllib.request.urlretrieve(url, 'smsspamcollection.zip')
        with zipfile.ZipFile('smsspamcollection.zip', 'r') as z:
            z.extractall('.')
        os.remove('smsspamcollection.zip')
        print("Dataset downloaded and extracted.")

def clean_text(text):
    text = text.lower()
    # Replace explicit [link] strings that users might type
    text = re.sub(r'\[link\]', ' httpurl ', text)
    # Replace URLs
    text = re.sub(r'(http\S+|www\.\S+)', ' httpurl ', text)
    # Replace money amounts
    text = re.sub(r'\$\d+(?:,\d+)?(?:\.\d+)?', ' moneydollar ', text)
    # Replace digits and phone numbers
    text = re.sub(r'\b\d+\b', ' digitnumber ', text)
    # Remove special characters
    text = re.sub(r'[^a-z0-9\s]', ' ', text)
    text = re.sub(r'\s+', ' ', text).strip()
    return text

def preprocess_text(text, stop_words, lemmatizer):
    cleaned = clean_text(text)
    tokens = word_tokenize(cleaned)
    tokens = [lemmatizer.lemmatize(word) for word in tokens if word not in stop_words]
    return ' '.join(tokens)

def main():
    print("Ensuring NLTK resources are available...")
    nltk.download('punkt', quiet=True)
    nltk.download('punkt_tab', quiet=True)
    nltk.download('stopwords', quiet=True)
    nltk.download('wordnet', quiet=True)
    
    download_data()
    
    print("Loading data...")
    df = pd.read_csv('SMSSpamCollection', sep='\t', header=None, names=['label', 'message'])
    df['label_encoded'] = df['label'].map({'ham': 0, 'spam': 1})
    
    stop_words = set(stopwords.words('english'))
    lemmatizer = WordNetLemmatizer()
    
    print("Preprocessing text data...")
    df['processed_text'] = df['message'].apply(lambda x: preprocess_text(x, stop_words, lemmatizer))
    
    print("Vectorizing data...")
    tfidf_vectorizer = TfidfVectorizer(max_features=10000, ngram_range=(1, 2))
    X = tfidf_vectorizer.fit_transform(df['processed_text'])
    y = df['label_encoded']
    
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)
    
    print("Training model (Random Forest with class balancing)...")
    model = RandomForestClassifier(n_estimators=100, class_weight='balanced', random_state=42)
    model.fit(X_train, y_train)
    
    print("Evaluating model...")
    y_pred = model.predict(X_test)
    print(f"Accuracy: {accuracy_score(y_test, y_pred):.4f}")
    print("\nClassification Report:")
    print(classification_report(y_test, y_pred, target_names=['Ham', 'Spam']))
    
    print("Saving model and vectorizer...")
    os.makedirs('models', exist_ok=True)
    joblib.dump(model, 'models/model.pkl')
    joblib.dump(tfidf_vectorizer, 'models/vectorizer.pkl')
    print("Saved to models/ directory successfully!")

if __name__ == "__main__":
    main()
