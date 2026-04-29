import re
import os
import joblib

import nltk
from nltk.tokenize import word_tokenize
from nltk.corpus import stopwords
from nltk.stem import WordNetLemmatizer

import warnings
warnings.filterwarnings('ignore')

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
    if not os.path.exists('models/model.pkl') or not os.path.exists('models/vectorizer.pkl'):
        print("Models not found. Please run src/train.py first.")
        return

    nltk.download('punkt', quiet=True)
    nltk.download('punkt_tab', quiet=True)
    nltk.download('stopwords', quiet=True)
    nltk.download('wordnet', quiet=True)

    print("Loading model and vectorizer...")
    model = joblib.load('models/model.pkl')
    vectorizer = joblib.load('models/vectorizer.pkl')

    stop_words = set(stopwords.words('english'))
    lemmatizer = WordNetLemmatizer()

    print("\nSMS Spam Classification Initialized")
    print("Type 'exit' or 'quit' to stop.")
    
    while True:
        text = input("\nEnter a message to classify: ")
        if text.lower() in ['exit', 'quit']:
            break
            
        processed = preprocess_text(text, stop_words, lemmatizer)
        vectorized = vectorizer.transform([processed])
        
        prediction = model.predict(vectorized)[0]
        confidence_probs = model.predict_proba(vectorized)[0]
        confidence = max(confidence_probs) * 100
        
        label = 'SPAM' if prediction == 1 else 'HAM'
        print(f"Prediction: {label} (Confidence: {confidence:.2f}%)")

if __name__ == "__main__":
    main()
