import os
import joblib
from flask import Flask, request, jsonify, render_template

import nltk
from nltk.corpus import stopwords
from nltk.stem import WordNetLemmatizer

from src.train import preprocess_text

app = Flask(__name__)

# Load Model and Vectorizer
MODEL_PATH = 'models/model.pkl'
VECTORIZER_PATH = 'models/vectorizer.pkl'

if not os.path.exists(MODEL_PATH) or not os.path.exists(VECTORIZER_PATH):
    raise FileNotFoundError("Model files not found. Please run src/train.py first.")

print("Loading model and vectorizer...")
model = joblib.load(MODEL_PATH)
vectorizer = joblib.load(VECTORIZER_PATH)

# NLTK requirements for inference
nltk.download('punkt', quiet=True)
nltk.download('punkt_tab', quiet=True)
nltk.download('stopwords', quiet=True)
nltk.download('wordnet', quiet=True)

stop_words = set(stopwords.words('english'))
lemmatizer = WordNetLemmatizer()

@app.route('/')
def home():
    return render_template('index.html')

@app.route('/predict', methods=['POST'])
def predict():
    data = request.json
    if not data or 'message' not in data:
        return jsonify({'error': 'No message provided'}), 400
        
    text = data['message']
    
    # Preprocess
    processed = preprocess_text(text, stop_words, lemmatizer)
    
    # Vectorize
    vectorized = vectorizer.transform([processed])
    
    # Predict
    prediction = model.predict(vectorized)[0]
    confidence_probs = model.predict_proba(vectorized)[0]
    confidence = max(confidence_probs) * 100
    
    label = 'SPAM' if prediction == 1 else 'HAM'
    
    return jsonify({
        'prediction': label,
        'confidence': round(confidence, 2),
        'original_text': text
    })

if __name__ == '__main__':
    app.run(debug=True, port=5000)
