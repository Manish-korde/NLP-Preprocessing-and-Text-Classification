# NLP Preprocessing and Text Classification

This project demonstrates a complete workflow for Natural Language Processing (NLP) text classification, from raw data preprocessing to model training and inference. 

It aims to classify SMS messages as either `ham` (legitimate) or `spam`.

## Project Structure

```
.
├── NLP_Text_Classification.ipynb  # Interactive Jupyter notebook for exploration
├── src/
│   ├── train.py                   # Script to train and save the model
│   └── predict.py                 # Script for interactive testing/inference
├── models/                        # Contains the trained model and vectorizer
│   ├── model.pkl
│   └── vectorizer.pkl
├── requirements.txt               # Dependencies
└── SMSSpamCollection              # Raw Dataset
```

## Features
- **NLP Preprocessing**: Includes lowercasing, punctuation removal, tokenization, stopword removal, and lemmatization.
- **Text Vectorization**: Uses TF-IDF for optimal feature extraction (CountVectorizer comparison available in notebook).
- **Modeling**: Uses a Multinomial Naive Bayes classifier (achieves ~97-98% accuracy).

## Getting Started

1. **Install Dependencies**
   ```bash
   pip install -r requirements.txt
   ```

2. **Train the Model**
   Run the training script to preprocess the data, train the classifier, and save the model assets:
   ```bash
   python src/train.py
   ```

3. **Test the Model (Inference)**
   Use the interactive predict script to test custom SMS messages:
   ```bash
   python src/predict.py
   ```
   *Example input: "Congratulations! You've won a free iPhone. Click here to claim now!"*
