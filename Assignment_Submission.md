# Assignment 4: NLP Preprocessing and Text Classification

## 1. Model Implementation
**Demonstrating Deep Understanding of Algorithms and Application**

The implementation rigorously follows a complete Natural Language Processing (NLP) pipeline tailored to detecting spam in the SMS Spam Collection dataset. The problem is approached as a binary classification task (`spam` vs. `ham`). 

### Preprocessing Engineering
A highly customized preprocessing pipeline was developed to capture the unique semantics of spam:
- **Token Preservation**: Unlike standard preprocessing that indiscriminately strips punctuation and symbols, our pipeline employs Regex to detect and convert highly predictive spam patterns (URLs, monetary amounts like `$500`, and phone numbers) into unified tokens (`httpurl`, `moneydollar`, `digitnumber`). This prevents critical signal loss.
- **Noise Reduction**: Standard noise reduction techniques such as lowercasing, stopword removal (using NLTK), and word lemmatization (reducing words to their base root) were applied to standardize the vocabulary.
- **TF-IDF Vectorization with N-grams**: We transformed the cleaned text into numerical format using Term Frequency-Inverse Document Frequency (TF-IDF). To capture context (e.g., "gift card", "get rich"), we expanded the feature space to include bigrams (`ngram_range=(1, 2)`) with a cap of 10,000 features. 

### Core Algorithm
The final system is powered by a **Random Forest Classifier** (`n_estimators=100`, `class_weight='balanced'`). Random Forest, an ensemble learning method, operates by constructing a multitude of decision trees at training time. It is highly robust against overfitting and capable of capturing non-linear relationships in high-dimensional sparse data (like TF-IDF matrices).

---

## 2. Analysis of the Implemented Model
**Insightful Analysis, Alternative Comparisons, and Broader Context**

### Handling Class Imbalance
The dataset contains a severe class imbalance (~86% Ham, ~14% Spam). A standard model would exhibit heavy bias toward the majority class (Ham). We addressed this by utilizing the `class_weight='balanced'` parameter, which artificially increases the penalty for misclassifying the minority class (Spam), forcing the Random Forest to prioritize detecting fraudulent messages accurately.

### Comparison with Alternative Models
During development, multiple algorithms were tested:
1. **Multinomial Naive Bayes (MNB)**: Fast and historically popular for text classification, but it operates on the assumption of feature independence. It struggled with custom phish-testing strings (e.g., missing modern "get rich" scams) because it couldn't reliably weigh the interactive context of words.
2. **Logistic Regression**: Performed well but occasionally failed to identify borderline deceptive messages where the linear boundary was insufficient to separate complex semantic structures.
3. **Support Vector Machines (SVM)**: Reached excellent accuracy but was highly sensitive to generic text. 
4. **Random Forest**: Emerged as the most robust alternative. The ensemble approach allowed the model to construct decision trees that localized specific combinations of spam markers (e.g., `moneydollar` + "claim"), resulting in a superior real-world detection rate during custom edge-case testing.

### Broader Context
In real-world applications (e.g., mobile carriers filtering SMS, or email providers), false positives (flagging a real message as spam) are highly disruptive to users. The Random Forest strikes a necessary balance, preserving high precision while scaling effectively.

---

## 3. Evaluate Performance of Models
**Comparison Across Models and Implications of Results**

The evaluation of the models focused on **Precision, Recall, and F1-Score**, rather than raw accuracy, due to the imbalanced nature of the dataset.

| Model | Accuracy | Spam Precision | Spam Recall | Spam F1-Score |
| :--- | :---: | :---: | :---: | :---: |
| **Multinomial NB** | 96.7% | 1.00 | 0.76 | 0.86 |
| **Logistic Regression** | 98.1% | 0.92 | 0.94 | 0.93 |
| **Random Forest (Final)**| 98.0% | 1.00 | 0.85 | 0.92 |

*Note: While ML architectures were implemented per the core objective, contrasting this with Deep Learning models (like LSTMs or Transformers/BERT) yields interesting implications. Deep Learning models excel at sequence learning and capturing long-range dependencies in text. However, for short SMS messages (typically < 160 characters), Deep Learning models are highly prone to overfitting on small datasets like ours (5,000 samples) and require massive computational overhead. The classical Machine Learning approach (TF-IDF + Random Forest) proved highly efficient, easily deployable, and computationally lightweight while achieving 98% accuracy.*

**Implications**: The Random Forest model achieved a perfect precision score (1.00) on the test set, meaning that **every single message it flagged as Spam was actually Spam (Zero False Positives)**. While the recall was slightly lower than Logistic Regression, this is the ideal behavior for a user-facing spam filter, where ensuring legitimate messages are never hidden is the absolute highest priority.

---

## 4. Demonstration and Documentation
**Code Quality, Comments, and Practical Demonstration**

The project has been engineered to production-level standards:
- **Modularity**: The monolithic Jupyter Notebook was refactored into modular Python scripts (`src/train.py`, `src/predict.py`).
- **Persistence**: Models and vectorizers are cleanly serialized into a `models/` directory using `joblib` for rapid inference without retraining.
- **Documentation**: All functions feature clean formatting, variable naming, and appropriate library imports. A comprehensive `README.md` details environment setup and execution instructions.
- **Interactive UI Demonstration**: To demonstrate the real-world application of the model, a responsive **Glassmorphism Web Frontend** was built using Flask, HTML, CSS, and JavaScript. Users can run `python app.py` to open a beautiful web interface, paste incoming SMS text, and watch the model calculate a confidence score and classify the message dynamically in real-time.

---

### 🔗 GitHub Repository Link
**Complete Project, Source Code, and UI:** 
[https://github.com/Manish-korde/NLP-Preprocessing-and-Text-Classification](https://github.com/Manish-korde/NLP-Preprocessing-and-Text-Classification)
