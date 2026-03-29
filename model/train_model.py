import nltk
nltk.download('punkt')

import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import classification_report
from nltk.sentiment.util import mark_negation
import pickle

# Load dataset
df = pd.read_csv('data/emotion_dataset.csv')
df['text_neg'] = df['Text'].apply(lambda x: ' '.join(mark_negation(x.split())))

# Features and labels
X = df['Text']
y = df['Emotion']

# Vectorize text
vectorizer = TfidfVectorizer()
X_vec = vectorizer.fit_transform(X)

# Train/test split
X_train, X_test, y_train, y_test = train_test_split(X_vec, y, test_size=0.2, random_state=42)

# Train model
model = LogisticRegression(class_weight='balanced', max_iter=1000)
model.fit(X_train, y_train)

# Evaluate
y_pred = model.predict(X_test)
print("✅ Model trained! Accuracy on test set:", model.score(X_test, y_test))
print(classification_report(y_test, y_pred, zero_division=0))

# Save model and vectorizer
with open('model.pkl', 'wb') as f:
    pickle.dump((vectorizer, model), f)