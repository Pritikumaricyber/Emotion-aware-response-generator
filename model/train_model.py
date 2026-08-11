import pickle

import pandas as pd

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
)
from sklearn.model_selection import train_test_split


# --------------------------------------------------
# 1. Load dataset
# --------------------------------------------------

DATA_PATH = "data/emotion_dataset.csv"
MODEL_PATH = "model.pkl"

df = pd.read_csv(DATA_PATH)

print("Original dataset size:", len(df))


# --------------------------------------------------
# 2. Basic cleaning
# --------------------------------------------------

df = df.dropna(subset=["Text", "Emotion"])

df["Text"] = df["Text"].astype(str).str.strip()
df["Emotion"] = df["Emotion"].astype(str).str.strip().str.lower()

# Remove empty messages
df = df[df["Text"] != ""]

# Remove exact duplicate text + emotion combinations
df = df.drop_duplicates(subset=["Text", "Emotion"])

print("Dataset size after duplicate removal:", len(df))


# --------------------------------------------------
# 3. Features and labels
# --------------------------------------------------

X = df["Text"]
y = df["Emotion"]


# --------------------------------------------------
# 4. Train/test split
# --------------------------------------------------

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.20,
    random_state=42,
    stratify=y,
)


# --------------------------------------------------
# 5. TF-IDF feature extraction
# --------------------------------------------------

vectorizer = TfidfVectorizer(
    lowercase=True,
    strip_accents="unicode",
    ngram_range=(1, 2),
    min_df=2,
    max_df=0.95,
    sublinear_tf=True,
    max_features=100000,
)

X_train_vec = vectorizer.fit_transform(X_train)
X_test_vec = vectorizer.transform(X_test)

print("Training feature shape:", X_train_vec.shape)
print("Testing feature shape:", X_test_vec.shape)


# --------------------------------------------------
# 6. Train classifier
# --------------------------------------------------

model = LogisticRegression(
    class_weight="balanced",
    max_iter=2000,
    C=2.0,
)

model.fit(X_train_vec, y_train)


# --------------------------------------------------
# 7. Evaluate
# --------------------------------------------------

y_pred = model.predict(X_test_vec)


accuracy = accuracy_score(y_test, y_pred)
macro_f1 = f1_score(
    y_test,
    y_pred,
    average="macro",
)

weighted_f1 = f1_score(
    y_test,
    y_pred,
    average="weighted",
)


print("\n" + "=" * 60)
print("MODEL EVALUATION")
print("=" * 60)

print(f"Accuracy:      {accuracy:.4f}")
print(f"Macro F1:      {macro_f1:.4f}")
print(f"Weighted F1:   {weighted_f1:.4f}")

print("\nClassification Report:")
print(
    classification_report(
        y_test,
        y_pred,
        zero_division=0,
    )
)

print("\nConfusion Matrix:")
print(confusion_matrix(y_test, y_pred))


# --------------------------------------------------
# 8. Save model and vectorizer
# --------------------------------------------------

with open(MODEL_PATH, "wb") as f:
    pickle.dump(
        (vectorizer, model),
        f,
    )

print("\nModel saved to:", MODEL_PATH)