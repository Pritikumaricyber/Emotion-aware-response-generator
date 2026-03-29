import pickle
import spacy

# Load model and vectorizer
with open('model.pkl', 'rb') as f:
    vectorizer, model = pickle.load(f)

# Load spaCy model
nlp = spacy.load("en_core_web_sm")

# Positive sentiment words to watch for
positive_keywords = {"happy", "good", "okay", "fine", "excited", "great", "joy", "love", "enjoy", "content", "hopeful", "celebrate"}

def detect_negation(text):
    doc = nlp(text.lower())
    for token in doc:
        if token.lemma_ in positive_keywords:
            for child in token.children:
                if child.dep_ == "neg":
                    return True
            for ancestor in token.ancestors:
                for child in ancestor.children:
                    if child.dep_ == "neg":
                        return True
    return False

def predict_emotion(text):
    if detect_negation(text):
        return "sadness"

    X_vec = vectorizer.transform([text])
    return model.predict(X_vec)[0]