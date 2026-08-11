import pickle
import spacy


# Load model and vectorizer
with open("model.pkl", "rb") as f:
    vectorizer, model = pickle.load(f)


# Load spaCy model
nlp = spacy.load("en_core_web_sm")


ANGER_WORDS = {
    "frustrated",
    "frustration",
    "furious",
    "furiously",
    "enraged",
    "rage",
    "angry",
    "anger",
    "irritated",
    "irritating",
    "annoyed",
    "annoying",
    "infuriated",
    "infuriating",
}


def detect_contextual_emotion(text):
    """
    Detect strong contextual emotional indicators.
    """

    doc = nlp(text.lower())

    for token in doc:
        if token.lemma_ in ANGER_WORDS:
            return "anger"

    return None


def predict_emotion_with_confidence(text):
    """
    Predict emotion using contextual rules first,
    then the trained ML classifier.
    """

    contextual_emotion = detect_contextual_emotion(text)

    if contextual_emotion:
        return {
            "emotion": contextual_emotion,
            "confidence": None,
            "method": "Contextual detection",
        }

    X_vec = vectorizer.transform([text])

    probabilities = model.predict_proba(X_vec)[0]

    prediction_index = probabilities.argmax()

    emotion = model.classes_[prediction_index]
    confidence = float(probabilities[prediction_index])

    return {
        "emotion": emotion,
        "confidence": confidence,
        "method": "ML classifier",
    }