import streamlit as st
import sys
import os
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

from model.predict import predict_emotion

st.title("Emotionally Aware Response Generator")

user_input = st.text_input("Type a message:")

if st.button("Send") and user_input:
    emotion = predict_emotion(user_input)

    # Simple bot response
    if emotion in ["sadness", "anger", "fear", "shame", "disgust"]:
        response = "I hear you. You're not alone."
    elif emotion == "joy":
        response = "That's wonderful to hear!"
    else:
        response = "Thanks for sharing."

    st.success(f"Detected Emotion: {emotion}")
    st.info(f"Bot Response: {response}")