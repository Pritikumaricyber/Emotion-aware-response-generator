import streamlit as st
import sys
import os

sys.path.append(
    os.path.abspath(
        os.path.join(os.path.dirname(__file__), "..")
    )
)

from model.predict import predict_emotion_with_confidence
from model.response_generator import generate_response


# Page configuration
st.set_page_config(
    page_title="Emotionally Aware Response Generator",
    page_icon="🧠",
    layout="centered"
)


# Header
st.title("🧠 Emotionally Aware Response Generator")

st.write(
    "An AI-powered conversational system that detects "
    "the emotional state of a message and generates "
    "a context-aware response."
)


st.divider()


# User input
user_input = st.text_area(
    "💬 Enter your message",
    placeholder="Tell me how you're feeling...",
    height=120
)


# Generate response
if st.button("✨ Analyze & Respond", use_container_width=True):

    if not user_input.strip():
        st.warning("Please enter a message first.")

    else:
        with st.spinner("Analyzing emotion and generating response..."):

            prediction = predict_emotion_with_confidence(user_input)
            emotion = prediction["emotion"]
            confidence = prediction["confidence"]
            method = prediction["method"]

            response = generate_response(
                user_input,
                emotion
            )


        # Results
        st.subheader("Emotion Analysis")

        col1, col2 = st.columns(2)

        with col1:
            st.metric(
                "Detected Emotion",
                emotion.capitalize()
            )

        with col2:
            if confidence is not None:
                st.metric(
                    "Confidence",
                    f"{confidence * 100:.1f}%"
                    )
            else:
                st.metric(
                    "Detection",
                    "Contextual"
                    )


        st.subheader("🤖 AI Response")

        st.info(response)