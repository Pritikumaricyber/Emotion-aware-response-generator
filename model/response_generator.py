import os
from groq import Groq
from dotenv import load_dotenv

load_dotenv()


def generate_response(user_text: str, emotion: str) -> str:
    api_key = os.getenv("GROQ_API_KEY")

    if not api_key:
        raise RuntimeError(
            "GROQ_API_KEY is not configured."
        )

    client = Groq(api_key=api_key)

    prompt = f"""
You are an emotionally aware conversational assistant.

The user's message is:
"{user_text}"

An emotion classifier detected the user's emotion as:
{emotion}

Respond naturally and empathetically to the user's message.

Rules:
- Acknowledge the user's emotional state.
- Keep the response concise: 2-4 sentences.
- Do not mention the emotion classifier.
- Do not say that you are an AI.
- Do not give a generic response that could apply to every message.
- Respond specifically to what the user said.
"""

    completion = client.chat.completions.create(
        model="llama-3.1-8b-instant",
        messages=[
            {
                "role": "system",
                "content": "You are an empathetic conversational assistant."
            },
            {
                "role": "user",
                "content": prompt
            }
        ],
        temperature=0.7,
        max_tokens=150,
    )

    return completion.choices[0].message.content.strip()