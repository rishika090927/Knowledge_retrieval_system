
import os
from dotenv import load_dotenv
from groq import Groq

load_dotenv()

GROQ_API_KEY = os.getenv("GROQ_API_KEY")

GROQ_MODEL = os.getenv(
    "GROQ_MODEL",
    "openai/gpt-oss-20b"
)

_client = None


def get_groq_client():
    global _client

    if not GROQ_API_KEY:
        raise ValueError(
            "GROQ_API_KEY is missing. Check your .env file."
        )

    if _client is None:
        _client = Groq(api_key=GROQ_API_KEY)

    return _client


def generate_chat_response(
    messages,
    temperature=0.6,
    max_completion_tokens=2048
):
    client = get_groq_client()

    response = client.chat.completions.create(
        model=GROQ_MODEL,
        messages=messages,
        temperature=temperature,
        max_completion_tokens=max_completion_tokens,
        reasoning_effort="low"
    )

    return response.choices[0].message.content.strip()


if __name__ == "__main__":
    try:
        print("Testing Groq API connection...")
        print("Selected model:", GROQ_MODEL)

        response = generate_chat_response([
            {
                "role": "user",
                "content": "Reply with exactly: Groq connection successful."
            }
        ])

        print("Groq API response:", response)

    except Exception as error:
        print("Groq connection failed:", str(error))
