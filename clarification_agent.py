
import json

from groq_client import generate_chat_response


def generate_clarification(question, classification):
    """
    Generates a targeted clarification question for an ambiguous query.
    """

    if not isinstance(question, str) or not question.strip():
        raise ValueError("Please provide a valid question.")

    if not isinstance(classification, dict):
        raise ValueError("Invalid classification input.")

    if classification.get("query_type") != "ambiguous":
        raise ValueError("Clarification is only required for ambiguous queries.")

    prompt = f"""
You are the Clarification Agent of an AI-Based Knowledge
Retrieval Platform.

The user submitted an unclear or incomplete question.

Original question:
{json.dumps(question)}

Classification reason:
{json.dumps(classification.get("reason", ""))}

Your task:
1. Identify the specific missing information.
2. Ask ONE short, targeted clarification question.
3. Make it easy for the user to understand what information
   they need to provide.
4. Do not answer the original question.
5. Do not ask unnecessary questions.
6. Do not assume what the user intended.

Return ONLY valid JSON in this format:

{{
    "clarification_question": "Your targeted follow-up question",
    "reason": "Brief explanation of what information is missing"
}}

Return JSON only. Do not include Markdown.
"""

    response = generate_chat_response(
        messages=[
            {
                "role": "user",
                "content": prompt
            }
        ],
        temperature=0.2,
        max_completion_tokens=512
    )

    try:
        result = json.loads(response)

    except json.JSONDecodeError:
        raise ValueError(
            "The Clarification Agent returned invalid JSON."
        )

    if not isinstance(result, dict):
        raise ValueError("Invalid clarification response.")

    clarification_question = result.get("clarification_question")
    reason = result.get("reason")

    if (
        not isinstance(clarification_question, str)
        or not clarification_question.strip()
    ):
        raise ValueError("The clarification question is missing.")

    if (
        not isinstance(reason, str)
        or not reason.strip()
    ):
        raise ValueError("The clarification reason is missing.")

    return {
        "clarification_question": clarification_question.strip(),
        "reason": reason.strip()
    }

if __name__ == "__main__":

    test_question = "What about that one?"

    test_classification = {
        "query": test_question,
        "query_type": "ambiguous",
        "confidence": 0.95,
        "reason": "The question does not identify what 'that one' refers to.",
        "routing": "clarification"
    }

    try:
        result = generate_clarification(
            test_question,
            test_classification
        )

        print("\nCLARIFICATION RESULT")
        print(json.dumps(result, indent=4))

    except Exception as error:
        print("Clarification error:", error)
