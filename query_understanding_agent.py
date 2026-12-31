
import json
import re

from groq_client import generate_chat_response


VALID_TYPES = {
    "factual",
    "procedural",
    "comparative",
    "ambiguous"
}


def parse_json_response(response):
    """Safely parse JSON returned by the LLM."""

    if not isinstance(response, str) or not response.strip():
        raise ValueError("Empty response from Query Understanding Agent.")

    response = response.strip()

    # Remove Markdown code fences if returned by the LLM.
    response = re.sub(
        r"^```(?:json)?\s*|\s*```$",
        "",
        response,
        flags=re.IGNORECASE
    ).strip()

    try:
        return json.loads(response)

    except json.JSONDecodeError as error:
        raise ValueError(
            "The Query Understanding Agent returned invalid JSON."
        ) from error


def classify_query(question):
    """
    Classifies user queries and identifies unresolved
    information requirements for the RAG pipeline.
    """

    if not isinstance(question, str) or not question.strip():
        raise ValueError("Please provide a valid question.")

    question = question.strip()

    prompt = f"""
You are the Query Understanding Agent of an
AI-Based Knowledge Retrieval Platform.

Analyze the user's query carefully.

CLASSIFICATION:

Classify the query into exactly ONE category:

1. factual:
   Requests for facts, definitions, explanations,
   or specific information.

2. procedural:
   Requests for instructions or step-by-step processes.

3. comparative:
   Requests comparing two or more concepts, methods,
   objects, or processes.

4. ambiguous:
   Queries that are incomplete, unclear, or lack essential
   information needed to understand the user's intention.

AMBIGUITY DETECTION:

Check for:

- Unclear terminology.
- Missing essential context.
- Unidentified objects or entities.
- Multiple possible interpretations.
- Incomplete requests.
- Missing comparison subjects or criteria.
- Multiple unresolved information requirements.
- Context-dependent references such as "that one",
  "the previous one", or "it" when their meaning is unclear.

IMPORTANT RULES:

1. Do not classify a query as ambiguous merely because
   its answer may not exist in the knowledge base.

2. Do not ask for information that is not necessary
   to understand the user's intention.

3. A query containing multiple requirements is NOT
   automatically ambiguous.

4. If all requirements are understandable, allow the
   query to proceed through retrieval.

5. Identify each individual requirement in a multi-part query.

6. Determine which requirements are clear and which
   require additional information.

7. If essential information is missing, use clarification.

8. Do not invent missing context.

9. Do not answer the user's question.

10. Preserve the original query.

Return ONLY valid JSON using this structure:

{{
    "query": "original user question",
    "query_type": "factual/procedural/comparative/ambiguous",
    "confidence": 0.95,
    "reason": "Explanation of the classification",
    "routing": "retrieval/clarification",
    "ambiguity_detected": false,
    "missing_information": [],
    "clarification_required": false,
    "query_requirements": [
        {{
            "requirement": "Individual information requirement",
            "status": "clear/unresolved"
        }}
    ]
}}

VALIDATION RULES:

- Confidence must be between 0 and 1.
- query_type must contain exactly one valid category.
- routing must be retrieval or clarification.
- ambiguity_detected must be a boolean.
- clarification_required must be a boolean.
- missing_information must be an array of strings.
- query_requirements must be an array of objects.
- Each requirement must contain requirement and status.
- Status must be clear or unresolved.
- Use clarification when essential information is missing.
- Otherwise use retrieval.
- ambiguity_detected and clarification_required must
  agree with the routing decision.

User question:
{json.dumps(question, ensure_ascii=False)}
"""

    response = generate_chat_response(
        messages=[
            {
                "role": "user",
                "content": prompt
            }
        ],
        temperature=0.1,
        max_completion_tokens=1024
    )

    result = parse_json_response(response)

    if not isinstance(result, dict):
        raise ValueError("Invalid classification response.")

    required_fields = {
        "query",
        "query_type",
        "confidence",
        "reason",
        "routing",
        "ambiguity_detected",
        "missing_information",
        "clarification_required",
        "query_requirements"
    }

    if not required_fields.issubset(result.keys()):
        raise ValueError(
            "Classification response is missing required fields."
        )

    if result["query_type"] not in VALID_TYPES:
        raise ValueError("Invalid query classification.")

    confidence = result["confidence"]

    if (
        isinstance(confidence, bool)
        or not isinstance(confidence, (int, float))
        or not 0 <= confidence <= 1
    ):
        raise ValueError("Invalid confidence score.")

    if not isinstance(result["reason"], str):
        raise ValueError("Invalid classification reason.")

    if not isinstance(result["missing_information"], list):
        raise ValueError("Invalid missing information list.")

    if not all(
        isinstance(item, str) and item.strip()
        for item in result["missing_information"]
    ):
        raise ValueError("Invalid missing information entry.")

    if not isinstance(result["query_requirements"], list):
        raise ValueError("Invalid query requirements.")

    for requirement in result["query_requirements"]:

        if not isinstance(requirement, dict):
            raise ValueError("Invalid query requirement.")

        if not isinstance(requirement.get("requirement"), str):
            raise ValueError("Requirement description is missing.")

        if requirement.get("status") not in {"clear", "unresolved"}:
            raise ValueError("Invalid requirement status.")

    unresolved_requirements = any(
        item["status"] == "unresolved"
        for item in result["query_requirements"]
    )

    if not isinstance(result["ambiguity_detected"], bool):
        raise ValueError("Invalid ambiguity indicator.")

    if not isinstance(result["clarification_required"], bool):
        raise ValueError("Invalid clarification indicator.")

    if result["routing"] not in {"retrieval", "clarification"}:
        raise ValueError("Invalid routing decision.")

    # Derive routing from the structured clarification decision.
    expected_clarification = (
        result["query_type"] == "ambiguous"
        or unresolved_requirements
        or bool(result["missing_information"])
    )

    if result["clarification_required"] != expected_clarification:
        raise ValueError(
            "Clarification decision conflicts with missing requirements."
        )

    if result["ambiguity_detected"] != expected_clarification:
        raise ValueError(
            "Ambiguity indicator conflicts with clarification decision."
        )

    expected_routing = (
        "clarification"
        if expected_clarification
        else "retrieval"
    )

    if result["routing"] != expected_routing:
        raise ValueError("Routing decision is inconsistent.")

    # Always preserve the actual user query.
    result["query"] = question

    return result


if __name__ == "__main__":

    test_questions = [
        "What is artificial intelligence?",

        "How does a solar panel generate electricity?",

        "Compare solar energy and wind energy.",

        "Compare these two models.",

        "Explain machine learning and its applications.",

        "What about that one?",

        "Explain the advantages and disadvantages of AI.",

        "How does it work?"
    ]

    for question in test_questions:

        print("\n" + "=" * 60)
        print("QUESTION:", question)

        try:
            result = classify_query(question)

            print(json.dumps(
                result,
                indent=4,
                ensure_ascii=False
            ))

        except Exception as error:
            print("Classification error:", error)
