
import json
import re
import uuid
from datetime import datetime, timezone

from groq_client import generate_chat_response


# --------------------------------------------------
# CONVERSATION MEMORY STORAGE
# --------------------------------------------------

conversation_store = {}


# --------------------------------------------------
# REFERENCE DETECTION
# --------------------------------------------------

REFERENCE_PATTERNS = [
    r"\bit\b",
    r"\bits\b",
    r"\bthey\b",
    r"\bthem\b",
    r"\btheir\b",
    r"\bthis one\b",
    r"\bthat one\b",
    r"\bthese\b",
    r"\bthose\b",
    r"\bthe other one\b",
    r"\bthe other planet\b",
    r"\bthe former\b",
    r"\bthe latter\b"
]


def detect_context_dependent_references(question):
    """
    Identifies references that may depend on previous
    conversation context.
    """

    if not isinstance(question, str):
        return []

    detected = []

    for pattern in REFERENCE_PATTERNS:

        matches = re.finditer(
            pattern,
            question,
            flags=re.IGNORECASE
        )

        for match in matches:

            reference = match.group(0)

            if reference.lower() not in [
                item.lower() for item in detected
            ]:
                detected.append(reference)

    return detected


# --------------------------------------------------
# SAFE JSON PARSING
# --------------------------------------------------

def parse_memory_response(response):

    if not isinstance(response, str) or not response.strip():
        raise ValueError("Empty response from Conversation Memory Agent.")

    response = response.strip()

    response = re.sub(
        r"^```(?:json)?\s*|\s*```$",
        "",
        response,
        flags=re.IGNORECASE
    ).strip()

    try:
        result = json.loads(response)

    except json.JSONDecodeError as error:

        raise ValueError(
            "The Conversation Memory Agent returned invalid JSON."
        ) from error

    if not isinstance(result, dict):
        raise ValueError("Invalid memory agent response.")

    return result


# --------------------------------------------------
# CREATE A NEW CONVERSATION
# --------------------------------------------------

def create_conversation():

    conversation_id = str(uuid.uuid4())

    conversation_store[conversation_id] = {
        "conversation_id": conversation_id,
        "messages": [],
        "created_at": datetime.now(timezone.utc).isoformat(),
        "updated_at": datetime.now(timezone.utc).isoformat()
    }

    return conversation_id


# --------------------------------------------------
# CHECK CONVERSATION
# --------------------------------------------------

def conversation_exists(conversation_id):

    return (
        isinstance(conversation_id, str)
        and conversation_id in conversation_store
    )


# --------------------------------------------------
# ADD MESSAGE TO CONVERSATION
# --------------------------------------------------

def add_message(conversation_id, role, content, sources=None):

    if not conversation_exists(conversation_id):
        raise ValueError("Conversation does not exist.")

    if role not in ["user", "assistant"]:
        raise ValueError("Invalid message role.")

    if not isinstance(content, str) or not content.strip():
        raise ValueError("Message content cannot be empty.")

    message = {
        "role": role,
        "content": content.strip(),
        "timestamp": datetime.now(timezone.utc).isoformat()
    }

    if sources is not None:
        message["sources"] = sources

    conversation_store[conversation_id]["messages"].append(message)

    conversation_store[conversation_id]["updated_at"] = (
        datetime.now(timezone.utc).isoformat()
    )

    return message


# --------------------------------------------------
# GET CONVERSATION HISTORY
# --------------------------------------------------

def get_conversation_history(conversation_id, limit=10):

    if not conversation_exists(conversation_id):
        raise ValueError("Conversation does not exist.")

    if not isinstance(limit, int) or limit <= 0:
        raise ValueError("Limit must be a positive integer.")

    messages = conversation_store[conversation_id]["messages"]

    return messages[-limit:]


# --------------------------------------------------
# GET CONVERSATION CONTEXT
# --------------------------------------------------

def get_conversation_context(conversation_id, limit=10):

    history = get_conversation_history(
        conversation_id,
        limit
    )

    if not history:
        return "No previous conversation context."

    context = []

    for message in history:

        role = message["role"].upper()

        context.append(
            f"{role}: {message['content']}"
        )

    return "\n".join(context)


# --------------------------------------------------
# VALIDATE RESOLVED REFERENCES
# --------------------------------------------------

def validate_resolved_references(
    result,
    conversation_context
):
    """
    Only accepts entity resolutions supported by exact
    evidence from the previous conversation.
    """

    references = result.get("resolved_references", [])

    if not isinstance(references, list):
        return False

    for item in references:

        if not isinstance(item, dict):
            return False

        reference = item.get("reference")
        entity = item.get("entity")
        evidence = item.get("evidence")

        if not all(
            isinstance(value, str) and value.strip()
            for value in (reference, entity, evidence)
        ):
            return False

        # Evidence must actually exist in conversation history.
        if evidence.lower() not in conversation_context.lower():
            return False

        # The resolved entity must appear in that evidence.
        if entity.lower() not in evidence.lower():
            return False

    return True


# --------------------------------------------------
# IDENTIFY AND RESOLVE FOLLOW-UP QUESTIONS
# --------------------------------------------------

def resolve_follow_up_question(question, conversation_id):
    """
    Resolves follow-up references using previous conversation.

    An entity can only be introduced into the rewritten
    question when supported by conversation evidence.

    Unresolved references are preserved for clarification.
    """

    if not isinstance(question, str) or not question.strip():
        raise ValueError("Please provide a valid question.")

    if not conversation_exists(conversation_id):
        raise ValueError("Conversation does not exist.")

    question = question.strip()

    history = get_conversation_history(
        conversation_id,
        limit=10
    )

    detected_references = (
        detect_context_dependent_references(question)
    )

    # No previous conversation exists.
    if not history:

        return {
            "original_question": question,
            "resolved_question": question,
            "is_follow_up": bool(detected_references),
            "reason": (
                "No previous conversation context exists. "
                "References cannot be resolved."
            ),
            "resolved_references": [],
            "unresolved_references": detected_references
        }

    context = get_conversation_context(
        conversation_id,
        limit=10
    )

    prompt = f"""
You are the Conversation Memory Agent of an
AI-Based Knowledge Retrieval Platform.

Your task is to resolve follow-up questions using
ONLY the information explicitly established in the
previous conversation.

PREVIOUS CONVERSATION:

{context}

LATEST USER QUESTION:

{json.dumps(question, ensure_ascii=False)}

STRICT REFERENCE RESOLUTION RULES:

1. Identify whether the latest question is a follow-up.

2. Resolve pronouns and references only when the intended
   entity is clearly established in the previous conversation.

3. Never guess an entity based on general knowledge.

4. Never assume Earth, Jupiter, or any other entity unless
   the conversation explicitly supports that reference.

5. For every resolved reference, provide:
   - The original reference.
   - The identified entity.
   - An exact supporting sentence from the conversation.

6. The supporting evidence must explicitly establish
   the entity being referred to.

7. If multiple entities could be the intended reference,
   do not choose one arbitrarily.

8. If a comparison target is missing, preserve it as
   unresolved. For example:
   "the other planet" is not a specific planet.

9. Resolve only the references that have clear evidence.
   Other references must remain unresolved.

10. If the question is already complete, do not
    unnecessarily rewrite it.

11. If a reference cannot be resolved, preserve the
    original wording instead of inventing an entity.

12. Do not answer the question.

Return ONLY valid JSON:

{{
    "resolved_question": "Standalone question using only supported resolutions",
    "is_follow_up": true,
    "reason": "Brief explanation",
    "resolved_references": [
        {{
            "reference": "its",
            "entity": "Jupiter",
            "evidence": "Jupiter is the largest planet in our solar system."
        }}
    ],
    "unresolved_references": [
        "the other planet"
    ]
}}

If there are no resolved references, return an empty
resolved_references array.

If there are no unresolved references, return an empty
unresolved_references array.

Return JSON only. Do not include Markdown.
"""

    try:

        response = generate_chat_response(
            messages=[
                {
                    "role": "user",
                    "content": prompt
                }
            ],
            temperature=0.1,
            max_completion_tokens=768
        )

        result = parse_memory_response(response)

        resolved_question = result.get("resolved_question")
        is_follow_up = result.get("is_follow_up")
        reason = result.get("reason")

        if (
            not isinstance(resolved_question, str)
            or not resolved_question.strip()
        ):
            raise ValueError("Resolved question is missing.")

        if not isinstance(is_follow_up, bool):
            raise ValueError("Invalid follow-up classification.")

        if not isinstance(reason, str) or not reason.strip():
            raise ValueError("Resolution reason is missing.")

        # Validate all entity resolutions against conversation evidence.
        references_valid = validate_resolved_references(
            result,
            context
        )

        if not references_valid:

            # Never trust an unsupported entity resolution.
            resolved_question = question

            resolved_references = []

            unresolved_references = (
                detected_references
                if detected_references
                else ["Unverified contextual reference"]
            )

            reason = (
                "The proposed reference resolution could not "
                "be verified against conversation history."
            )

        else:

            resolved_references = result.get(
                "resolved_references",
                []
            )

            unresolved_references = result.get(
                "unresolved_references",
                []
            )

            if not isinstance(unresolved_references, list):
                raise ValueError("Invalid unresolved references.")

            if not all(
                isinstance(item, str) and item.strip()
                for item in unresolved_references
            ):
                raise ValueError("Invalid unresolved reference entry.")

            # Ensure unresolved references are not silently discarded.
            for reference in detected_references:

                already_reported = any(
                    reference.lower() in item.lower()
                    or item.lower() in reference.lower()
                    for item in unresolved_references
                )

                if (
                    not already_reported
                    and reference.lower() not in
                    resolved_question.lower()
                ):
                    unresolved_references.append(reference)

        return {
            "original_question": question,
            "resolved_question": resolved_question.strip(),
            "is_follow_up": is_follow_up,
            "reason": reason.strip(),
            "resolved_references": resolved_references,
            "unresolved_references": unresolved_references
        }

    except Exception as error:

        print(
            "\nConversation Memory Agent warning:",
            str(error)
        )

        # Safe fallback: preserve the user's actual question.
        return {
            "original_question": question,
            "resolved_question": question,
            "is_follow_up": bool(detected_references),
            "reason": (
                "Reference resolution failed. "
                "The original question was preserved."
            ),
            "resolved_references": [],
            "unresolved_references": detected_references
        }


# --------------------------------------------------
# CLEAR CONVERSATION
# --------------------------------------------------

def clear_conversation(conversation_id):

    if not conversation_exists(conversation_id):
        raise ValueError("Conversation does not exist.")

    del conversation_store[conversation_id]

    return {
        "status": "success",
        "message": "Conversation memory cleared."
    }


# --------------------------------------------------
# TESTING
# --------------------------------------------------

if __name__ == "__main__":

    print("\nCREATING CONVERSATION")

    conversation_id = create_conversation()

    print("Conversation ID:", conversation_id)

    add_message(
        conversation_id,
        "user",
        "Which is the largest planet in our solar system?"
    )

    add_message(
        conversation_id,
        "assistant",
        "Jupiter is the largest planet in our solar system."
    )

    print("\nTEST 1: VALID FOLLOW-UP")

    try:

        result = resolve_follow_up_question(
            "How many moons does it have?",
            conversation_id
        )

        print(json.dumps(result, indent=4))

    except Exception as error:
        print("Memory Agent error:", error)

    print("\nTEST 2: UNRESOLVED COMPARISON TARGET")

    try:

        result = resolve_follow_up_question(
            "Compare its temperature with the other planet.",
            conversation_id
        )

        print(json.dumps(result, indent=4))

    except Exception as error:
        print("Memory Agent error:", error)

    print("\nTEST 3: NO CONVERSATION CONTEXT")

    new_conversation_id = create_conversation()

    try:

        result = resolve_follow_up_question(
            "How large is it?",
            new_conversation_id
        )

        print(json.dumps(result, indent=4))

    except Exception as error:
        print("Memory Agent error:", error)
