
import math

from groq_client import generate_chat_response


def generate_answer(question, classification, retrieval_output):
    """
    Generates an answer grounded only in retrieved document chunks.
    Includes complete source information, citations, and confidence.
    """

    if not isinstance(question, str) or not question.strip():
        raise ValueError("Please provide a valid question.")

    if not isinstance(classification, dict):
        raise ValueError("Invalid classification input.")

    if not isinstance(retrieval_output, dict):
        raise ValueError("Invalid retrieval output.")

    query_type = classification.get("query_type")

    if query_type not in {
        "factual", "procedural", "comparative", "ambiguous"
    }:
        raise ValueError("Invalid query type.")

    # Handle ambiguous queries
    if classification.get("routing") == "clarification":
        return {
            "status": "clarification_required",
            "answer": "Could you please clarify your question?",
            "sources": [],
            "confidence_score": 0,
            "confidence_label": "Insufficient information"
        }

    results = retrieval_output.get("results", [])

    # Handle unavailable information
    if not results:
        return {
            "status": "insufficient_evidence",
            "answer": (
                "I could not find sufficient relevant information "
                "in the uploaded documents to answer this question."
            ),
            "sources": [],
            "confidence_score": 0,
            "confidence_label": "Insufficient evidence"
        }

    context_parts = []
    sources = []

    for index, item in enumerate(results, start=1):

        if not isinstance(item, dict):
            continue

        document_name = (
            item.get("document_name")
            or item.get("original_filename")
            or item.get("filename")
            or "Unknown document"
        )

        chunk_content = (
            item.get("text")
            or item.get("content")
            or item.get("chunk")
            or item.get("chunk_text")
            or ""
        )

        try:
            similarity_score = float(
                item.get("similarity_score", 0)
            )

            if not math.isfinite(similarity_score):
                similarity_score = 0.0

        except (TypeError, ValueError):
            similarity_score = 0.0

        source = {
            "citation_id": index,
            "document_name": document_name,
            "original_filename": document_name,
            "document_id": item.get("document_id"),
            "chunk_id": item.get("chunk_id"),
            "page": item.get("page"),
            "section": item.get("section"),
            "similarity_score": similarity_score,

            # Actual retrieved chunk content for the frontend
            "text": chunk_content,
            "content": chunk_content,

            # Compatibility with existing frontend field names
            "relevance_score": similarity_score
        }

        sources.append(source)

        context_parts.append(
            f"""
SOURCE [{index}]
Document: {document_name}
Chunk ID: {source['chunk_id']}
Page: {source['page']}
Section: {source['section']}
Content:
{chunk_content[:5000]}
"""
        )

    if not sources:
        return {
            "status": "insufficient_evidence",
            "answer": (
                "No valid document chunks were available "
                "to generate an answer."
            ),
            "sources": [],
            "confidence_score": 0,
            "confidence_label": "Insufficient evidence"
        }

    context = "\n".join(context_parts)

    # Calculate evidence-based confidence
    scores = [
        source["similarity_score"]
        for source in sources
    ]

    evidence_score = sum(scores) / len(scores)

    if evidence_score >= 0.65:
        confidence_label = "High"
    elif evidence_score >= 0.40:
        confidence_label = "Moderate"
    else:
        confidence_label = "Low"

    prompt = f"""
You are the Response Generation Agent of an AI-Based
Knowledge Retrieval Platform.

USER QUESTION:
{question}

QUERY TYPE:
{query_type}

RETRIEVED DOCUMENT CONTEXT:
{context}

INSTRUCTIONS:

1. Answer the question using ONLY the retrieved context.
2. Do not introduce outside facts or unsupported assumptions.
3. If the context does not contain sufficient information,
   clearly state that the documents do not provide enough evidence.
4. Never invent facts, statistics, examples, or citations.
5. Cite supporting sources using [1], [2], etc.
6. Use only citation numbers corresponding to the supplied sources.

ANSWER FORMAT:

For factual questions:
Provide a clear and direct explanation.

For procedural questions:
Provide numbered steps only when the context supports
a sequence of actions.

For comparative questions:
Explain the similarities and differences using the
available evidence. A table may be used when appropriate.

For other questions:
Provide a concise, readable answer.

Do not mention information that is not supported by
the retrieved document context.
"""

    answer = generate_chat_response(
        messages=[
            {
                "role": "system",
                "content": (
                    "You generate accurate, document-grounded "
                    "answers for a RAG system."
                )
            },
            {
                "role": "user",
                "content": prompt
            }
        ],
        temperature=0.2,
        max_completion_tokens=2048
    )

    if not answer:
        raise ValueError(
            "The language model returned an empty answer."
        )

    return {
        "status": "success",
        "question": question,
        "query_type": query_type,
        "answer": answer,
        "sources": sources,
        "confidence_score": round(evidence_score, 3),
        "confidence_label": confidence_label,
        "confidence_note": (
            "This indicator is based on average retrieval similarity, "
            "not a calibrated probability of answer correctness."
        )
    }


if __name__ == "__main__":

    from query_understanding_agent import classify_query
    from retrieval_agent import retrieve_documents

    test_questions = [
        "What is the Solar System?",
        "What are the main components of the Solar System?",
        "Compare the inner and outer planets.",
        "What is the population of Mars?"
    ]

    for question in test_questions:

        print("\n" + "=" * 65)
        print("QUESTION:", question)

        try:
            classification = classify_query(question)

            retrieval_output = retrieve_documents(
                question=question,
                classification=classification,
                top_k=5
            )

            result = generate_answer(
                question=question,
                classification=classification,
                retrieval_output=retrieval_output
            )

            print("\nGENERATED ANSWER:")
            print(result["answer"])

            print("\nCONFIDENCE:", result["confidence_label"])
            print("EVIDENCE SCORE:", result["confidence_score"])

            print("\nSOURCES:")

            for source in result["sources"]:
                print(
                    f"[{source['citation_id']}] "
                    f"{source['document_name']} | "
                    f"Chunk: {source['chunk_id']} | "
                    f"Score: {source['similarity_score']}"
                )

                print("CONTENT:")
                print(source["content"][:300])

        except Exception as error:
            print("Generation error:", str(error))
