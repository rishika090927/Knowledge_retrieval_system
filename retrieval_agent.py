
import os

from retrieval_engine import search_knowledge_base


DEFAULT_TOP_K = 5

MIN_RELEVANCE_SCORE = float(
    os.getenv("MIN_RELEVANCE_SCORE", "0.30")
)


def retrieve_documents(
    question,
    classification,
    top_k=DEFAULT_TOP_K,
    min_score=MIN_RELEVANCE_SCORE
):
    """
    Retrieves, ranks, and filters relevant document chunks.

    Retrieval is attempted even when the initial query
    classification indicates that clarification may be needed.

    The final clarification decision is handled by the
    orchestration layer after examining retrieved context.
    """

    # --------------------------------------------------
    # STEP 1: INPUT VALIDATION
    # --------------------------------------------------

    if not isinstance(question, str) or not question.strip():
        raise ValueError("Please provide a valid question.")

    if not isinstance(classification, dict):
        raise ValueError("Invalid query classification.")

    if classification.get("query_type") not in {
        "factual",
        "procedural",
        "comparative",
        "ambiguous"
    }:
        raise ValueError("Invalid query type.")

    if (
        not isinstance(top_k, int)
        or isinstance(top_k, bool)
        or top_k < 1
    ):
        raise ValueError("top_k must be a positive integer.")

    if (
        isinstance(min_score, bool)
        or not isinstance(min_score, (int, float))
        or not -1 <= min_score <= 1
    ):
        raise ValueError("min_score must be between -1 and 1.")

    # --------------------------------------------------
    # STEP 2: RETRIEVE TOP-K DOCUMENT CHUNKS
    # --------------------------------------------------

    retrieved_results = search_knowledge_base(
        question.strip(),
        top_k=top_k
    )

    if not retrieved_results:
        return {
            "status": "no_results",
            "question": question.strip(),
            "query_type": classification["query_type"],
            "total_retrieved": 0,
            "total_relevant": 0,
            "minimum_relevance_score": min_score,
            "results": [],
            "message": "No documents were retrieved."
        }

    # --------------------------------------------------
    # STEP 3: VALIDATE AND RANK RESULTS
    # --------------------------------------------------

    ranked_results = []

    for result in retrieved_results:

        if not isinstance(result, dict):
            continue

        score = result.get("similarity_score")

        if score is None or isinstance(score, bool):
            continue

        try:
            score = float(score)

        except (TypeError, ValueError, OverflowError):
            continue

        if not -1 <= score <= 1:
            continue

        ranked_results.append({
            **result,
            "similarity_score": score
        })

    ranked_results.sort(
        key=lambda item: item["similarity_score"],
        reverse=True
    )

    # --------------------------------------------------
    # STEP 4: FILTER LOW-RELEVANCE RESULTS
    # --------------------------------------------------

    relevant_results = [
        result
        for result in ranked_results
        if result["similarity_score"] >= min_score
    ]

    # --------------------------------------------------
    # STEP 5: HANDLE NO RELEVANT RESULTS
    # --------------------------------------------------

    if not relevant_results:
        return {
            "status": "no_relevant_results",
            "question": question.strip(),
            "query_type": classification["query_type"],
            "total_retrieved": len(retrieved_results),
            "total_relevant": 0,
            "minimum_relevance_score": min_score,
            "results": [],
            "message": (
                "Retrieved chunks did not meet "
                "the relevance threshold."
            )
        }

    # --------------------------------------------------
    # STEP 6: RETURN STRUCTURED RETRIEVAL OUTPUT
    # --------------------------------------------------

    return {
        "status": "success",
        "question": question.strip(),
        "query_type": classification["query_type"],
        "total_retrieved": len(retrieved_results),
        "total_relevant": len(relevant_results),
        "minimum_relevance_score": min_score,
        "results": relevant_results,
        "message": (
            "Relevant document chunks retrieved successfully."
        )
    }


# --------------------------------------------------
# TESTING
# --------------------------------------------------

if __name__ == "__main__":

    test_questions = [
        "What is artificial intelligence?",
        "How does solar energy work?",
        "Compare solar energy and wind energy."
    ]

    from query_understanding_agent import classify_query

    for question in test_questions:

        print("\n" + "=" * 60)
        print("QUESTION:", question)

        try:

            classification = classify_query(question)

            result = retrieve_documents(
                question=question,
                classification=classification,
                top_k=5
            )

            print("\nRETRIEVAL OUTPUT:")
            print("Status:", result["status"])
            print("Retrieved:", result["total_retrieved"])
            print("Relevant:", result["total_relevant"])

            for item in result["results"]:

                print("\nDocument:", item.get("document_name"))
                print("Chunk ID:", item.get("chunk_id"))
                print(
                    "Similarity:",
                    item.get("similarity_score")
                )
                print("Text:", item.get("text", "")[:300])

        except Exception as error:

            print("Retrieval error:", str(error))
