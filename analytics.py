
from pathlib import Path
from datetime import datetime, timezone
from collections import Counter
import json
import re
import threading

BASE_DIR = Path(__file__).resolve().parent
ANALYTICS_FILE = BASE_DIR / "query_analytics.json"

analytics_lock = threading.Lock()
MAX_HISTORY = 5000

STOP_WORDS = {
    "what", "when", "where", "which", "who", "why", "how",
    "is", "are", "was", "were", "the", "a", "an", "and",
    "or", "to", "of", "in", "on", "for", "with", "from",
    "by", "about", "can", "could", "would", "should",
    "do", "does", "did", "please", "explain", "tell", "me",
    "many", "there", "their", "this", "that", "it",
    "original", "user", "clarification", "question",
    "information", "give", "want", "need", "much"
}


# ==========================================
# QUESTION NORMALIZATION
# ==========================================

def normalize_question(question):

    if not isinstance(question, str):
        return ""

    question = question.strip()

    # Clean older clarification records.
    original_match = re.search(
        r"Original question:\s*(.*?)"
        r"\s*User clarification:\s*(.*)",
        question,
        flags=re.IGNORECASE | re.DOTALL
    )

    if original_match:

        original_question = original_match.group(1).strip()
        clarification = original_match.group(2).strip()

        question = (
            f"{original_question} {clarification}"
        )

    question = re.sub(r"\s+", " ", question)

    return question.strip()


def get_question_key(question):

    return re.sub(
        r"[^a-z0-9]+",
        " ",
        normalize_question(question).lower()
    ).strip()


# ==========================================
# ANALYTICS FILE HANDLING
# ==========================================

def load_analytics():

    if not ANALYTICS_FILE.exists():
        return {"queries": []}

    try:

        with ANALYTICS_FILE.open(
            "r",
            encoding="utf-8"
        ) as file:

            data = json.load(file)

        if not isinstance(data, dict):
            return {"queries": []}

        if not isinstance(data.get("queries"), list):
            return {"queries": []}

        return data

    except (OSError, json.JSONDecodeError) as error:

        print("Analytics read warning:", str(error))

        return {"queries": []}


def save_analytics(data):

    temporary_file = ANALYTICS_FILE.with_suffix(".tmp")

    with temporary_file.open(
        "w",
        encoding="utf-8"
    ) as file:

        json.dump(
            data,
            file,
            ensure_ascii=False,
            indent=4
        )

    temporary_file.replace(ANALYTICS_FILE)


# ==========================================
# RECORD QUERY
# ==========================================

def record_query(
    question,
    status,
    confidence_score=None,
    confidence_label=None,
    query_type=None,
    total_retrieved=0,
    total_relevant=0
):

    if not isinstance(question, str) or not question.strip():
        return

    clean_question = normalize_question(question)

    try:

        score = (
            float(confidence_score)
            if confidence_score is not None
            else None
        )

    except (TypeError, ValueError):

        score = None

    unanswered = status in {
        "insufficient_evidence",
        "no_results",
        "no_relevant_results"
    }

    low_confidence = (
        not unanswered
        and (
            confidence_label == "Low"
            or (score is not None and score < 0.40)
        )
    )

    record = {

        "timestamp": datetime.now(
            timezone.utc
        ).isoformat(),

        "question": clean_question,
        "status": status,
        "query_type": query_type,
        "confidence_score": score,
        "confidence_label": confidence_label,
        "total_retrieved": total_retrieved,
        "total_relevant": total_relevant,
        "unanswered": unanswered,
        "low_confidence": low_confidence

    }

    with analytics_lock:

        data = load_analytics()

        data["queries"].append(record)

        data["queries"] = data["queries"][-MAX_HISTORY:]

        save_analytics(data)


# ==========================================
# COMMON TOPIC EXTRACTION
# ==========================================

def extract_common_topics(queries):

    topic_counts = Counter()

    for item in queries:

        question = normalize_question(
            item.get("question", "")
        ).lower()

        words = re.findall(
            r"[a-z0-9]+",
            question
        )

        meaningful_words = [
            word for word in words
            if len(word) > 2 and word not in STOP_WORDS
        ]

        # Extract meaningful individual keywords.
        topic_counts.update(set(meaningful_words))

        # Extract adjacent two-word topics.
        bigrams = {

            f"{meaningful_words[index]} "
            f"{meaningful_words[index + 1]}"

            for index in range(
                len(meaningful_words) - 1
            )

        }

        topic_counts.update(bigrams)

    # Prefer meaningful phrases when counts are equal.
    sorted_topics = sorted(
        topic_counts.items(),
        key=lambda item: (
            -item[1],
            -len(item[0].split()),
            item[0]
        )
    )

    return [
        {
            "topic": topic,
            "count": count
        }
        for topic, count in sorted_topics[:10]
    ]


# ==========================================
# KNOWLEDGE GAP DETECTION
# ==========================================

def aggregate_knowledge_gaps(unanswered_queries):

    gap_groups = {}

    for item in unanswered_queries:

        question = normalize_question(
            item.get("question", "")
        )

        if not question:
            continue

        key = get_question_key(question)

        if not key:
            continue

        timestamp = item.get("timestamp")

        if key not in gap_groups:

            gap_groups[key] = {

                "question": question,
                "timestamp": timestamp,
                "first_seen": timestamp,
                "last_seen": timestamp,
                "count": 0,
                "query_type": item.get("query_type")

            }

        gap = gap_groups[key]

        gap["count"] += 1

        if timestamp:

            if (
                not gap["first_seen"]
                or timestamp < gap["first_seen"]
            ):
                gap["first_seen"] = timestamp

            if (
                not gap["last_seen"]
                or timestamp > gap["last_seen"]
            ):
                gap["last_seen"] = timestamp

                gap["timestamp"] = timestamp
                gap["question"] = question

    knowledge_gaps = list(gap_groups.values())

    knowledge_gaps.sort(
        key=lambda item: item.get("last_seen") or "",
        reverse=True
    )

    return knowledge_gaps[:20]


# ==========================================
# ANALYTICS DASHBOARD SUMMARY
# ==========================================

def get_analytics_summary():

    with analytics_lock:

        data = load_analytics()

        queries = data["queries"]

    total_queries = len(queries)

    unanswered_queries = [

        item for item in queries

        if item.get("unanswered", False)

    ]

    low_confidence_queries = [

        item for item in queries

        if item.get("low_confidence", False)

    ]

    answered_queries = [

        item for item in queries

        if not item.get("unanswered", False)

    ]

    query_types = Counter(

        item.get("query_type") or "unknown"

        for item in queries

    )

    common_topics = extract_common_topics(queries)

    knowledge_gaps = aggregate_knowledge_gaps(
        unanswered_queries
    )

    recent_queries = list(
        reversed(queries[-20:])
    )

    return {

        "total_queries": total_queries,

        "answered_queries": len(answered_queries),

        "unanswered_queries": len(unanswered_queries),

        "low_confidence_queries": len(
            low_confidence_queries
        ),

        "answer_rate": round(
            len(answered_queries) / total_queries * 100,
            2
        ) if total_queries else 0,

        "query_type_distribution": dict(query_types),

        "common_topics": common_topics,

        "knowledge_gaps": knowledge_gaps,

        "recent_queries": recent_queries

    }
