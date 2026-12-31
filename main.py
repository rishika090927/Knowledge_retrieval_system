
from pathlib import Path
import hashlib
import json
import shutil
import uuid
import threading

import numpy as np

from fastapi import FastAPI, UploadFile, File, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.openapi.utils import get_openapi
from pydantic import BaseModel
from typing import Optional

from document_processor import process_document

from embedding_generator import (
    generate_embeddings,
    MODEL_NAME,
    EMBEDDING_DIMENSION
)

from retrieval_engine import (
    index_document_chunks,
    get_chroma_collection
)

from query_understanding_agent import classify_query
from retrieval_agent import retrieve_documents
from response_generation_agent import generate_answer
from clarification_agent import generate_clarification

from conversation_memory_agent import (
    create_conversation,
    conversation_exists,
    add_message,
    get_conversation_history,
    get_conversation_context,
    resolve_follow_up_question,
    clear_conversation
)

from analytics import record_query, get_analytics_summary
from groq_client import generate_chat_response


# ==========================================
# PROJECT CONFIGURATION
# ==========================================

BASE_DIR = Path(__file__).resolve().parent

UPLOAD_DIR = BASE_DIR / "uploads"
CHUNKS_DIR = BASE_DIR / "processed_chunks"

UPLOAD_DIR.mkdir(parents=True, exist_ok=True)
CHUNKS_DIR.mkdir(parents=True, exist_ok=True)

ALLOWED_EXTENSIONS = {".pdf", ".docx", ".txt", ".csv"}

ingestion_lock = threading.Lock()


# ==========================================
# PENDING CLARIFICATION STORAGE
# ==========================================

pending_clarifications = {}


# ==========================================
# FILE HASHING AND DUPLICATE DETECTION
# ==========================================

def calculate_file_hash(file_object):

    hasher = hashlib.sha256()

    file_object.seek(0)

    while True:

        data = file_object.read(1024 * 1024)

        if not data:
            break

        hasher.update(data)

    file_object.seek(0)

    return hasher.hexdigest()


def find_existing_duplicate(content_hash):

    collection = get_chroma_collection()

    try:

        matching_records = collection.get(
            where={"content_hash": content_hash},
            limit=1,
            include=["metadatas"]
        )

        if matching_records.get("ids"):

            metadata_list = matching_records.get("metadatas") or []
            metadata = metadata_list[0] if metadata_list else {}

            document_id = metadata.get("document_id")

            if document_id:

                return {
                    "document_id": document_id,
                    "original_filename": metadata.get(
                        "document_name",
                        "Previously indexed document"
                    ),
                    "content_hash": content_hash
                }

    except Exception as error:

        print("ChromaDB hash lookup warning:", str(error))

    if not UPLOAD_DIR.exists():
        return None

    for existing_file in UPLOAD_DIR.iterdir():

        if not existing_file.is_file():
            continue

        existing_document_id = existing_file.stem

        try:

            with existing_file.open("rb") as file:
                existing_hash = calculate_file_hash(file)

        except OSError as error:

            print(
                f"Could not hash {existing_file.name}: {error}"
            )
            continue

        if existing_hash != content_hash:
            continue

        existing_records = collection.get(
            where={"document_id": existing_document_id},
            limit=1,
            include=["metadatas"]
        )

        if existing_records.get("ids"):

            return {
                "document_id": existing_document_id,
                "original_filename": existing_file.name,
                "content_hash": existing_hash
            }

    return None


# ==========================================
# FASTAPI APPLICATION
# ==========================================

app = FastAPI(
    title="AI Knowledge Retrieval Platform",
    description="AI-powered multi-agent knowledge retrieval system",
    version="3.3.0"
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"]
)


# ==========================================
# CUSTOM OPENAPI CONFIGURATION
# ==========================================

def fix_file_schema(schema):

    if isinstance(schema, dict):

        if schema.get("contentMediaType") == "application/octet-stream":
            schema.pop("contentMediaType")
            schema["format"] = "binary"

        for value in schema.values():
            fix_file_schema(value)

    elif isinstance(schema, list):

        for item in schema:
            fix_file_schema(item)


def custom_openapi():

    if app.openapi_schema:
        return app.openapi_schema

    openapi_schema = get_openapi(
        title=app.title,
        version=app.version,
        description=app.description,
        routes=app.routes
    )

    fix_file_schema(openapi_schema)

    app.openapi_schema = openapi_schema

    return app.openapi_schema


app.openapi = custom_openapi


# ==========================================
# REQUEST MODELS
# ==========================================

class QueryRequest(BaseModel):

    question: str
    conversation_id: Optional[str] = None


class ClarificationRequest(BaseModel):

    clarification_id: str
    clarification_response: str


# ==========================================
# DOCUMENT PROCESSING FUNCTIONS
# ==========================================

def save_chunks(processed_data, document_id):

    document_data = {
        "document_id": document_id,
        "original_filename": processed_data["original_filename"],
        "file_type": processed_data["file_type"],
        "total_characters": processed_data["total_characters"],
        "total_chunks": processed_data["total_chunks"],
        "chunk_size": processed_data["chunk_size"],
        "chunk_overlap": processed_data["chunk_overlap"],
        "chunks": processed_data["chunks"]
    }

    json_path = CHUNKS_DIR / f"{document_id}.json"

    with json_path.open("w", encoding="utf-8") as file:

        json.dump(
            document_data,
            file,
            ensure_ascii=False,
            indent=4
        )

    return json_path, document_data


def save_document_embeddings(chunks, json_path):

    embeddings = generate_embeddings(chunks)

    chunk_ids = np.array(
        [chunk["chunk_id"] for chunk in chunks],
        dtype=np.int64
    )

    embedding_path = json_path.with_name(
        json_path.stem + "_embeddings.npz"
    )

    np.savez_compressed(
        embedding_path,
        embeddings=embeddings,
        chunk_ids=chunk_ids,
        model_name=np.array(MODEL_NAME),
        embedding_dimension=np.array(EMBEDDING_DIMENSION)
    )

    return embeddings


# ==========================================
# M2: QUESTION ANSWERING PIPELINE
# ==========================================

def execute_question_pipeline(
    question,
    classification,
    retrieval_output=None
):

    if retrieval_output is None:

        retrieval_output = retrieve_documents(
            question=question,
            classification=classification,
            top_k=5
        )

    print("\nM2.2 Retrieval Status:")
    print(retrieval_output["status"])

    answer_output = generate_answer(
        question=question,
        classification=classification,
        retrieval_output=retrieval_output
    )

    print("\nM2.3 Response Generation:")
    print(answer_output["status"])

    return {

        "status": answer_output["status"],
        "question": question,
        "query_classification": classification,

        "retrieval_summary": {

            "status": retrieval_output["status"],

            "total_retrieved": retrieval_output.get(
                "total_retrieved", 0
            ),

            "total_relevant": retrieval_output.get(
                "total_relevant", 0
            )

        },

        "answer": answer_output["answer"],
        "sources": answer_output["sources"],
        "confidence_score": answer_output["confidence_score"],
        "confidence_label": answer_output["confidence_label"],
        "confidence_note": answer_output.get("confidence_note")

    }


# ==========================================
# CONTEXT-AWARE CLARIFICATION EVALUATION
# ==========================================

def evaluate_context_for_clarification(
    question,
    classification,
    retrieval_output,
    conversation_context=None
):

    if classification.get("routing") != "clarification":

        return {
            "needs_clarification": False,
            "reason": "The query does not require clarification.",
            "clarification_question": None
        }

    if retrieval_output.get("status") != "success":

        return {
            "needs_clarification": False,
            "reason": (
                "No sufficiently relevant document evidence was "
                "retrieved. The system should report insufficient "
                "evidence rather than ask unnecessary questions."
            ),
            "clarification_question": None
        }

    results = retrieval_output.get("results", [])

    if not results:

        return {
            "needs_clarification": False,
            "reason": "No relevant document context is available.",
            "clarification_question": None
        }

    document_context = []

    for index, item in enumerate(results[:5], start=1):

        document_context.append({
            "source_number": index,
            "document_name": item.get(
                "document_name",
                "Unknown document"
            ),
            "chunk_id": item.get("chunk_id"),
            "similarity_score": item.get("similarity_score"),
            "text": item.get("text", "")[:2500]
        })

    prompt = f"""
You are the Context-Aware Clarification Evaluator
of an AI-Based Knowledge Retrieval Platform.

Your task is to decide whether a user's question still
needs clarification AFTER examining the retrieved documents
and previous conversation.

USER QUESTION:
{json.dumps(question)}

QUERY CLASSIFICATION:
{json.dumps(classification, ensure_ascii=False)}

PREVIOUS CONVERSATION:
{conversation_context or "No previous conversation context."}

RETRIEVED DOCUMENT CONTEXT:
{json.dumps(document_context, ensure_ascii=False)}

IMPORTANT DECISION RULES:

1. Do not ask for a company, country, policy name, or other
   information if the retrieved document already establishes
   the required context.

2. If one relevant document clearly identifies the subject
   and provides enough context to interpret the question,
   clarification is NOT required.

3. If multiple documents provide genuinely competing
   interpretations and the intended document cannot be
   determined from the question or conversation, clarification
   MAY be required.

4. A high similarity score alone does not prove that the
   document answers the question. Examine the actual text.

5. If the retrieved text is unrelated or does not contain
   sufficient evidence, do NOT ask the user to clarify a
   missing fact that the documents cannot establish.
   The response-generation agent should report insufficient
   evidence instead.

6. If the question contains an unresolved reference such as
   "that one", "it", or "the other one", use conversation
   context. Ask a clarification only if the intended reference
   remains genuinely unclear.

7. Do not invent document contents or assume facts.

8. Ask at most one short, specific clarification question.

Return ONLY valid JSON:

{{
    "needs_clarification": false,
    "clarification_question": "",
    "reason": "Brief explanation"
}}

If clarification is genuinely required, return true and
provide one targeted question.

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
            max_completion_tokens=512
        )

        cleaned_response = response.strip()

        if cleaned_response.startswith("```"):

            cleaned_response = cleaned_response.replace(
                "```json", ""
            ).replace("```", "").strip()

        evaluation = json.loads(cleaned_response)

        if not isinstance(evaluation, dict):
            raise ValueError("Invalid context evaluation response.")

        needs_clarification = evaluation.get(
            "needs_clarification"
        )

        clarification_question = evaluation.get(
            "clarification_question", ""
        )

        reason = evaluation.get("reason", "")

        if not isinstance(needs_clarification, bool):
            raise ValueError("Invalid clarification decision.")

        if needs_clarification:

            if (
                not isinstance(clarification_question, str)
                or not clarification_question.strip()
            ):
                raise ValueError(
                    "Clarification question is missing."
                )

        if not isinstance(reason, str):
            reason = "Context evaluation completed."

        return {
            "needs_clarification": needs_clarification,
            "clarification_question": (
                clarification_question.strip()
                if isinstance(clarification_question, str)
                else None
            ),
            "reason": reason.strip()
        }

    except Exception as error:

        print(
            "\nContext evaluation warning:",
            str(error)
        )

        document_names = {
            item.get("document_name")
            for item in results
            if item.get("document_name")
        }

        if len(document_names) > 1:

            return {
                "needs_clarification": True,
                "clarification_question": (
                    "Which of the retrieved documents "
                    "are you referring to?"
                ),
                "reason": (
                    "Multiple documents were retrieved, but "
                    "context evaluation could not be completed."
                )
            }

        return {
            "needs_clarification": False,
            "clarification_question": None,
            "reason": (
                "Context evaluation was unavailable. "
                "Proceeding to grounded response generation."
            )
        }


# ==========================================
# PREPARE CLASSIFICATION AFTER RESOLUTION
# ==========================================

def prepare_answer_classification(classification):

    answer_classification = classification.copy()

    if answer_classification.get("routing") == "clarification":

        answer_classification["routing"] = "retrieval"
        answer_classification["clarification_required"] = False
        answer_classification["ambiguity_detected"] = False
        answer_classification["missing_information"] = []

        if answer_classification.get("query_type") == "ambiguous":
            answer_classification["query_type"] = "factual"

        answer_classification["reason"] = (
            "The retrieved document context resolves "
            "the initial ambiguity."
        )

    return answer_classification


# ==========================================
# M4.1: ANALYTICS RECORDING HELPER
# ==========================================

def track_query_analytics(question, classification, result):

    try:

        retrieval_summary = result.get(
            "retrieval_summary", {}
        )

        record_query(
            question=question,
            status=result.get("status"),
            confidence_score=result.get("confidence_score"),
            confidence_label=result.get("confidence_label"),
            query_type=classification.get("query_type"),
            total_retrieved=retrieval_summary.get(
                "total_retrieved", 0
            ),
            total_relevant=retrieval_summary.get(
                "total_relevant", 0
            )
        )

        print("\nM4.1 Query Analytics:")
        print("Query recorded successfully.")

    except Exception as error:

        print(
            "\nAnalytics recording warning:",
            str(error)
        )


# ==========================================
# CONVERSATION MEMORY HELPERS
# ==========================================

def get_or_create_conversation(conversation_id):

    if conversation_id:

        conversation_id = conversation_id.strip()

        if not conversation_id:

            raise HTTPException(
                status_code=400,
                detail="Invalid conversation ID."
            )

        if not conversation_exists(conversation_id):

            raise HTTPException(
                status_code=404,
                detail=(
                    "Conversation not found or expired. "
                    "Please start a new conversation."
                )
            )

        return conversation_id

    return create_conversation()


def save_conversation_message(
    conversation_id,
    role,
    content,
    sources=None
):

    try:

        add_message(
            conversation_id=conversation_id,
            role=role,
            content=content,
            sources=sources
        )

    except Exception as error:

        print(
            "\nConversation memory storage warning:",
            str(error)
        )

        raise


def _reference_text(reference):

    if isinstance(reference, str):
        return reference.strip()

    if isinstance(reference, dict):

        for key in (
            "reference",
            "text",
            "mention",
            "phrase",
            "unresolved_reference"
        ):

            value = reference.get(key)

            if isinstance(value, str) and value.strip():
                return value.strip()

    return ""


def build_unresolved_reference_clarification(
    unresolved_references,
    resolved_references=None
):

    unresolved_phrases = [
        _reference_text(item)
        for item in (unresolved_references or [])
    ]

    unresolved_phrases = [
        phrase for phrase in unresolved_phrases if phrase
    ]

    resolved_entities = []

    for item in (resolved_references or []):

        if isinstance(item, dict):

            entity = item.get("entity")

            if isinstance(entity, str) and entity.strip():
                resolved_entities.append(entity.strip())

    anchor_entity = (
        resolved_entities[-1] if resolved_entities else None
    )

    normalized = " ".join(unresolved_phrases).lower()

    has_comparison_target = any(
        phrase in normalized
        for phrase in (
            "the other planet",
            "other planet",
            "the other one",
            "other one",
            "the latter",
            "the former"
        )
    )

    has_unresolved_subject = any(
        phrase in normalized
        for phrase in (
            "it",
            "its",
            "they",
            "them",
            "their",
            "this one",
            "that one",
            "these",
            "those"
        )
    )

    if has_comparison_target and anchor_entity:

        return {
            "clarification_question": (
                f"Which planet would you like to compare with "
                f"{anchor_entity}?"
            ),
            "reason": (
                "The conversation identifies the first subject, "
                "but the comparison target is not specified."
            )
        }

    if has_comparison_target:

        return {
            "clarification_question": (
                "Which two planets or objects would you like to compare?"
            ),
            "reason": (
                "The comparison does not identify both subjects clearly."
            )
        }

    if has_unresolved_subject and anchor_entity:

        return {
            "clarification_question": (
                f"Are you referring to {anchor_entity}, or to a different "
                f"planet or object?"
            ),
            "reason": (
                "The reference could not be confirmed from the conversation."
            )
        }

    return {
        "clarification_question": (
            "Which person, planet, object, or item are you referring to?"
        ),
        "reason": (
            "The question contains a reference that cannot be safely "
            "resolved from the available conversation."
        )
    }


def make_ambiguous_classification(classification, reason):

    result = dict(classification or {})

    result.update({
        "query_type": "ambiguous",
        "routing": "clarification",
        "clarification_required": True,
        "ambiguity_detected": True,
        "reason": reason
    })

    missing = result.get("missing_information")

    if not isinstance(missing, list):
        result["missing_information"] = []

    return result


# ==========================================
# CLARIFICATION RESPONSE HELPER
# ==========================================

def create_clarification_response(
    question,
    resolved_question,
    classification,
    clarification_output,
    conversation_id,
    is_follow_up=False,
    clarification_id=None
):

    if clarification_id is None:
        clarification_id = str(uuid.uuid4())

    clarification_question = (
        clarification_output["clarification_question"]
    )

    pending_clarifications[clarification_id] = {

        "original_question": question,
        "resolved_question": resolved_question,
        "clarification_history": [],
        "classification": classification,
        "conversation_id": conversation_id

    }

    save_conversation_message(
        conversation_id=conversation_id,
        role="assistant",
        content=clarification_question
    )

    return {

        "status": "clarification_required",
        "question": question,
        "resolved_question": resolved_question,
        "conversation_id": conversation_id,
        "is_follow_up": is_follow_up,
        "clarification_id": clarification_id,

        "clarification_question": clarification_question,

        "clarification_reason": clarification_output["reason"],

        "query_classification": classification,

        "answer": clarification_question,

        "sources": [],
        "confidence_score": 0,
        "confidence_label": "Clarification required"

    }


# ==========================================
# HOME ENDPOINT
# ==========================================

@app.get("/")
async def home():

    return {
        "message": "AI Knowledge Retrieval Platform API is running!"
    }


# ==========================================
# HEALTH CHECK
# ==========================================

@app.get("/health")
async def health_check():

    return {
        "status": "healthy",
        "message": "Backend is running successfully."
    }


# ==========================================
# M4.1: QUERY ANALYTICS API
# ==========================================

@app.get("/analytics")
async def query_analytics():

    try:

        return get_analytics_summary()

    except Exception as error:

        print("\nAnalytics error:", str(error))

        raise HTTPException(
            status_code=500,
            detail="Unable to retrieve query analytics."
        )


# ==========================================
# DOCUMENT UPLOAD AND INGESTION
# ==========================================

@app.post("/upload")
async def upload_documents(files: list[UploadFile] = File(...)):

    if not files:

        raise HTTPException(
            status_code=400,
            detail="Please select at least one document."
        )

    processing_results = []

    for uploaded_file in files:

        original_filename = uploaded_file.filename or ""
        extension = Path(original_filename).suffix.lower()

        if extension not in ALLOWED_EXTENSIONS:

            processing_results.append({

                "original_filename": original_filename,
                "status": "failed",
                "error": "Unsupported file format."

            })

            await uploaded_file.close()
            continue

        document_id = None
        saved_filename = None
        saved_path = None
        json_path = None
        embedding_path = None

        try:

            with ingestion_lock:

                content_hash = calculate_file_hash(
                    uploaded_file.file
                )

                duplicate = find_existing_duplicate(
                    content_hash
                )

                if duplicate:

                    processing_results.append({

                        "document_id": duplicate["document_id"],
                        "original_filename": original_filename,
                        "status": "duplicate",

                        "message": (
                            "Identical document content is already "
                            "indexed. No new chunks were added."
                        )

                    })

                    continue

                document_id = uuid.uuid4().hex

                saved_filename = document_id + extension

                saved_path = UPLOAD_DIR / saved_filename

                with saved_path.open("wb") as destination:

                    shutil.copyfileobj(
                        uploaded_file.file,
                        destination
                    )

                processed_data = process_document(
                    saved_path,
                    original_filename
                )

                json_path, document_data = save_chunks(
                    processed_data,
                    document_id
                )

                embeddings = save_document_embeddings(
                    processed_data["chunks"],
                    json_path
                )

                embedding_path = json_path.with_name(
                    json_path.stem + "_embeddings.npz"
                )

                indexed_chunks = index_document_chunks(
                    document_id=document_id,
                    document_data=document_data,
                    embeddings=embeddings,
                    content_hash=content_hash
                )

                if indexed_chunks != len(processed_data["chunks"]):

                    raise RuntimeError(
                        "Not all document chunks were indexed "
                        "in ChromaDB."
                    )

                processing_results.append({

                    "document_id": document_id,
                    "original_filename": original_filename,
                    "saved_filename": saved_filename,
                    "file_type": extension,
                    "status": "success",
                    "total_characters": processed_data["total_characters"],
                    "total_chunks": processed_data["total_chunks"],
                    "indexed_chunks": indexed_chunks,
                    "chunk_size": processed_data["chunk_size"],
                    "chunk_overlap": processed_data["chunk_overlap"]

                })

        except Exception as error:

            print(
                f"\nUpload failed for {original_filename}: {error}"
            )

            if document_id is not None:

                try:

                    get_chroma_collection().delete(
                        where={"document_id": document_id}
                    )

                except Exception as cleanup_error:

                    print(
                        "ChromaDB cleanup warning:",
                        cleanup_error
                    )

            for path in (
                saved_path,
                json_path,
                embedding_path
            ):

                if path is not None and path.exists():

                    try:
                        path.unlink()

                    except OSError as cleanup_error:

                        print(
                            f"File cleanup warning for {path}: "
                            f"{cleanup_error}"
                        )

            processing_results.append({

                "document_id": document_id,
                "original_filename": original_filename,
                "status": "failed",
                "error": str(error)

            })

        finally:

            await uploaded_file.close()

    return {

        "message": "Document upload and processing completed.",
        "total_files": len(processing_results),
        "upload_folder": str(UPLOAD_DIR),
        "chunks_folder": str(CHUNKS_DIR),
        "vector_database": "ChromaDB",
        "files": processing_results

    }


# ==========================================
# M3.1 + M3.2: QUESTION, MEMORY AND CLARIFICATION
# ==========================================

@app.post("/query")
async def receive_question(request: QueryRequest):

    question = request.question.strip()

    if not question:

        raise HTTPException(
            status_code=400,
            detail="Please enter a valid question."
        )

    try:

        # STEP 1: CREATE OR CONTINUE CONVERSATION

        conversation_id = get_or_create_conversation(
            request.conversation_id
        )

        print("\nM3.2 Conversation ID:")
        print(conversation_id)

        # STEP 2: RESOLVE FOLLOW-UP QUESTION

        memory_output = resolve_follow_up_question(
            question=question,
            conversation_id=conversation_id
        )

        resolved_question = memory_output.get(
            "resolved_question",
            question
        )

        is_follow_up = memory_output.get(
            "is_follow_up",
            False
        )

        unresolved_references = memory_output.get(
            "unresolved_references",
            []
        ) or []

        resolved_references = memory_output.get(
            "resolved_references",
            []
        ) or []

        print("\nM3.2 Memory Output:")
        print(memory_output)

        # Capture previous context before saving the current question.

        previous_context = get_conversation_context(
            conversation_id,
            limit=10
        )

        save_conversation_message(
            conversation_id=conversation_id,
            role="user",
            content=question
        )

        # STEP 3: HANDLE UNRESOLVED REFERENCES

        if unresolved_references:

            clarification_output = build_unresolved_reference_clarification(
                unresolved_references=unresolved_references,
                resolved_references=resolved_references
            )

            classification = make_ambiguous_classification(
                classification={},
                reason=clarification_output["reason"]
            )

            print("\nUnresolved references detected:")
            print(unresolved_references)
            print("Requesting clarification before retrieval.")

            return create_clarification_response(
                question=question,
                resolved_question=resolved_question,
                classification=classification,
                clarification_output=clarification_output,
                conversation_id=conversation_id,
                is_follow_up=is_follow_up
            )

        # STEP 4: CLASSIFY RESOLVED QUESTION

        classification = classify_query(
            resolved_question
        )

        print("\nM2.1 Classification:")
        print(classification)

        # STEP 5: ATTEMPT DOCUMENT RETRIEVAL

        retrieval_output = retrieve_documents(
            question=resolved_question,
            classification=classification,
            top_k=5
        )

        print("\nM2.2 Initial Retrieval:")
        print(retrieval_output["status"])

        # STEP 6: EVALUATE AMBIGUITY USING DOCUMENT CONTEXT

        if classification.get("routing") == "clarification":

            context_evaluation = evaluate_context_for_clarification(
                question=resolved_question,
                classification=classification,
                retrieval_output=retrieval_output,
                conversation_context=previous_context
            )

            print("\nContext Evaluation:")
            print(context_evaluation)

            if context_evaluation["needs_clarification"]:

                clarification_output = {
                    "clarification_question": (
                        context_evaluation["clarification_question"]
                    ),
                    "reason": context_evaluation["reason"]
                }

                return create_clarification_response(
                    question=question,
                    resolved_question=resolved_question,
                    classification=classification,
                    clarification_output=clarification_output,
                    conversation_id=conversation_id,
                    is_follow_up=is_follow_up
                )

        # STEP 7: PREPARE CLASSIFICATION FOR ANSWER GENERATION

        answer_classification = prepare_answer_classification(
            classification
        )

        # STEP 8: EXECUTE RESPONSE GENERATION

        result = execute_question_pipeline(
            resolved_question,
            answer_classification,
            retrieval_output=retrieval_output
        )

        result["original_question"] = question
        result["conversation_id"] = conversation_id
        result["is_follow_up"] = is_follow_up
        result["resolved_question"] = resolved_question

        # STEP 9: RECORD QUERY ANALYTICS

        track_query_analytics(
            resolved_question,
            answer_classification,
            result
        )

        # STEP 10: STORE ASSISTANT RESPONSE

        save_conversation_message(
            conversation_id=conversation_id,
            role="assistant",
            content=result["answer"],
            sources=result.get("sources")
        )

        return result

    except HTTPException:
        raise

    except ValueError as error:

        raise HTTPException(
            status_code=400,
            detail=str(error)
        )

    except Exception as error:

        print("\nMulti-agent pipeline error:", str(error))

        raise HTTPException(
            status_code=500,
            detail=f"Question answering failed: {str(error)}"
        )


# ==========================================
# M3.1 + M3.2: RECEIVE CLARIFICATION RESPONSE
# ==========================================

@app.post("/clarify")
async def receive_clarification(request: ClarificationRequest):

    clarification_id = request.clarification_id.strip()

    clarification_response = (
        request.clarification_response.strip()
    )

    if not clarification_id:

        raise HTTPException(
            status_code=400,
            detail="Clarification ID is required."
        )

    if not clarification_response:

        raise HTTPException(
            status_code=400,
            detail="Please provide a clarification response."
        )

    session = pending_clarifications.get(clarification_id)

    if session is None:

        raise HTTPException(
            status_code=404,
            detail=(
                "Clarification session not found or expired. "
                "Please submit your original question again."
            )
        )

    try:

        conversation_id = session["conversation_id"]

        # STEP 1: STORE USER CLARIFICATION

        session["clarification_history"].append(
            clarification_response
        )

        save_conversation_message(
            conversation_id=conversation_id,
            role="user",
            content=clarification_response
        )

        # STEP 2: BUILD RESOLVED QUESTION

        original_question = session["original_question"]

        clarification_context = "\n".join(
            session["clarification_history"]
        )

        base_question = (
            session.get("resolved_question") or original_question
        )

        resolved_question = (
            f"{base_question}\n"
            f"User clarification: {clarification_context}"
        )

        print("\nM3.1 Resolved Question:")
        print(resolved_question)

        # STEP 3: CLASSIFY UPDATED QUESTION

        classification = classify_query(
            resolved_question
        )

        print("\nUpdated Query Classification:")
        print(classification)

        # STEP 4: RETRIEVE BEFORE DECIDING ON MORE CLARIFICATION

        retrieval_output = retrieve_documents(
            question=resolved_question,
            classification=classification,
            top_k=5
        )

        print("\nUpdated Retrieval Status:")
        print(retrieval_output["status"])

        # STEP 5: EVALUATE WHETHER AMBIGUITY REMAINS

        if classification.get("routing") == "clarification":

            previous_context = get_conversation_context(
                conversation_id,
                limit=10
            )

            context_evaluation = evaluate_context_for_clarification(
                question=resolved_question,
                classification=classification,
                retrieval_output=retrieval_output,
                conversation_context=previous_context
            )

            print("\nUpdated Context Evaluation:")
            print(context_evaluation)

            if context_evaluation["needs_clarification"]:

                clarification_output = {
                    "clarification_question": (
                        context_evaluation["clarification_question"]
                    ),
                    "reason": context_evaluation["reason"]
                }

                session["classification"] = classification
                session["resolved_question"] = resolved_question

                clarification_question = (
                    clarification_output["clarification_question"]
                )

                save_conversation_message(
                    conversation_id=conversation_id,
                    role="assistant",
                    content=clarification_question
                )

                return {

                    "status": "clarification_required",
                    "question": original_question,
                    "conversation_id": conversation_id,
                    "clarification_id": clarification_id,

                    "clarification_question": clarification_question,

                    "clarification_reason": (
                        clarification_output["reason"]
                    ),

                    "query_classification": classification,

                    "answer": clarification_question,

                    "sources": [],
                    "confidence_score": 0,
                    "confidence_label": "Clarification required"

                }

        # STEP 6: PREPARE CLASSIFICATION

        answer_classification = prepare_answer_classification(
            classification
        )

        # STEP 7: GENERATE GROUNDED ANSWER

        result = execute_question_pipeline(
            resolved_question,
            answer_classification,
            retrieval_output=retrieval_output
        )

        result["original_question"] = original_question
        result["clarification_id"] = clarification_id
        result["conversation_id"] = conversation_id
        result["resolved_question"] = resolved_question

        # STEP 8: RECORD ANALYTICS

        track_query_analytics(
            resolved_question,
            answer_classification,
            result
        )

        # STEP 9: STORE ASSISTANT RESPONSE

        save_conversation_message(
            conversation_id=conversation_id,
            role="assistant",
            content=result["answer"],
            sources=result.get("sources")
        )

        pending_clarifications.pop(
            clarification_id,
            None
        )

        return result

    except HTTPException:
        raise

    except ValueError as error:

        raise HTTPException(
            status_code=400,
            detail=str(error)
        )

    except Exception as error:

        print("\nClarification pipeline error:", str(error))

        raise HTTPException(
            status_code=500,
            detail=f"Clarification processing failed: {str(error)}"
        )


# ==========================================
# CONVERSATION HISTORY
# ==========================================

@app.get("/conversation/{conversation_id}")
async def get_conversation(conversation_id: str):

    conversation_id = conversation_id.strip()

    if not conversation_id:

        raise HTTPException(
            status_code=400,
            detail="Conversation ID is required."
        )

    if not conversation_exists(conversation_id):

        raise HTTPException(
            status_code=404,
            detail="Conversation not found or expired."
        )

    history = get_conversation_history(
        conversation_id=conversation_id,
        limit=100
    )

    return {

        "conversation_id": conversation_id,
        "total_messages": len(history),
        "history": history

    }


# ==========================================
# DELETE CONVERSATION
# ==========================================

@app.delete("/conversation/{conversation_id}")
async def delete_conversation(conversation_id: str):

    conversation_id = conversation_id.strip()

    if not conversation_id:

        raise HTTPException(
            status_code=400,
            detail="Conversation ID is required."
        )

    if not conversation_exists(conversation_id):

        raise HTTPException(
            status_code=404,
            detail="Conversation not found or already deleted."
        )

    clear_conversation(conversation_id)

    clarification_ids_to_remove = [

        clarification_id

        for clarification_id, session
        in pending_clarifications.items()

        if session.get("conversation_id") == conversation_id

    ]

    for clarification_id in clarification_ids_to_remove:

        pending_clarifications.pop(
            clarification_id,
            None
        )

    return {

        "status": "success",
        "message": "Conversation history cleared.",
        "conversation_id": conversation_id

    }
