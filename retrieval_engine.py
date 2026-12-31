
from pathlib import Path
import hashlib
import json
import numpy as np
import chromadb

from embedding_generator import (
    load_embedding_model,
    MODEL_NAME,
    EMBEDDING_DIMENSION
)


# --------------------------------------------------
# PROJECT DIRECTORIES AND CONFIGURATION
# --------------------------------------------------

BASE_DIR = Path(__file__).resolve().parent

CHROMA_DIR = BASE_DIR / "chroma_db"
UPLOAD_DIR = BASE_DIR / "uploads"
CHUNKS_DIR = BASE_DIR / "processed_chunks"

COLLECTION_NAME = "knowledge_base"

# Reduced batch size to limit memory usage
BATCH_SIZE = 50

# ChromaDB connection
_client = None
_collection = None


# --------------------------------------------------
# CHROMADB CONNECTION
# --------------------------------------------------

def get_chroma_collection():

    global _client, _collection

    if _collection is None:

        CHROMA_DIR.mkdir(parents=True, exist_ok=True)

        _client = chromadb.PersistentClient(
            path=str(CHROMA_DIR)
        )

        _collection = _client.get_or_create_collection(
            name=COLLECTION_NAME,
            metadata={"hnsw:space": "cosine"}
        )

    return _collection


# --------------------------------------------------
# FILE HASH CALCULATION
# --------------------------------------------------

def calculate_file_hash(file_path):

    hasher = hashlib.sha256()

    with Path(file_path).open("rb") as file:

        for data in iter(
            lambda: file.read(1024 * 1024),
            b""
        ):

            hasher.update(data)

    return hasher.hexdigest()


def get_uploaded_document_hash(document_id):

    if not UPLOAD_DIR.exists():
        return None

    for file_path in UPLOAD_DIR.glob(f"{document_id}.*"):

        if file_path.is_file():

            try:

                return calculate_file_hash(file_path)

            except OSError as error:

                print(
                    f"Could not hash {file_path.name}: {error}"
                )

    return None


def get_document_hash(document_id, hash_cache):

    if not document_id:
        return None

    if document_id not in hash_cache:

        hash_cache[document_id] = (
            get_uploaded_document_hash(document_id)
        )

    return hash_cache[document_id]


# --------------------------------------------------
# QUERY EMBEDDING GENERATION
# --------------------------------------------------

def generate_query_embedding(question):

    question = question.strip()

    if not question:

        raise ValueError(
            "Please enter a valid question."
        )

    model = load_embedding_model()

    print("\nGenerating question embedding...")

    embedding = model.encode(
        [question],
        convert_to_numpy=True,
        normalize_embeddings=True
    )

    embedding = np.asarray(
        embedding,
        dtype=np.float32
    )

    if embedding.shape != (
        1,
        EMBEDDING_DIMENSION
    ):

        raise ValueError(
            f"Unexpected question embedding shape: {embedding.shape}"
        )

    if not np.isfinite(embedding).all():

        raise ValueError(
            "Question embedding contains invalid values."
        )

    return embedding[0]


# --------------------------------------------------
# INDEX DOCUMENT CHUNKS
# --------------------------------------------------

def index_document_chunks(
    document_id,
    document_data,
    embeddings,
    chunk_ids=None,
    content_hash=None
):

    if not document_id:

        raise ValueError(
            "Document ID is required."
        )

    chunks = document_data.get("chunks", [])

    if not chunks:

        raise ValueError(
            "No document chunks were provided."
        )

    embeddings = np.asarray(
        embeddings,
        dtype=np.float32
    )

    expected_count = (
        len(chunks)
        if chunk_ids is None
        else len(chunk_ids)
    )

    if embeddings.shape != (
        expected_count,
        EMBEDDING_DIMENSION
    ):

        raise ValueError(
            f"Invalid embedding shape: {embeddings.shape}"
        )

    if not np.isfinite(embeddings).all():

        raise ValueError(
            "Document embeddings contain invalid values."
        )

    if chunk_ids is None:

        chunk_ids = [
            chunk["chunk_id"]
            for chunk in chunks
        ]

    if len(chunk_ids) != len(embeddings):

        raise ValueError(
            "Number of chunk IDs and embeddings must match."
        )

    chunk_lookup = {
        int(chunk["chunk_id"]): chunk
        for chunk in chunks
    }

    document_name = document_data.get(
        "original_filename",
        "Unknown document"
    )

    file_type = document_data.get(
        "file_type",
        ""
    )

    collection = get_chroma_collection()

    indexed_count = 0

    # Process chunks in smaller batches
    for start in range(
        0,
        len(chunk_ids),
        BATCH_SIZE
    ):

        batch_ids = []
        batch_texts = []
        batch_embeddings = []
        batch_metadatas = []

        end = min(
            start + BATCH_SIZE,
            len(chunk_ids)
        )

        for index in range(start, end):

            chunk_id = int(chunk_ids[index])

            chunk = chunk_lookup.get(chunk_id)

            if chunk is None:
                continue

            chunk_text = chunk.get("text", "")

            if (
                not isinstance(chunk_text, str)
                or not chunk_text.strip()
            ):

                continue

            metadata = {

                "document_id": str(document_id),

                "document_name": str(document_name),

                "chunk_id": chunk_id,

                "file_type": str(file_type)
            }

            if content_hash:

                metadata["content_hash"] = str(
                    content_hash
                )

            for key in (
                "page",
                "page_number",
                "section"
            ):

                value = chunk.get(key)

                if isinstance(
                    value,
                    (str, int, float, bool)
                ):

                    metadata[key] = value

            batch_ids.append(
                f"{document_id}_{chunk_id}"
            )

            batch_texts.append(chunk_text)

            batch_embeddings.append(
                embeddings[index].tolist()
            )

            batch_metadatas.append(metadata)

        if batch_ids:

            collection.upsert(
                ids=batch_ids,
                embeddings=batch_embeddings,
                documents=batch_texts,
                metadatas=batch_metadatas
            )

            indexed_count += len(batch_ids)

    print(
        f"Successfully indexed {indexed_count} chunks "
        f"for document {document_name}."
    )

    return indexed_count


# --------------------------------------------------
# LEGACY DOCUMENT MIGRATION
# --------------------------------------------------

def migrate_legacy_documents():

    collection = get_chroma_collection()

    # Retrieve existing metadata in smaller batches
    existing_document_ids = set()

    total_existing = collection.count()

    for offset in range(
        0,
        total_existing,
        100
    ):

        existing_data = collection.get(
            limit=100,
            offset=offset,
            include=["metadatas"]
        )

        for metadata in (
            existing_data.get("metadatas") or []
        ):

            if (
                metadata
                and metadata.get("document_id")
            ):

                existing_document_ids.add(
                    metadata["document_id"]
                )

    # Check existing processed document files
    if not CHUNKS_DIR.exists():
        return

    json_files = list(
        CHUNKS_DIR.glob("*.json")
    )

    migrated_count = 0

    for json_path in json_files:

        document_id = json_path.stem

        if document_id in existing_document_ids:
            continue

        embeddings_path = json_path.with_name(
            document_id + "_embeddings.npz"
        )

        if not embeddings_path.exists():
            continue

        try:

            with json_path.open(
                "r",
                encoding="utf-8"
            ) as file:

                document_data = json.load(file)

            chunks = document_data.get(
                "chunks",
                []
            )

            if not chunks:
                continue

            with np.load(
                embeddings_path
            ) as saved_data:

                embeddings = np.asarray(
                    saved_data["embeddings"],
                    dtype=np.float32
                )

                chunk_ids = np.asarray(
                    saved_data["chunk_ids"],
                    dtype=np.int64
                )

                saved_model_name = str(
                    saved_data["model_name"].item()
                )

                saved_dimension = int(
                    saved_data["embedding_dimension"].item()
                )

            if saved_model_name != MODEL_NAME:

                print(
                    f"Skipping {json_path.name}: "
                    "embedding model mismatch."
                )

                continue

            if saved_dimension != EMBEDDING_DIMENSION:

                print(
                    f"Skipping {json_path.name}: "
                    "embedding dimension mismatch."
                )

                continue

            if embeddings.shape != (
                len(chunk_ids),
                EMBEDDING_DIMENSION
            ):

                print(
                    f"Skipping {json_path.name}: "
                    "invalid embedding shape."
                )

                continue

            content_hash = get_uploaded_document_hash(
                document_id
            )

            indexed = index_document_chunks(

                document_id=document_id,

                document_data=document_data,

                embeddings=embeddings,

                chunk_ids=chunk_ids,

                content_hash=content_hash
            )

            if indexed:

                migrated_count += 1

                existing_document_ids.add(
                    document_id
                )

        except Exception as error:

            print(
                f"Migration failed for "
                f"{json_path.name}: {error}"
            )

    if migrated_count:

        print(
            f"\nMigrated {migrated_count} "
            "existing document(s) into ChromaDB."
        )


# --------------------------------------------------
# CHUNK IDENTITY AND DUPLICATE DETECTION
# --------------------------------------------------

def create_chunk_identity(
    metadata,
    chunk_text,
    hash_cache
):

    document_id = metadata.get("document_id")

    chunk_id = metadata.get("chunk_id")

    content_hash = metadata.get("content_hash")

    if not content_hash:

        content_hash = get_document_hash(
            document_id,
            hash_cache
        )

    text_hash = hashlib.sha256(
        chunk_text.encode("utf-8")
    ).hexdigest()

    if content_hash:

        return (
            "content",
            content_hash,
            str(chunk_id),
            text_hash
        )

    return (
        "document",
        str(document_id),
        str(chunk_id),
        text_hash
    )


# --------------------------------------------------
# SEMANTIC SEARCH
# --------------------------------------------------

def search_knowledge_base(
    question,
    top_k=3
):

    if (
        not isinstance(question, str)
        or not question.strip()
    ):

        raise ValueError(
            "Question cannot be empty."
        )

    if (
        not isinstance(top_k, int)
        or isinstance(top_k, bool)
        or top_k <= 0
    ):

        raise ValueError(
            "top_k must be a positive integer."
        )

    print("\nConnecting to ChromaDB...")

    collection = get_chroma_collection()

    # Preserve legacy migration functionality
    migrate_legacy_documents()

    total_chunks = collection.count()

    print(
        "Total indexed chunks:",
        total_chunks
    )

    if total_chunks == 0:

        raise FileNotFoundError(
            "No indexed documents found in ChromaDB. "
            "Upload a document first."
        )

    query_embedding = generate_query_embedding(
        question
    )

    # Retrieve a smaller initial candidate set
    candidate_count = min(
        total_chunks,
        max(top_k * 5, 20)
    )

    unique_results = []

    seen_chunks = set()

    hash_cache = {}

    while True:

        search_results = collection.query(

            query_embeddings=[
                query_embedding.tolist()
            ],

            n_results=candidate_count,

            include=[
                "documents",
                "metadatas",
                "distances"
            ]
        )

        documents = (
            search_results["documents"][0] or []
        )

        metadatas = (
            search_results["metadatas"][0] or []
        )

        distances = (
            search_results["distances"][0] or []
        )

        unique_results = []

        seen_chunks = set()

        for text, metadata, distance in zip(
            documents,
            metadatas,
            distances
        ):

            if not metadata:
                continue

            if not isinstance(text, str):
                continue

            if not text.strip():
                continue

            chunk_identity = create_chunk_identity(
                metadata,
                text,
                hash_cache
            )

            if chunk_identity in seen_chunks:
                continue

            seen_chunks.add(chunk_identity)

            similarity_score = (
                1.0 - float(distance)
            )

            unique_results.append({

                "document_id": metadata.get(
                    "document_id"
                ),

                "document_name": metadata.get(
                    "document_name"
                ),

                "chunk_id": metadata.get(
                    "chunk_id"
                ),

                "page": metadata.get(
                    "page_number",
                    metadata.get("page")
                ),

                "section": metadata.get(
                    "section"
                ),

                "similarity_score": similarity_score,

                "text": text
            })

            if len(unique_results) >= top_k:
                break

        if len(unique_results) >= top_k:
            break

        if candidate_count >= total_chunks:
            break

        candidate_count = min(
            total_chunks,
            candidate_count * 2
        )

    print(
        "\nRetrieved candidate chunks:",
        candidate_count
    )

    print(
        "Unique chunks after deduplication:",
        len(unique_results)
    )

    return unique_results


# --------------------------------------------------
# STANDALONE RETRIEVAL TEST
# --------------------------------------------------

if __name__ == "__main__":

    print("\n========================================")

    print(
        "AI KNOWLEDGE RETRIEVAL PLATFORM"
    )

    print(
        "CHROMADB SEMANTIC SEARCH TEST"
    )

    print("========================================")

    question = input(
        "\nEnter your question about the uploaded documents: "
    ).strip()

    try:

        results = search_knowledge_base(
            question,
            top_k=5
        )

        print("\n========================================")

        print("RETRIEVAL RESULTS")

        print("========================================")

        for rank, result in enumerate(
            results,
            start=1
        ):

            print(f"\nResult {rank}")

            print(
                "Document:",
                result["document_name"]
            )

            print(
                "Document ID:",
                result["document_id"]
            )

            print(
                "Chunk ID:",
                result["chunk_id"]
            )

            print(
                "Similarity:",
                round(
                    result["similarity_score"],
                    4
                )
            )

            print(
                "Retrieved text:",
                result["text"]
            )

            print("----------------------------------------")

        print(
            "\nTotal unique results:",
            len(results)
        )

    except Exception as error:

        print(
            "\nRetrieval error:",
            str(error)
        )
