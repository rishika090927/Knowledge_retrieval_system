from pathlib import Path
import json
import numpy as np


# ==========================================
# CONFIGURATION
# ==========================================

BASE_DIR = Path(__file__).resolve().parent

CHUNKS_DIR = BASE_DIR / "processed_chunks"

MODEL_NAME = "all-MiniLM-L6-v2"

EMBEDDING_DIMENSION = 384

# Keep the model unloaded until embeddings are needed.
_model = None

# Process fewer chunks at a time to reduce peak memory.
BATCH_SIZE = 16


# ==========================================
# LOAD SENTENCE TRANSFORMER MODEL
# ==========================================

def load_embedding_model():

    global _model

    if _model is None:

        print("\nLoading Sentence Transformer model...")

        # Import only when the model is actually required.
        from sentence_transformers import SentenceTransformer

        # Explicitly use CPU.
        _model = SentenceTransformer(
            MODEL_NAME,
            device="cpu"
        )

        print("Embedding model loaded successfully!")

    return _model


# ==========================================
# GENERATE EMBEDDINGS
# ==========================================

def generate_embeddings(chunks):

    if not chunks:
        raise ValueError("No document chunks were provided.")

    texts = []

    for chunk in chunks:

        chunk_text = chunk.get("text", "")

        if not isinstance(chunk_text, str) or not chunk_text.strip():

            raise ValueError(
                f"Invalid or empty text in chunk: {chunk.get('chunk_id')}"
            )

        texts.append(chunk_text)

    model = load_embedding_model()

    print("\nGenerating embeddings...")

    embeddings = model.encode(
        texts,
        batch_size=BATCH_SIZE,
        convert_to_numpy=True,
        normalize_embeddings=True,
        show_progress_bar=True,
        device="cpu"
    )

    embeddings = np.asarray(
        embeddings,
        dtype=np.float32
    )

    if embeddings.shape != (
        len(chunks),
        EMBEDDING_DIMENSION
    ):

        raise ValueError(
            f"Unexpected embedding dimensions: {embeddings.shape}"
        )

    print("Embedding generation completed!")

    return embeddings


# ==========================================
# GENERATE AND SAVE EMBEDDINGS FROM JSON
# ==========================================

def generate_embeddings_from_json(json_path):

    json_path = Path(json_path)

    if not json_path.exists():

        raise FileNotFoundError(
            f"Chunk JSON file not found: {json_path}"
        )

    with json_path.open("r", encoding="utf-8") as file:

        document_data = json.load(file)

    chunks = document_data.get("chunks", [])

    if not chunks:

        raise ValueError(
            "The JSON file does not contain any document chunks."
        )

    # Generate numerical vectors.
    embeddings = generate_embeddings(chunks)

    # Preserve chunk IDs for later metadata association.
    chunk_ids = np.array(
        [chunk["chunk_id"] for chunk in chunks],
        dtype=np.int64
    )

    # Save embeddings alongside the original JSON.
    output_path = json_path.with_name(
        json_path.stem + "_embeddings.npz"
    )

    np.savez_compressed(
        output_path,
        embeddings=embeddings,
        chunk_ids=chunk_ids,
        model_name=np.array(MODEL_NAME),
        embedding_dimension=np.array(EMBEDDING_DIMENSION)
    )

    print("\n========================================")
    print("EMBEDDING GENERATION SUMMARY")
    print("========================================")

    print("Document:", document_data.get("original_filename"))
    print("Total chunks:", len(chunks))
    print("Embedding model:", MODEL_NAME)
    print("Embedding dimension:", EMBEDDING_DIMENSION)
    print("Embedding shape:", embeddings.shape)
    print("Saved file:", output_path)

    print("========================================\n")

    return {
        "document_id": document_data.get("document_id"),
        "total_chunks": len(chunks),
        "embedding_dimension": EMBEDDING_DIMENSION,
        "embeddings": embeddings,
        "output_path": output_path
    }


# ==========================================
# MAIN TESTING FUNCTION
# ==========================================

if __name__ == "__main__":

    if not CHUNKS_DIR.exists():

        raise FileNotFoundError(
            "The processed_chunks folder does not exist."
        )

    json_files = list(CHUNKS_DIR.glob("*.json"))

    if not json_files:

        raise FileNotFoundError(
            "No processed document JSON files were found. "
            "Upload a PDF first."
        )

    # Select the most recently created document JSON.
    latest_json = max(
        json_files,
        key=lambda path: path.stat().st_mtime
    )

    print("\nSelected document:", latest_json.name)

    generate_embeddings_from_json(latest_json)