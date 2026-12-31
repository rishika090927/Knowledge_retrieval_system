
from pathlib import Path
import re
import pandas as pd

from pypdf import PdfReader
from docx import Document


# ==========================================
# DOCUMENT TEXT EXTRACTION
# ==========================================

def extract_pdf(file_path):
    """Extract text from a PDF document."""

    reader = PdfReader(str(file_path))

    if reader.is_encrypted:
        try:
            reader.decrypt("")
        except Exception as error:
            raise ValueError("The PDF is password protected.") from error

    extracted_pages = []

    for page_number, page in enumerate(reader.pages, start=1):
        page_text = page.extract_text() or ""

        if page_text.strip():
            extracted_pages.append(
                f"\n[Page {page_number}]\n{page_text}"
            )

    return "\n".join(extracted_pages)


def extract_docx(file_path):
    """Extract paragraphs and tables from a DOCX document."""

    document = Document(str(file_path))

    extracted_content = []

    for paragraph in document.paragraphs:
        if paragraph.text.strip():
            extracted_content.append(paragraph.text)

    for table in document.tables:
        for row in table.rows:
            row_data = [
                cell.text.strip()
                for cell in row.cells
            ]

            extracted_content.append(" | ".join(row_data))

    return "\n".join(extracted_content)


def extract_txt(file_path):
    """Extract text from a TXT document."""

    return Path(file_path).read_text(
        encoding="utf-8-sig",
        errors="replace"
    )


def extract_csv(file_path):
    """Extract column names and rows from a CSV document."""

    try:
        try:
            dataframe = pd.read_csv(
                file_path,
                encoding="utf-8-sig",
                dtype=str
            )
        except UnicodeDecodeError:
            dataframe = pd.read_csv(
                file_path,
                encoding="cp1252",
                dtype=str
            )

        dataframe = dataframe.fillna("")

        if dataframe.empty:
            return ""

        return dataframe.to_string(index=False)

    except Exception as error:
        raise ValueError(
            f"Could not process CSV document: {error}"
        ) from error


# ==========================================
# TEXT NORMALIZATION
# ==========================================

def normalize_text(text):
    """Clean extracted text without removing paragraph boundaries."""

    if not text:
        return ""

    text = text.replace("\x00", "")

    text = text.replace("\r\n", "\n")
    text = text.replace("\r", "\n")

    text = re.sub(r"[ \t]+", " ", text)

    text = re.sub(r"\n{3,}", "\n\n", text)

    return text.strip()


# ==========================================
# TEXT CHUNKING
# ==========================================

def split_into_chunks(text, chunk_size=1000, overlap=200):
    """
    Divide text into smaller overlapping chunks.

    chunk_size: Maximum approximate characters per chunk.
    overlap: Number of characters shared between chunks.
    """

    if chunk_size <= 0:
        raise ValueError("Chunk size must be greater than zero.")

    if overlap < 0 or overlap >= chunk_size:
        raise ValueError(
            "Overlap must be non-negative and smaller than chunk size."
        )

    text = normalize_text(text)

    if not text:
        return []

    chunks = []
    start = 0
    text_length = len(text)

    while start < text_length:

        end = min(start + chunk_size, text_length)

        if end < text_length:

            # Prefer splitting at a word boundary.
            split_position = text.rfind(" ", start, end)

            # Avoid creating excessively small chunks.
            if split_position > start + int(chunk_size * 0.6):
                end = split_position

        chunk_text = text[start:end].strip()

        if chunk_text:
            chunks.append({
                "chunk_id": len(chunks) + 1,
                "text": chunk_text,
                "start_character": start,
                "end_character": end
            })

        if end >= text_length:
            break

        next_start = max(start + 1, end - overlap)

        start = next_start

    return chunks


# ==========================================
# MAIN DOCUMENT PROCESSOR
# ==========================================

def process_document(file_path, original_filename):
    """
    Extract text and generate chunks from a document.

    Supports PDF, DOCX, TXT and CSV.
    """

    file_path = Path(file_path)

    if not file_path.exists():
        raise FileNotFoundError(
            f"Document not found: {file_path}"
        )

    extension = file_path.suffix.lower()

    extraction_functions = {
        ".pdf": extract_pdf,
        ".docx": extract_docx,
        ".txt": extract_txt,
        ".csv": extract_csv
    }

    if extension not in extraction_functions:
        raise ValueError(
            f"Unsupported document format: {extension}"
        )

    # Extract document text.
    extracted_text = extraction_functions[extension](file_path)

    # Normalize extracted text.
    cleaned_text = normalize_text(extracted_text)

    if not cleaned_text:
        raise ValueError(
            "No readable text was extracted. "
            "The document may be empty or scanned."
        )

    # Generate overlapping chunks.
    chunks = split_into_chunks(
        cleaned_text,
        chunk_size=1000,
        overlap=200
    )

    if not chunks:
        raise ValueError("No text chunks could be generated.")

    # Return document processing information.
    return {
        "original_filename": original_filename,
        "file_type": extension,
        "total_characters": len(cleaned_text),
        "total_chunks": len(chunks),
        "chunk_size": 1000,
        "chunk_overlap": 200,
        "chunks": chunks
    }
