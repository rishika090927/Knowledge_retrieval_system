
# AI-Based Knowledge Retrieval Platform

An intelligent document-based question-answering platform built using Retrieval-Augmented Generation (RAG), Large Language Models, and a multi-agent architecture.

The platform enables users to upload documents, retrieve relevant information, and receive context-aware answers grounded in the uploaded knowledge base.

## Project Overview

The AI-Based Knowledge Retrieval Platform combines semantic search and LLM-powered response generation to provide accurate and context-aware information retrieval.

Instead of relying only on general LLM knowledge, the system retrieves relevant document content and uses it as context for generating answers.

## Key Features

- **Knowledge Base Ingestion:** Upload and process PDF, DOCX, TXT, and CSV documents.
- **Text Extraction and Chunking:** Extract document content and divide it into smaller overlapping chunks.
- **Semantic Embeddings:** Generate vector embeddings using Sentence Transformers.
- **Vector Database:** Store and retrieve document embeddings using ChromaDB.
- **RAG Retrieval Pipeline:** Retrieve and rank relevant document chunks for user queries.
- **Multi-Agent Architecture:** Separate agents for query understanding, retrieval, response generation, clarification, and conversation memory.
- **Grounded Responses:** Generate answers using retrieved document context.
- **Conversation Memory:** Maintain context across multiple interactions.
- **Clarification Support:** Identify ambiguous queries and ask follow-up questions.
- **Voice Interaction:** Support speech input and text-to-speech through browser capabilities.
- **Response Transparency:** Display retrieved sources and relevance information.
- **Analytics Dashboard:** Track query-related activity and system analytics.

## System Architecture

User Query / Document Upload
          |
          v
   Knowledge Base Ingestion
          |
          v
  Document Processing and Chunking
          |
          v
 Sentence Transformer Embeddings
          |
          v
       ChromaDB
          |
          v
    Query Understanding
          |
          v
      Retrieval Agent
          |
          v
   Response Generation Agent
          |
          v
   Grounded Answer with Sources

Clarification and Conversation Memory support multi-turn interactions.

## Technology Stack

### Frontend
- HTML
- CSS
- JavaScript
- Web Speech API

### Backend
- Python
- FastAPI
- Uvicorn

### Artificial Intelligence
- Retrieval-Augmented Generation (RAG)
- Sentence Transformers
- Groq API
- Multi-Agent Architecture

### Vector Database
- ChromaDB

### Document Processing
- PyPDF
- python-docx
- Pandas

## Project Structure

```text
AI-Based-Knowledge-Retrieval-Platform/
│
├── main.py
├── document_processor.py
├── embedding_generator.py
├── retrieval_engine.py
├── groq_client.py
│
├── clarification_agent.py
├── conversation_memory_agent.py
├── retrieval_agent.py
├── query_understanding_agent.py
├── response_generation_agent.py
│
├── analytics.py
│
├── index.html
├── style.css
├── script.js
│
├── requirements.txt
├── .gitignore
└── README.md
```

## Installation and Setup

### 1. Clone the Repository

```bash
git clone https://github.com/rishika090927/AI-Based-Knowledge-Retrieval-Platform.git
cd AI-Based-Knowledge-Retrieval-Platform
```

### 2. Create a Virtual Environment

```bash
python -m venv venv
```

Activate it on Windows:

```bash
venv\Scripts\activate
```

### 3. Install Dependencies

```bash
pip install -r requirements.txt
```

### 4. Configure Environment Variables

Create a `.env` file in the project root:

```env
GROQ_API_KEY=your_groq_api_key
GROQ_MODEL=openai/gpt-oss-20b
```

Replace the placeholder with your actual Groq API key.

Never upload your `.env` file or API key to GitHub.

### 5. Start the Backend

```bash
uvicorn main:app --reload
```

The backend will be available at:

```text
http://127.0.0.1:8000
```

API documentation:

```text
http://127.0.0.1:8000/docs
```

### 6. Start the Frontend

Open a terminal in the project directory and run:

```bash
python -m http.server 5501
```

Open:

```text
http://127.0.0.1:5501
```

## Environment Configuration

The application requires a valid Groq API key to generate LLM responses.

The ChromaDB database and uploaded documents are stored separately from the source code.

For production deployment, configure persistent storage for the vector database and uploaded documents.

## Deployment

The planned deployment architecture is:

- Frontend: Vercel
- Backend: Render
- Vector Database: ChromaDB with persistent storage
- LLM API: Groq

Production environment variables and storage configuration must be configured on the hosting platforms.

## Future Scope

- Enhanced document ingestion capabilities.
- Improved retrieval accuracy and ranking.
- Scalable persistent document storage.
- Further optimization of multi-agent orchestration.
- Improved production monitoring and analytics.

