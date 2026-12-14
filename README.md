# Enterprise RAG: Permission-Aware Hybrid Retrieval and QA

A local, permission-aware Retrieval-Augmented Generation (RAG) system for enterprise documents. The project combines dense vector retrieval, BM25 keyword search, Reciprocal Rank Fusion (RRF), role-based access control, and locally hosted LLM-based question answering.

The system is designed to retrieve relevant information while enforcing document permissions before retrieved content reaches the language model.

## Key Features

- **Document ingestion:** Processes Markdown, TXT, PDF, and DOCX documents.
- **Structure-aware chunking:** Preserves document headings and metadata.
- **Local embeddings:** Uses Sentence Transformers with `all-MiniLM-L6-v2`.
- **Vector database:** Persistent ChromaDB storage.
- **Dense retrieval:** Semantic similarity search.
- **BM25 retrieval:** Keyword-based document search.
- **Hybrid retrieval:** Combines dense and BM25 rankings using Reciprocal Rank Fusion.
- **Role-based access control:** Filters documents according to user roles and access policies.
- **Local LLM:** Uses Ollama with Qwen3 4B Instruct.
- **Grounded question answering:** Generates answers using authorized retrieved context.
- **Citation validation:** Associates generated citations with retrieved source chunks.
- **Audit tracing:** Records retrieval, citations, grounding status, and latency.
- **Evaluation:** Includes QA evaluation and retrieval benchmarking.

## Architecture

```mermaid
flowchart TD
    A[Enterprise Documents] --> B[Document Loader]
    B --> C[Structure-Aware Chunking]
    C --> D[Metadata and Access Rules]
    D --> E[Local Embeddings]
    E --> F[(ChromaDB)]

    G[User Question and Role] --> H[Permission Validation]
    H --> I[Dense Retrieval]
    H --> J[BM25 Retrieval]
    F --> I
    F --> J

    I --> K[Reciprocal Rank Fusion]
    J --> K
    K --> L[Authorization Validation]
    L --> M[Context and Prompt Construction]
    M --> N[Ollama: Qwen3 4B Instruct]
    N --> O[Answer and Citations]
    O --> P[Trace Logging and Evaluation]
```

## Technology Stack

| Component           | Technology             |
| ------------------- | ---------------------- |
| Language            | Python 3.14            |
| Embeddings          | Sentence Transformers  |
| Embedding model     | all-MiniLM-L6-v2       |
| Vector database     | ChromaDB               |
| Keyword retrieval   | BM25                   |
| Hybrid ranking      | Reciprocal Rank Fusion |
| Local LLM           | Ollama                 |
| LLM model           | Qwen3 4B Instruct      |
| Document processing | PyMuPDF, python-docx   |
| Configuration       | python-dotenv          |
| Testing             | pytest                 |

## Project Structure

```text
enterprise-rag/
├── data/
│   ├── access_rules.json
│   └── DATASET_INFO.json
├── evals/
│   ├── qa_evaluation.json
│   ├── qa_evaluation_results.json
│   ├── retrieval_benchmark.json
│   ├── retrieval_benchmark_results.json
│   ├── run_qa_evaluation.py
│   └── retrieval_benchmark.py
├── notebooks/
│   └── phase1_inspection.ipynb
├── scripts/
│   └── ingest_documents.py
├── src/
│   ├── bm25_retriever.py
│   ├── chunking.py
│   ├── document_loader.py
│   ├── embeddings.py
│   ├── hybrid_search.py
│   ├── permissions.py
│   ├── qa_engine.py
│   ├── rag_pipeline.py
│   └── retrieval.py
├── traces/
├── config.py
├── main.py
├── requirements.txt
├── .env.example
└── README.md
```

## Requirements

- Windows 10/11
- Python 3.14
- Git
- VS Code (recommended)
- Ollama
- Sufficient RAM and disk space for local embeddings and LLM execution

A GPU can improve local model inference, but performance depends on available VRAM and model configuration.

## Installation and Setup

### 1. Clone the repository

```bash
git clone <YOUR_GITHUB_REPOSITORY_URL>
cd enterprise-rag
```

### 2. Create and activate a virtual environment

For Git Bash on Windows:

```bash
python -m venv .venv
source .venv/Scripts/activate
```

### 3. Install dependencies

```bash
python -m pip install --upgrade pip
pip install -r requirements.txt
```

### 4. Configure environment variables

Copy the example configuration:

```bash
cp .env.example .env
```

Configure `.env`:

```dotenv
PROJECT_ROOT=D:/enterprise-rag
OLLAMA_HOST=http://localhost:11434
OLLAMA_MODEL=qwen3:4b-instruct
EMBEDDING_MODEL=sentence-transformers/all-MiniLM-L6-v2
CHROMA_COLLECTION=company_docs
TOP_K=5
```

Update `PROJECT_ROOT` to match your local project directory.

### 5. Install and start Ollama

Install Ollama, then download the model:

```bash
ollama pull qwen3:4b-instruct
```

Ensure the Ollama service is running before executing question-answering tasks.

The embedding model is downloaded automatically the first time it is loaded. Internet access is required for the initial download.

## Dataset

The project uses a synthetic enterprise dataset containing **30 documents** across four departments:

- Engineering
- Finance
- Human Resources
- Legal

The documents include Markdown, TXT, PDF, and DOCX formats.

The dataset contains fictional company information and is intended for development and evaluation, not as a representation of a real organization's records.

Access policies are defined in:

```text
data/access_rules.json
```

The policies specify document classifications and the roles authorized to access each document.

## Running the Project

### 1. Ingest documents

```bash
python main.py
```

This loads the synthetic enterprise documents, generates chunks and embeddings, and stores them in ChromaDB.

**Note:** The ingestion command uses `reset=True`, so it rebuilds the collection when executed.

Expected output:

- Documents processed: 30
- Chunks created: 80
- Collection: `company_docs`

### 2. Start the interactive QA engine

Ensure Ollama is running and the configured model is available.

```bash
python -m src.qa_engine
```

The application prompts for a question and user role.

Supported roles:

- `intern`
- `employee`
- `finance_manager`
- `executive`

The system retrieves authorized document chunks, generates an answer using the local LLM, and returns citations and trace information.

### 3. Run QA evaluation

```bash
python -m evals.run_qa_evaluation
```

### 4. Run retrieval benchmarking

```bash
python -m evals.retrieval_benchmark
```

### 5. Run tests

```bash
python -m pytest -q
```

## Security and Access Control

The system implements role-based document access control.

Supported roles:

- `intern`
- `employee`
- `finance_manager`
- `executive`

Each document chunk contains access-related metadata, including:

- Document ID
- Classification
- Allowed roles
- Department
- Source path
- Heading information

### Permission enforcement

1. Validate the requested user role.
2. Apply role-based filtering during retrieval.
3. Independently validate retrieved chunk permissions.
4. Construct the LLM context only from authorized chunks.
5. Refuse to answer when suitable authorized evidence is unavailable.

The system follows a **deny-by-default** approach. Missing or malformed access rules result in restricted access rather than unrestricted retrieval.

## Evaluation Results

### QA Evaluation

The evaluation dataset contains 30 questions:

- 18 answerable questions
- 6 permission-related questions
- 6 unanswerable questions

Latest recorded evaluation:

| Metric                        |       Result |
| ----------------------------- | -----------: |
| Total questions               |           30 |
| Overall behavior accuracy     |        93.3% |
| Answerable behavior accuracy  |        88.9% |
| Refusal accuracy              |         100% |
| Expected source hit rate      |        88.9% |
| Citation precision            |        86.1% |
| Measured permission leak rate |         0.0% |
| Grounded answer rate          |        53.3% |
| Median latency                | 4.59 seconds |
| P95 latency                   | 7.69 seconds |

**Evaluation notes:** The latest run passed 28 of 30 questions. Two answerable questions were incorrectly classified as refusals. The measured permission leak rate applies to the restricted document IDs covered by the evaluation cases; it should not be interpreted as proof of security against every possible attack or access-control failure.

### Retrieval Benchmark

Eight provisional benchmark queries were used to compare retrieval methods.

| Metric      | Dense |  BM25 | Hybrid |
| ----------- | ----: | ----: | -----: |
| Precision@5 | 0.400 | 0.325 |  0.400 |
| Recall@5    | 0.938 | 0.750 |  0.938 |
| MRR         | 0.938 | 0.938 |  0.938 |
| Hit Rate@5  | 1.000 | 1.000 |  1.000 |

Hybrid retrieval matched dense retrieval on this benchmark. The results demonstrate the implementation of hybrid retrieval, but do not establish that it outperforms dense retrieval. A larger benchmark is needed to make that comparison reliably.

## Observability and Tracing

Question-answering interactions are recorded in JSONL traces.

Trace information includes:

- User query and role
- Retrieved chunks and rankings
- Prompt context
- Generated answer
- Citation information
- Grounding status
- Response latency

Trace files are intended for local evaluation and debugging. Do not commit real enterprise queries or sensitive trace data to a public repository.

## Current Limitations and Future Improvements

- Improve answerable-question accuracy and refusal classification.
- Expand the retrieval benchmark beyond the initial eight queries.
- Evaluate additional embedding and reranking models.
- Improve citation precision and answer grounding.
- Add broader adversarial access-control testing.
- Explore production deployment, authentication, and multi-user support.

## Disclaimer

This is an experimental local enterprise RAG implementation using synthetic documents. It is not a production-certified enterprise security system. Production use would require additional authentication, authorization, audit, privacy, and security validation.
# enterprise-rag
