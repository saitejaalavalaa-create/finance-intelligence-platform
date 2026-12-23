
# Financial Intelligence AI Platform

## Project Overview

A local AI-powered financial intelligence platform
that analyzes financial documents, answers financial
questions, generates executive reports, and supports
human approval through LangGraph workflows.

This is an independent learning and portfolio project
using synthetic examples and publicly available
financial documents.

## Business Problem

Financial analysts spend considerable time reviewing
annual reports, extracting financial metrics,
identifying business drivers, and preparing summaries.

This platform demonstrates how document intelligence,
deterministic financial calculations, retrieval-augmented
generation, and workflow orchestration can support
these activities.

## Implemented Features

- PDF ingestion and document extraction
- Structured financial data extraction
- Revenue growth and profitability calculations
- Token-aware document chunking
- Semantic search using FAISS
- BM25 keyword search
- Hybrid retrieval using Reciprocal Rank Fusion
- Cross-encoder reranking
- Evidence-based question answering
- Citation ID validation
- LangChain-based query routing
- LangGraph workflow orchestration
- Executive financial report generation
- Human-in-the-loop approval and rejection

## Technology Stack

- Python 3.14
- PyPDF
- NumPy
- FAISS
- Sentence Transformers
- LangChain
- LangGraph
- Ollama
- Qwen 2.5 1.5B

## Architecture

```mermaid
flowchart TD
    A[Financial Documents] --> B[Document Ingestion]
    B --> C[Structured Financial Records]
    B --> D[Document Chunking]
    D --> E[Embeddings]
    E --> F[FAISS Vector Index]
    C --> G[Financial Extraction]
    G --> H[Financial Analysis]
    H --> I[Business Intelligence]
    F --> I
    I --> J[Executive Summary]
    J --> K[Human Review]
    K -->|Approve| L[Approved Report State]
    K -->|Reject| M[Cancel Finalization]
```

## Local Setup

Clone the repository:

```bash
git clone https://github.com/saitejaalavalaa-create/finance-intelligence-platform.git
cd finance-intelligence-platform
```

Create a virtual environment on Windows:

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
```

Install Python dependencies:

```bash
python -m pip install -r requirements.txt
```

## Ollama Setup

Install Ollama from:

https://ollama.com/download

Download the required local language model:

```bash
ollama pull qwen2.5:1.5b
```

Ensure Ollama is running locally on port 11434.

## Financial Document Setup

Obtain the Microsoft fiscal year 2026 annual report
from Microsoft's official investor relations website.

Create a local data directory and save the report as:

data/microsoft_2026.pdf

The current extraction implementation expects the
specific document layout used during development.

Source PDFs and generated data artifacts are excluded
from version control.

## Generate Financial Data and Vector Index

Execute the following commands from the project root:

```bash
python document_profile.py
python microsoft_ingestion.py
python microsoft_embeddings.py
```

These scripts generate the structured financial records,
document chunks, and FAISS vector index.

## Run Financial Question Answering

```bash
python langgraph_assistant.py
```

Example questions:

- What factors contributed to Microsoft revenue growth?
- What was the revenue growth from 2025 to 2026?
- What was the operating margin in 2026?

## Generate an Executive Financial Report

```bash
python financial_report_workflow.py
```

The workflow performs:

1. Financial extraction
2. Financial analysis
3. Business intelligence research
4. Executive summary generation
5. Human approval or rejection

Enter approve or reject when prompted.

## Evaluation

The prototype includes manual functional testing,
retrieval evaluation, citation ID validation,
workflow interruption, approval, and rejection tests.

The retrieval evaluation currently uses a limited
manually labeled example and is not a comprehensive
accuracy benchmark.

## Current Limitations

- Microsoft-specific financial document processing
- Limited evaluation dataset
- Local language model limitations
- In-memory workflow checkpoints
- Citation ID validation does not guarantee factual accuracy
- No production authentication or authorization
- No persistent audit logging
- No approved PDF export
- No production deployment

## Development Roadmap

- [x] FIN-101: Financial data foundations
- [x] FIN-102: Advanced RAG and document intelligence
- [x] FIN-103: Agent workflows and human approval
- [ ] FIN-104: FastAPI backend
- [ ] FIN-105: Persistent state and sessions
- [ ] FIN-106: Financial dashboard and UI
- [ ] FIN-107: Approved PDF report generation
- [ ] FIN-108: Authentication and authorization
- [ ] FIN-109: Docker and automated testing
- [ ] FIN-110: Cloud deployment, monitoring and CI/CD

## Author

Sai Teja Alavala

Independent AI engineering portfolio project.
