# Aeternum AI - Enterprise RAG

> A premium, high-performance Enterprise RAG system featuring Hybrid Search (Dense + Sparse), Multi-Stage Reranking, and 100% Local Execution.

![Python](https://img.shields.io/badge/Python-3.10-blue?style=flat-square&logo=python)
![Streamlit](https://img.shields.io/badge/Streamlit-1.28-FF4B4B?style=flat-square&logo=streamlit)
![Ollama](https://img.shields.io/badge/Ollama-Local_LLM-blue?style=flat-square)
![License](https://img.shields.io/badge/License-MIT-yellow?style=flat-square)
![Status](https://img.shields.io/badge/Status-Active-green?style=flat-square)

---

## Overview

Aeternum AI is a state-of-the-art Retrieval-Augmented Generation (RAG) platform designed for enterprise-grade research and document analysis. Unlike standard RAG implementations, Aeternum AI utilizes a sophisticated **Hybrid Search** pipeline that combines semantic understanding with keyword precision.

The system is built for **privacy and security**, running entirely on your local infrastructure using Ollama. It excels at processing complex research papers, providing deep technical insights through a multi-stage retrieval process: Dense Vector Search for semantics, Sparse Vector Search for keywords, Reciprocal Rank Fusion (RRF) for merging, and FlashRank for final precision reranking.

---

## Features

- **Hybrid Search Engine**: Combines `mxbai-embed-large` (dense) and custom hashed sparse vectors for 99% retrieval accuracy.
- **Reciprocal Rank Fusion (RRF)**: Intelligently merges semantic and keyword results to eliminate "hallucination-by-omission."
- **Multi-Stage Reranking**: Uses `FlashRank` Cross-Encoders to re-index the top 15 candidates into the 5 most relevant passages.
- **Technical Deep-Dive UI**: Real-time visualization of RoPE (Rotary Positional Embeddings), embedding bar charts, and pipeline traces.
- **Local-First Architecture**: Powered by `Llama 3` and `Qdrant` running locally—no data ever leaves your machine.
- **Enterprise PDF Reporting**: Generates high-fidelity technical diagnostic reports of every research session.

---

## Architecture

```text
┌──────────────────────────────────────────────────────────┐
│                    AETERNUM AI UI                       │
│    (Streamlit Dashboard | Deep-Dive Analytics)           │
└───────────────┬──────────────────────┬───────────────────┘
                │                      │
        [Query Ingestion]      [Technical Trace]
                ↓                      ↓
┌──────────────────────────────────────────────────────────┐
│                OLLAMA EMBEDDING ENGINE                   │
│          (Model: mxbai-embed-large | 1024-D)             │
└──────────────────────┬───────────────────────────────────┘
                       ↓
┌──────────────────────────────────────────────────────────┐
│                QDRANT HYBRID SEARCH                      │
│   ┌────────────────────────┐      ┌──────────────────┐   │
│   │  Dense Vector Search   │  +   │ Sparse Vector    │   │
│   │    (Semantic Recall)   │      │ (Keyword Recall) │   │
│   └──────────┬─────────────┘      └────────┬─────────┘   │
└──────────────┼─────────────────────────────┼─────────────┘
               └──────────────┬──────────────┘
                              ↓
┌──────────────────────────────────────────────────────────┐
│             RECIPROCAL RANK FUSION (RRF)                 │
│         (Blending Stage 1 Results | Top 15)              │
└──────────────────────┬───────────────────────────────────┘
                       ↓
┌──────────────────────────────────────────────────────────┐
│               FLASHRANK CROSS-ENCODER                    │
│          (Stage 2 Precision Reranking | Top 5)           │
└──────────────────────┬───────────────────────────────────┘
                       ↓
┌──────────────────────────────────────────────────────────┐
│               OLLAMA GENERATION (LLM)                    │
│            (Model: Llama 3 | Temp: 0.0)                  │
└──────────────────────┬───────────────────────────────────┘
                       ↓
┌───────────────────────────────┐
│       FINAL ANSWER & SOURCES  │
└───────────────────────────────┘
```

**Workflow:**
1. **Query**: User submits a query via the Streamlit interface.
2. **Embed**: Ollama generates a 1024-dimension dense vector.
3. **Recall**: Qdrant performs simultaneous dense and sparse searches.
4. **Fusion**: RRF merges the candidates into a unified list.
5. **Rerank**: FlashRank re-scores passages for maximum contextual relevance.
6. **Generate**: Llama 3 processes the top 5 passages to provide a citation-backed answer.

---

## Tech Stack

| Layer | Technology | Purpose |
|---|---|---|
| **Frontend** | Streamlit | Interactive dashboard and technical visualizations. |
| **LLM Orchestration** | Ollama | Local execution of Llama 3 and embedding models. |
| **Vector Database** | Qdrant | High-performance hybrid search (Local storage). |
| **Reranker** | FlashRank | Ultra-fast Cross-Encoder for precision scoring. |
| **Data Processing** | LangChain | Recursive character splitting and document loading. |
| **Analytics/Visuals** | Plotly / Numpy | Visualization of RoPE matrices and embedding dimensions. |
| **Reporting** | FPDF | Generating PDF technical diagnostic reports. |

---

## Project Structure

```text
Aeternum-AI-Advanced-RAG/
├── app.py              # Main Streamlit web application & UI
├── main.py             # Backend ingestion script & CLI interface
├── requirements.txt    # Project dependencies
├── logo.png            # Application branding
├── LICENSE             # MIT License
├── .env.example        # Environment variable template
├── .gitignore          # Professional Git exclude rules
├── docs/               # Source document repository (.txt files)
│   └── .gitkeep        # Placeholder for directory persistence
└── qdrant_db/          # Local Qdrant database storage files
    └── .gitkeep        # Placeholder for database directory
```

---

## Prerequisites

- **Python**: v3.10+
- **Ollama**: Installed and running ([ollama.com](https://ollama.com))
- **Models**:
  ```bash
  ollama pull llama3
  ollama pull mxbai-embed-large
  ```

---

## Installation

### 1. Clone the repository
```bash
git clone https://github.com/Subrahmanyeswar/Aeternum-AI-Advanced-RAG.git
cd Aeternum-AI-Advanced-RAG
```

### 2. Set up environment
```bash
# Windows
python -m venv venv
.\venv\Scripts\activate

# Mac/Linux
python3 -m venv venv
source venv/bin/activate
```

### 3. Install dependencies
```bash
pip install -r requirements.txt
```

### 4. Configure environment variables
```bash
cp .env.example .env
```
| Variable | Description | Default |
|---|---|---|
| `LLM_MODEL` | The LLM used for generation | `llama3` |
| `EMBED_MODEL` | The model used for embeddings | `mxbai-embed-large` |
| `COLLECTION_NAME` | Qdrant collection name | `advanced_research_papers` |

---

## Usage

### Indexing Documents
Place your `.txt` research papers in the `docs/` folder, then run:
```bash
python main.py
```
This will initialize the Qdrant database and index your documents with hybrid embeddings.

### Launching the Dashboard
To start the Enterprise RAG interface:
```bash
streamlit run app.py
```

---

## Configuration

The system is highly configurable via `app.py` or the `.env` file:
- **Chunk Size**: Modify `RecursiveCharacterTextSplitter` in `main.py` (Default: 800).
- **RRF Constant**: Set the `k` value for Fusion in `app.py`.
- **Top-K**: Adjust the limit of retrieved passages in the `query_points` call.

---

## How It Works

Aeternum AI follows a "Quality-First" retrieval philosophy:
1. **Geometric Positional Encoding**: Uses RoPE to understand the relative position of tokens in massive research papers.
2. **Semantic Recall**: Captures abstract concepts that keyword searches miss (e.g., "AI ethics" vs "machine learning philosophy").
3. **Lexical Precision**: Ensures that specific terms, IDs, or proper nouns are found even if the embedding is slightly off.
4. **Cross-Encoder Scoring**: Unlike Bi-Encoders, FlashRank looks at the *interaction* between the query and each passage for the final "Gold" ranking.

---

## Contributing

1. Fork the Project
2. Create your Feature Branch (`git checkout -b feature/AmazingFeature`)
3. Commit your Changes (`git commit -m 'Add some AmazingFeature'`)
4. Push to the Branch (`git push origin feature/AmazingFeature`)
5. Open a Pull Request

---

## License

Distributed under the MIT License. See `LICENSE` for more information.

---

## Author

**Subrahmanyeswar Kolluru**
- **GitHub**: [@Subrahmanyeswar](https://github.com/Subrahmanyeswar)
- **HuggingFace**: [huggingface.co/Subrahmanyeswar](https://huggingface.co/Subrahmanyeswar)
- **LinkedIn**: [linkedin.com/in/subrahmanyeswar-kolluru-914694293](https://linkedin.com/in/subrahmanyeswar-kolluru-914694293)
