# ⚡ LangSmith — GenAI Engineering Lab

<p align="center">
  <img src="https://img.shields.io/badge/Python-3.12-3776AB?style=for-the-badge&logo=python&logoColor=white" />
  <img src="https://img.shields.io/badge/LangChain-0.3-1C3C3C?style=for-the-badge&logo=chainlink&logoColor=white" />
  <img src="https://img.shields.io/badge/LangGraph-Workflows-FF6B35?style=for-the-badge" />
  <img src="https://img.shields.io/badge/LangSmith-Observability-7B61FF?style=for-the-badge" />
  <img src="https://img.shields.io/badge/Groq-LLM%20Inference-F55036?style=for-the-badge" />
  <img src="https://img.shields.io/badge/FAISS-Vector%20Search-00A67E?style=for-the-badge" />
</p>

<p align="center">
  <b>From LLM calls to intelligent, observable AI systems.</b>
  <br/>
  Exploring the engineering behind modern Generative AI applications.
</p>

---

## 🧠 About The Project

**LangSmith — GenAI Engineering Lab** is a hands-on collection of Python implementations exploring how modern LLM-powered applications are designed, orchestrated, evaluated, and monitored.

This repository goes beyond basic prompt engineering. It explores the building blocks of intelligent applications through:

- **LLM Orchestration** — Composable chains and workflows using LangChain and LCEL.
- **RAG Systems** — Document ingestion, local embeddings, vector search, and contextual question answering.
- **AI Agents** — LLM-driven tool selection and execution.
- **Graph Workflows** — Parallel execution and structured evaluation with LangGraph.
- **Observability** — End-to-end tracing, latency, token usage, and cost monitoring with LangSmith.

**Core stack:** Groq · LangChain · LangGraph · LangSmith · FastEmbed · FAISS

## 🏗️ System Architecture

<p align="center">
  <img src="https://img.shields.io/badge/LLM%20Layer-Groq%20%7C%20GPT--OSS--20B-111827?style=flat-square" />
  <img src="https://img.shields.io/badge/Orchestration-LangChain%20%7C%20LangGraph-1C3C3C?style=flat-square" />
  <img src="https://img.shields.io/badge/Monitoring-LangSmith-7B61FF?style=flat-square" />
</p>

```mermaid
flowchart TB
    A["User Input"] --> B["Application Layer"]

    B --> C["LangChain / LCEL"]
    B --> D["RAG Pipeline"]
    B --> E["AI Agent"]
    B --> F["LangGraph Workflow"]

    D --> G["PDF Loader"]
    G --> H["FastEmbed"]
    H --> I["FAISS Vector Store"]
    I --> J["Context Retrieval"]

    C --> K["Groq LLM"]
    J --> K
    E --> L["External Tools"]
    L --> K
    F --> M["Parallel Evaluators"]
    M --> K

    K --> N["Generated Output"]

    C -.-> O["LangSmith"]
    D -.-> O
    E -.-> O
    F -.-> O
```

*LangSmith provides visibility into application execution, while Groq powers LLM inference and FastEmbed generates local document embeddings.*

## 🛠️ Technology Stack

| Layer | Technology | Role |
|:---|:---|:---|
| Language | Python 3.12 | Core development |
| LLM Provider | Groq | Model inference |
| LLM Model | `openai/gpt-oss-20b` | Generation and reasoning |
| Framework | LangChain | Prompt and chain orchestration |
| Workflow Engine | LangGraph | Graph-based execution |
| Observability | LangSmith | Tracing and monitoring |
| Embedding Engine | FastEmbed | Local embeddings |
| Embedding Model | `BAAI/bge-small-en-v1.5` | Semantic representation |
| Vector Store | FAISS | Similarity search |
| Agent Tools | DuckDuckGo, Open-Meteo | Search and weather data |

---

## 🚀 Project Modules

### 01 — LLM Applications & LCEL

<kbd>LangChain</kbd> <kbd>LCEL</kbd> <kbd>Prompt Engineering</kbd>

Building composable LLM pipelines using prompt templates, model invocation, and output parsers.

| Implementation | Description |
|:---|:---|
| `1_simple_llm_call.py` | Basic prompt → model → parser pipeline |
| `2_sequential_chain.py` | Two-step report generation and five-point summarization |

### 02 — Retrieval-Augmented Generation (RAG)

<kbd>RAG</kbd> <kbd>FastEmbed</kbd> <kbd>FAISS</kbd> <kbd>PDF Processing</kbd>

A progressive implementation of document-based question answering using *Introduction to Statistical Learning (ISLR)* as the knowledge source.

| Version | Implementation |
|:---|:---|
| `3_rag_v1.py` | Basic PDF RAG with FastEmbed and FAISS |
| `3_rag_v2.py` | Custom tracing spans and query-level run names |
| `3_rag_v3.py` | Unified execution with `pdf_rag_full_run` |
| `3_rag_v4.py` | Persistent, disk-cached FAISS index |

**What this explores:**
- PDF loading and text extraction.
- Text chunking and embedding generation.
- Vector indexing and semantic retrieval.
- Context-grounded question answering.
- Custom tracing and index caching.

### 03 — Tool-Calling AI Agents

<kbd>Agents</kbd> <kbd>Tool Calling</kbd> <kbd>DuckDuckGo</kbd> <kbd>Open-Meteo</kbd>

**Implementation:** `4_agent.py`

An LLM-powered agent that determines which external tool to invoke based on the user's query.

| Tool | Capability |
|:---|:---|
| DuckDuckGo | Web search |
| Open-Meteo | Weather information |

**What this explores:** Tool selection, agent execution, external integrations, and trace inspection.

### 04 — LangGraph Evaluation Workflow

<kbd>LangGraph</kbd> <kbd>Parallel Execution</kbd> <kbd>Pydantic</kbd>

**Implementation:** `5_langgraph.py`

A graph-based essay evaluation system that assesses different dimensions through independent evaluation tasks and combines them into structured feedback.

| Evaluation Dimension | Purpose |
|:---|:---|
| Language | Grammar, vocabulary, and expression |
| Analysis | Depth of reasoning and critical thinking |
| Clarity | Structure, coherence, and readability |

**What this explores:** Graph state, parallel evaluation, structured outputs, Pydantic parsing, and execution tracing.

---

## 📊 LangSmith — Observability & Evaluation

Monitoring is integrated across the experiments using LangSmith.

The tracing dashboard provides visibility into:

| Capability | What You Can Inspect |
|:---|:---|
| Execution Traces | Complete runs and nested operations |
| Inputs & Outputs | Prompts, model responses, and intermediate results |
| Latency | Execution time for individual runs |
| Token Usage | Model token consumption |
| Cost Tracking | Estimated execution costs |
| Agent Monitoring | Tool calls and agent execution |
| RAG Monitoring | Retrieval and generation workflows |
| Evaluations | Structured feedback and scoring |

**Verified experiments:** LCEL chains, PDF RAG pipelines, tool-calling agents, and LangGraph evaluation workflows have successfully generated traces in the LangSmith dashboard.

---

## ⚙️ Getting Started

### Prerequisites

- Python 3.12
- Groq API key
- LangSmith API key
- Internet connection for dependency installation and initial embedding-model download

### 1. Clone the repository

```powershell
git clone https://github.com/Coderamrish/LangSmith.git
cd LangSmith
```

### 2. Create a virtual environment

```powershell
py -3.12 -m venv myenv
.\myenv\Scripts\Activate.ps1
```

If PowerShell blocks activation:

```powershell
Set-ExecutionPolicy -Scope Process -ExecutionPolicy RemoteSigned
.\myenv\Scripts\Activate.ps1
```

### 3. Install dependencies

```powershell
python -m pip install --upgrade pip
pip install -r requirements.txt
```

### 4. Configure environment variables

Create a `.env` file in the project root using `.env.example` as a template.

```env
GROQ_API_KEY=your_groq_api_key

LANGCHAIN_TRACING_V2=true
LANGCHAIN_ENDPOINT=https://api.smith.langchain.com
LANGCHAIN_API_KEY=your_langsmith_api_key
LANGCHAIN_PROJECT=langsmith-demo
```

> **Security:** Never commit your `.env` file or expose API keys. Keep `.env`, `myenv/`, and generated index files in `.gitignore`.

For EU or AWS LangSmith deployments, configure the appropriate regional endpoint.

### 5. Run the examples

```powershell
python 1_simple_llm_call.py
python 2_sequential_chain.py

python 3_rag_v1.py
python 3_rag_v2.py
python 3_rag_v3.py
python 3_rag_v4.py

python 4_agent.py
python 5_langgraph.py
```

---

## ⚡ RAG Performance & Caching

The RAG experiments use `islr.pdf` (approximately 441 pages).

| Stage | Behaviour |
|:---|:---|
| Model Download | FastEmbed downloads the ONNX embedding model on first use |
| Document Processing | PDF text is extracted and prepared for embedding |
| Vectorization | Text chunks are embedded locally |
| Indexing | FAISS builds the similarity-search index |
| Caching | `3_rag_v4.py` stores the index under `.indices/` |

**First run:** Model download and document indexing may take additional time.

**Subsequent runs:** The cached index can reduce initialization time, provided the source PDF and embedding configuration remain unchanged.

---

## 📁 Repository Structure

```text
LangSmith/
│
├── 1_simple_llm_call.py
├── 2_sequential_chain.py
│
├── 3_rag_v1.py
├── 3_rag_v2.py
├── 3_rag_v3.py
├── 3_rag_v4.py
│
├── 4_agent.py
├── 5_langgraph.py
│
├── requirements.txt
├── .env.example
├── .gitignore
├── README.md
│
├── islr.pdf
├── .indices/          # Local FAISS cache
└── myenv/             # Virtual environment (not committed)
```

---

## 🗺️ Learning Roadmap

- [x] Basic LLM integration with Groq
- [x] LCEL chains and prompt templates
- [x] Sequential chain execution
- [x] PDF-based RAG with FAISS
- [x] Local embeddings with FastEmbed
- [x] Custom LangSmith tracing
- [x] Tool-calling agents
- [x] Parallel LangGraph evaluation
- [ ] Advanced RAG — hybrid search, reranking, metadata filtering
- [ ] LangGraph persistence and human-in-the-loop workflows
- [ ] LangSmith datasets and automated evaluations
- [ ] FastAPI integration
- [ ] End-to-end deployment and monitoring

---

## 🎯 Project Objective

The goal is to understand the engineering behind reliable LLM applications—not just how to send prompts to a model.

From retrieval and tool execution to graph orchestration and observability, this repository represents a progressive exploration of the technologies powering modern Generative AI systems.

---

<p align="center">
  <b>Built with curiosity, code, and continuous learning.</b>
  <br/><br/>
  <a href="https://github.com/Coderamrish">Amrish Kumar Tiwary</a>
  <br/>
  <sub>Generative AI · LLM Engineering · Intelligent Applications</sub>
</p>
