# LangSmith

Runnable LangChain, LangGraph, RAG, and Agent examples traced with **LangSmith**, powered by **Groq** (`openai/gpt-oss-20b`) and local **FastEmbed** (`BAAI/bge-small-en-v1.5`) embeddings.

## Setup

1. Create and activate a virtual environment (Python 3.12):
   ```powershell
   python -m venv myenv
   .\myenv\Scripts\Activate.ps1
   pip install -r requirements.txt
   ```
2. Copy `.env.example` to `.env` and fill in your API keys:
   - `GROQ_API_KEY` from the Groq console
   - `LANGCHAIN_API_KEY` from LangSmith
   - `LANGCHAIN_ENDPOINT` matching your LangSmith region:
     - US: `https://api.smith.langchain.com`
     - EU: `https://eu.api.smith.langchain.com`
     - AWS: `https://aws.api.smith.langchain.com`

## Scripts

| File | Description |
| --- | --- |
| `1_simple_llm_call.py` | Basic `prompt \| model \| parser` LCEL chain |
| `2_sequential_chain.py` | Two-step sequential chain (report → 5-point summary) |
| `3_rag_v1.py` | Basic PDF RAG over `islr.pdf` with FastEmbed + FAISS |
| `3_rag_v2.py` | PDF RAG with `@traceable` setup spans and query run name |
| `3_rag_v3.py` | PDF RAG with a unified `@traceable` root run (`pdf_rag_full_run`) |
| `3_rag_v4.py` | PDF RAG with disk-cached FAISS index under `.indices/` |
| `4_agent.py` | Tool-calling agent with DuckDuckGo search + Open-Meteo weather (no weather API key required) |
| `5_langgraph.py` | Parallel LangGraph essay evaluation workflow with structured output and tracing |

Run any script with:
```powershell
python 1_simple_llm_call.py
```

> **Note:** The first run of a RAG script downloads the `BAAI/bge-small-en-v1.5` ONNX model and embeds `islr.pdf` (441 pages). `3_rag_v4.py` caches the FAISS index in `.indices/` for fast subsequent runs.
