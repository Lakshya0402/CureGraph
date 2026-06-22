# RAG

Notebook-based Retrieval-Augmented Generation experiments using LangChain, Chroma, and LangGraph.

## Setup

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

Create a local `.env` file with the API keys used by the notebooks:

```env
OPENAI_API_KEY=your_openai_key
COHERE_API_KEY=your_cohere_key
LANGCHAIN_API_KEY=your_langchain_key
TAVILY_API_KEY=your_tavily_key
```

The `.env`, virtual environment, and local Chroma database are intentionally ignored by Git.
