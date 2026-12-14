# CureGraph

CureGraph is a FastAPI service for medical information retrieval. It uses LangGraph to decide when to search a Chroma collection, look up current information with Tavily, or answer a general question directly. Cohere provides embeddings and text generation.

The API returns the answer alongside the route, execution steps, warnings, and available source excerpts. Use it for educational research. The safety gate can miss unsafe requests, and generated answers can contain errors.

[Quick start](#quick-start) · [First query](#first-query) · [API](#api) · [Workflow](#workflow) · [Tests](#tests-and-optional-dependencies)

## Quick start

Use Python 3.12 and PowerShell from the repository root. The API runs independently of the notebooks.

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
if (!(Test-Path .env)) { Copy-Item .env.example .env }
```

Replace the placeholders in `.env` with your **COHERE_API_KEY** and **TAVILY_API_KEY**. Leave `API_KEY` blank for the local examples or set it to require client authentication. Keep credentials out of version control.

```powershell
python -m uvicorn app.main:app --reload --port 8000
```

Open [Swagger UI](http://127.0.0.1:8000/docs) to try requests or [the graph viewer](http://127.0.0.1:8000/graph) to explore the workflow.

### Run with Docker instead

Create and configure `.env` as above, then run `docker compose up --build`. [Compose](docker-compose.yml) exposes port 8000 and mounts `./chroma_db` at `/app/chroma_db` so indexed data survives container replacement.

## First query

In a second PowerShell window, check that the server can access Chroma.

```powershell
$base = 'http://127.0.0.1:8000'
Invoke-RestMethod "$base/ready"
$headers = @{}
if ($env:API_KEY) { $headers['X-API-Key'] = $env:API_KEY }
```

If you enabled authentication, set `$env:API_KEY` in the client shell before running the block. PowerShell does not load the server's `.env` automatically.

A new collection can be ready and still contain zero documents. Add a short sample and check the count.

```powershell
$sample = @{
    texts = @('The clinic glossary uses BP for blood pressure and HR for heart rate.')
    source_label = 'demo-glossary'
    sync_to_s3 = $false
} | ConvertTo-Json
Invoke-RestMethod "$base/api/v1/ingest" -Method Post -Headers $headers -ContentType 'application/json' -Body $sample
Invoke-RestMethod "$base/api/v1/stats" -Headers $headers
```

Ask a question and inspect the route and sources to see which evidence the graph used.

```powershell
$query = @{
    question = 'What do BP and HR stand for in the clinic glossary?'
    include_sources = $true
} | ConvertTo-Json
$result = Invoke-RestMethod "$base/api/v1/query" -Method Post -Headers $headers -ContentType 'application/json' -Body $query
$result | Format-List answer, route, safety, warning, steps, retries, latency_ms
$result.sources | Format-Table source, content_preview -Wrap
```

Routing is automatic. The graph may choose another path even after ingestion. Repeating the ingestion request adds more chunks.

## API

When `API_KEY` is set, all `/api/v1/*` routes require `X-API-Key: <key>` or `Authorization: Bearer <key>`. Missing or invalid credentials return HTTP 401.

| Method | Path | Behavior |
| --- | --- | --- |
| GET | `/health` | Reports process status, version, and environment. |
| GET | `/ready` | Returns 503 if either provider key is absent or the Chroma count check fails. It does not validate credentials with providers. |
| GET | `/docs` | Opens the interactive API reference. |
| GET | `/graph` | Opens the workflow viewer. |
| GET | `/api/v1/stats` | Reports collection name, document count, storage mode, and S3 bucket. |
| POST | `/api/v1/ingest` | Accepts arrays of `urls`, `texts`, or both. Check `chunks_added` and `failed_urls` even on HTTP 200. |
| POST | `/api/v1/query` | Accepts a `question` of 1–2,000 characters. Set `include_sources` to `false` to omit excerpts. |
| POST | `/api/v1/query/stream` | Accepts the same query body and streams graph progress over Server-Sent Events. |

Streaming clients receive a `step` event per node, followed by `complete` with the full query response or `error` with a `detail` field. The answer arrives in the final payload. See [request and response models](app/schemas.py) and [route handlers](app/api/routes.py).

## Workflow

1. **Screen the question.** The safety gate can redirect requests for personal diagnosis, medication advice, or emergency help to a safety response.
2. **Choose a route.** The router selects Chroma retrieval, Tavily web search, or direct generation for general non-medical questions.
3. **Evaluate evidence.** The graph grades retrieved documents and can rewrite the question, retry retrieval, switch to web search, or report insufficient evidence.
4. **Check the answer.** The graph checks generated answers against the evidence and can optionally grade whether the answer addresses the question. Inspect `resolved_question` for rewrites and `warning` for caveats.

[View the workflow diagram](mediguru_adaptive_rag_graph.svg) · [Read the graph implementation](app/graph.py)

## Configuration and storage

See [.env.example](.env.example) for configuration and [app/config.py](app/config.py) for defaults. Restart the server after editing settings.

| Setting | Default or effect |
| --- | --- |
| `COHERE_MODEL`, `COHERE_EMBEDDING_MODEL` | `command-r-plus-08-2024` and `embed-english-v3.0` |
| `CHROMA_PERSIST_DIR`, `CHROMA_COLLECTION_NAME` | Local directory `./chroma_db` and collection `medical_files` |
| `CHROMA_HOST`, `CHROMA_PORT`, `CHROMA_SSL` | Setting a host selects remote Chroma and bypasses local S3 sync. |
| `S3_CHROMA_BUCKET`, `S3_CHROMA_PREFIX` | With a bucket configured, the app attempts a startup download and uploads after ingestion unless `sync_to_s3` is false. |
| `RETRIEVER_K`, `TAVILY_MAX_RESULTS` | Both default to 5 results. |
| `MAX_RETRIES`, `GRAPH_RECURSION_LIMIT` | Defaults are 2 retries and a graph recursion limit of 15. |
| `USE_FINAL_ANSWER_GRADER` | Defaults to `false`. |

Questions and document content may be sent to external providers. Use synthetic or public data for experiments and keep patient identifiers out of requests.

## Tests and optional dependencies

Run the API and graph tests from the activated virtual environment after installing the base requirements.

```powershell
python -m pip install pytest
python -m pytest -v
```

For Docling parsing and Ragas evaluation tools, install `python -m pip install -r requirements-ingest.txt`. The [ingestion pipeline](app/ingest.py) also supports HTML extraction with HTTPX and Beautiful Soup.
