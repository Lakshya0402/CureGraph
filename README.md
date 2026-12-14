# CureGraph — Adaptive Medical RAG Backend

Production FastAPI + LangGraph Adaptive Medical RAG backend built on LangChain, ChromaDB, Cohere (`command-r-plus-08-2024` & `embed-english-v3.0`), and Tavily web search, ready for containerization and deployment on AWS (ECS Fargate + ALB or AWS App Runner).

## Architecture

- **`app/main.py`** — FastAPI entrypoint with lifespan S3 sync, CORS, structured logging, request IDs, and `/graph` workflow viewer.
- **`app/graph.py`** — LangGraph Adaptive RAG pipeline:
  1. **Safety Gate** (`safety_gate` -> `safety_response` on unsafe personal diagnosis/medication/emergency prompts)
  2. **Adaptive Router** (`vectorstore`, `web_search`, or `llm_fallback`)
  3. **Retrieval & Document Grading** (`retrieve` -> `grade_documents`)
  4. **Self-Correction** (query rewrite via `transform_query`, bounded fallback to `web_search`, or safe `insufficient_evidence` response)
  5. **Generation & Grounding Checks** (`generate` -> `hallucination_grader` -> optional `answer_grader`)
- **`app/vectorstore.py`** — ChromaDB manager supporting local persistence (`./chroma_db`), optional AWS S3 backup/sync (`S3_CHROMA_BUCKET`), EFS mounts, or remote Chroma HTTP server (`CHROMA_HOST`).
- **`app/ingest.py`** — Document ingestion pipeline (`docling` when installed, with `httpx` + `BeautifulSoup` fallback) and tiktoken chunking.

## API Endpoints

| Method | Path | Description |
| --- | --- | --- |
| `GET` | `/health` | Fast liveness check for AWS ALB / ECS / App Runner |
| `GET` | `/ready` | Readiness check verifying API keys & ChromaDB collection |
| `GET` | `/docs` | Interactive OpenAPI (Swagger) documentation |
| `GET` | `/graph` | Interactive SVG viewer for the Adaptive RAG workflow |
| `GET` | `/api/v1/stats` | Vectorstore collection count & storage mode |
| `POST` | `/api/v1/query` | Execute Adaptive Medical RAG query |
| `POST` | `/api/v1/query/stream` | Stream node-by-node graph execution via SSE |
| `POST` | `/api/v1/ingest` | Ingest medical URLs or raw text into ChromaDB |

## Local Development

Requires **Python 3.12**:

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
Copy-Item .env.example .env
# Edit .env with your COHERE_API_KEY and TAVILY_API_KEY
uvicorn app.main:app --reload --port 8000
```

To also install heavy document parsing (`docling`), `ragas`, and `pytest`:

```powershell
pip install -r requirements-ingest.txt
pytest -v
```

## Docker (Local Production Parity)

```powershell
docker compose up --build
```

The container listens on port `8000` and mounts `./chroma_db` to `/app/chroma_db`.

## Deploying on AWS

### Option 1: ECS Fargate + ALB + ECR + S3 + Secrets Manager (Terraform)

1. Provision AWS infrastructure:

```powershell
cd deploy/aws/terraform
terraform init
terraform apply `
  -var="aws_region=us-east-1" `
  -var="cohere_api_key=YOUR_COHERE_KEY" `
  -var="tavily_api_key=YOUR_TAVILY_KEY" `
  -var="backend_api_key=YOUR_OPTIONAL_API_KEY"
```

2. Build and push the Docker image to ECR and roll out the ECS service (from repo root):

```powershell
.\deploy\aws\deploy-ecr-ecs.ps1 -AwsRegion us-east-1
```

(Or on Linux/macOS: `./deploy/aws/deploy-ecr-ecs.sh`)

3. Access the public API at the `alb_dns_name` output from Terraform (`/health`, `/docs`, `/api/v1/query`).

### Option 2: AWS App Runner

- **Source-based**: Connect your GitHub repo in AWS App Runner using [`apprunner.yaml`](apprunner.yaml) and configure `COHERE_API_KEY` and `TAVILY_API_KEY` in the App Runner environment variables (or Secrets Manager).
- **Container-based (recommended for pre-baked `chroma_db`)**: Push the Docker image built from [`Dockerfile`](Dockerfile) to Amazon ECR and deploy an App Runner service on port `8000` with health check `/health`.

### Option 3: GitHub Actions CI/CD

[`.github/workflows/deploy-aws.yml`](.github/workflows/deploy-aws.yml) runs `pytest` on every push/PR and deploys to ECR + ECS on pushes to `main` when `AWS_ACCESS_KEY_ID` and `AWS_SECRET_ACCESS_KEY` repository secrets are configured.
