# TelcoRetrieve UCMME++

A standalone, Python-standard-library telecom RAG/retrieval package. It does
not modify or claim performance gains for the existing UCMME++ simulation.

## Features

- Load `.txt`, `.md`, JSONL, and optional PDF documents; chunk them with overlap and retain source IDs.
- Extract telecom specification numbers, releases, standards organizations, and acronyms.
- BM25 lexical, optional dense-embedding, and metadata retrieval.
- Query-type routing, min-max weighted score fusion, and weighted Reciprocal Rank Fusion (RRF).
- Optional telecom acronym query expansion for common 5G/3GPP concepts.
- Telecom-aware reranking with exact specification/release and acronym boosts; an optional cross-encoder callback can be supplied from Python.
- Evidence deduplication/compression, heuristic uncertainty estimation, and confidence-gated generation with citation-grounded prompts.
- Post-generation citation validation against the retrieved evidence IDs.
- Bounded LRU query caching, evidence-use counts, structured retrieval logs, and Recall@K/MRR/precision/latency benchmark metrics.
- JSON configs and a seeded command-line runner for baseline, hybrid, and full UCMME++ retrieval experiments.

The confidence score is a heuristic, not a calibrated probability. Generation
is intentionally supplied by the caller: no external model is contacted and
the package never fabricates an answer if no answerer is configured.

## Quick start

From the `UCMME++ CODING` directory:

```powershell
python -m telcoretrieve_ucmme --docs .\standards --query "What does TS 38.331 Release 18 define?"
```

Documents can be plain `.txt`/`.md` files, or JSONL objects such as:

```json
{"id":"ts-38-331-r18","text":"TS 38.331 Release 18 defines ...","metadata":{"domain":"3GPP"}}
```

The output includes ranked evidence, stable citations, confidence, abstention
state, and a prompt ready for an application-provided generator. To use the
pipeline as a Python API:

```python
from telcoretrieve_ucmme import RAGPipeline, chunk_documents, load_documents

documents = chunk_documents(load_documents(r".\standards"))
pipeline = RAGPipeline(documents, confidence_threshold=0.7)
result = pipeline.query("What does TS 38.331 Release 18 define?")
print(result.context)
```

Pass `answerer=lambda prompt: your_llm.generate(prompt)` to `RAGPipeline` to
enable generation. The pipeline calls it only when confidence meets the
configured threshold and evidence is available.

## Dense retrieval

The default installation has no third-party dependency. Install
`sentence-transformers` separately to use the included model adapter:

```powershell
python -m pip install sentence-transformers
python -m telcoretrieve_ucmme --docs .\standards --query "..." `
  --config .\telcoretrieve_ucmme\configs\ucmme.json `
  --dense-model sentence-transformers/all-MiniLM-L6-v2
```

Dense models are loaded only when selected. The hybrid and UCMME++ configs
require an available dense model; omit `dense` from `retrievers` for an offline
BM25/metadata-only run. The API also accepts any object implementing
`encode(list_of_texts) -> vectors`, so local or domain-specific encoders can be
plugged in without changing retrieval code.

Install `pypdf` separately to ingest PDFs; scanned/image-only pages need OCR
before ingestion because this package extracts embedded text only.

## Reproducible benchmark

Benchmark JSONL rows require a `query` (or `question`) and a non-empty
`relevant_doc_ids` list. Run:

```powershell
python -m telcoretrieve_ucmme --docs .\standards --benchmark .\benchmark.jsonl `
  --config .\telcoretrieve_ucmme\configs\ucmme.json `
  --dense-model sentence-transformers/all-MiniLM-L6-v2 --seed 42 `
  --output .\results\A6.csv
```

This writes per-example CSV rows and a sibling `A6.metrics.json` file with
experiment ID, seed, retrievers, fusion method, Recall@5/10, MRR, Precision@5,
and mean latency/context tokens. Use `A0_baseline.json` through
`A6_full_ucmme.json` to isolate each retrieval, controller, reranker, and
compression contribution. `baseline.json`, `hybrid.json`, and `ucmme.json` are
convenience aliases. Dataset version, model, and hardware should be recorded with
reported results; example scores are not bundled or implied.

Run the package tests from this directory:

```powershell
python -m unittest discover -s .\telcoretrieve_ucmme\tests -v
```

## Streamlit application

From the `UCMME++ CODING` directory, install the app dependencies and run:

```powershell
python -m pip install -r .\requirements.txt
python -m streamlit run .\streamlit_app.py
```

Upload TXT, Markdown, JSONL, or PDF sources in the sidebar. The app builds a
session-local BM25/metadata index, applies the adaptive router, telecom reranker,
query expansion, confidence gate, and evidence compression, and displays the
retrieved citations. Install `requirements-dense.txt` as well to enable the
optional sentence-transformers dense retriever; this downloads a model and may
use substantial memory, so it is off by default on hosted deployments.

Answer generation uses the OpenAI Responses API when `OPENAI_API_KEY` is
configured. For local use, set it as an environment variable. On Streamlit
Community Cloud, add it under the app's **Settings > Secrets**:

```toml
OPENAI_API_KEY = "your-key"
OPENAI_MODEL = "gpt-4o-mini"
```

Never commit API keys. The public app keeps uploaded documents in session memory
and sends only the question and retrieved evidence to OpenAI for generation.
Do not upload confidential documents. Set an OpenAI project spending limit
before enabling generation on a public app; the per-browser query limit is only
a safeguard against accidental use, not an account-wide quota.

For Streamlit Community Cloud, select the GitHub repository
`endalkmamo123-cell/ucmme-plus-plus-platform`, branch `main`, and main file
`UCMME++ CODING/streamlit_app.py`. The adjacent `requirements.txt` contains
the lightweight app dependencies and avoids installing the simulation's
PyTorch stack on the hosted RAG app.
