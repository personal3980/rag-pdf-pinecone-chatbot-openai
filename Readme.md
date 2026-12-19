# PDF Context Chatbot

A small Python app that answers questions from your PDF documents using Streamlit,
OpenAI, and Pinecone. There is no LangChain dependency: the ingestion and retrieval
steps use the official SDKs directly.

## How it works

1. `ingest.py` extracts PDF text page by page and splits long pages into overlapping chunks.
2. The chat model converts each chunk into multiple question-and-answer pairs with
   verbatim evidence. Pairs whose evidence is absent from the chunk are discarded.
3. The embedding model embeds each **question and answer together**.
4. Pinecone stores those vectors plus Q&A, original excerpt, filename, and page number.
5. At chat time, the question is embedded and similar Q&A records are retrieved.
6. The chat model answers using the **original excerpts**, cites their IDs, and
   declines questions those excerpts cannot answer.

The supplied PDFs remain in `pdfs/`. Only ingestion writes vectors; the app queries them.

## Project layout

```text
app.py                 Streamlit chat interface
ingest.py             Document ingestion entry point (run from the project root)
src/
  config.py            Environment variables and validation
  pdf.py               PDF extraction and overlapping chunks
  services.py          OpenAI/Pinecone clients and dimension checks
  chat.py              Retrieval, grounded answer generation, citations
tests/
  test_pipeline.py     Offline tests with mocked external services
pdfs/                  Your existing PDF documents
data/cache/           Ignored generated Q&A and embeddings, used for retries
.env                   Actual credentials, ignored by Git
.env.example           Safe configuration template, no real credentials
.gitignore
requirements.txt       Direct dependency version ranges
requirements.lock.txt  Exact versions from the validated environment
```

## Setup

Python 3.11 or newer is required. Python 3.12 or 3.13 is recommended for a new installation.
Run these commands from the project root:

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
```

For the exact versions used during verification, install `requirements.lock.txt` instead.
On Windows activate with `.venv\Scripts\activate`.

The local `.env` has been populated with the supplied credentials. For a new checkout:

```bash
cp .env.example .env
```

Fill in the three API key settings. Chat and embedding calls can use the same OpenAI
key or separate keys. Environment variables already exported in your shell take
precedence over `.env`. Restart Streamlit after changing configuration.

| Variable | Purpose / default |
| --- | --- |
| `OPENAI_CHAT_API_KEY` | OpenAI key used for Q&A generation and chat |
| `OPENAI_EMBEDDING_API_KEY` | OpenAI key used for embeddings |
| `OPENAI_CHAT_MODEL` | `gpt-6-luna` |
| `OPENAI_EMBEDDING_MODEL` | `text-embedding-3-small` |
| `OPENAI_EMBEDDING_DIMENSIONS` | `1024`; matches the supplied Pinecone index |
| `PINECONE_API_KEY` | Pinecone project API key |
| `PINECONE_INDEX_NAME` | Existing index name, `pinecone-test-index-openai` |
| `PINECONE_INDEX_HOST` | Existing index's data-plane URL |
| `PINECONE_NAMESPACE` | Isolated collection, `pdf-qa-v1` |
| `PDF_DIRECTORY` | PDF folder relative to project root, `pdfs` |
| `TOP_K` | Number of nearest records retrieved, `6` |
| `MIN_SIMILARITY` | Minimum cosine score, `0.25`; tune using real questions |

### Pinecone prerequisites

The configured index is **pinecone-test-index-openai**, with a document schema
containing a dense vector field named `embedding` (1024 dimensions, cosine metric).
It was created separately because the supplied `pinecone-test-index` uses integrated
`llama-text-embed-v2` embeddings and cannot store externally generated OpenAI vectors.
The original index was not modified. The app uses Pinecone SDK 10's document API
with explicit OpenAI vectors for both writes and searches.

For a fresh account, create a matching index once using the Pinecone SDK:

```python
import os
from dotenv import load_dotenv
from pinecone import Pinecone

load_dotenv()
pc = Pinecone(api_key=os.environ["PINECONE_API_KEY"])
index = pc.indexes.create(
    name="pinecone-test-index-openai",
    schema={"fields": {"embedding": {
        "type": "dense_vector", "dimension": 1024, "metric": "cosine"
    }}},
    deployment={"deployment_type": "managed", "cloud": "aws", "region": "us-east-1"},
)
print(index.host)  # Copy into PINECONE_INDEX_HOST in .env.
```

Normal app startup and ingestion validate the schema; they do not create or delete
indexes. If you change dimensions, create a matching index, update `.env`, and
re-ingest into a fresh namespace.

## Ingest your PDFs

```bash
# Local extraction check: no OpenAI or Pinecone calls
pythoningest.py --dry-run

# Generate Q&A, embed it, and upsert it into Pinecone
pythoningest.py
```

The second command sends extracted PDF text to OpenAI and stores Q&A, excerpts, and
vectors in Pinecone. It consumes API credits. The output reports each page/chunk
and the number of Q&A vectors written. Scanned image-only PDFs require OCR first;
password-protected PDFs must be unlocked first. Empty or unreadable PDFs fail with
an actionable error rather than silently disappearing.

Generated Q&A and embeddings are cached in `data/cache/`. Retrying reuses completed
chunks and uses stable vector IDs, so unchanged input does not produce duplicate
records. A partial run may already have written earlier chunks; rerun to finish.
Do not edit cache files manually. Delete the cache to regenerate using the same
settings. Changing the generation prompt requires bumping `PROMPT_VERSION`.

Switching chat models leaves existing vectors usable. If you regenerate Q&A with
a different chat model, use a fresh namespace because the model affects vector IDs.

**When replacing/removing PDFs, changing embedding models/dimensions, or changing
chunking/prompts, use a new `PINECONE_NAMESPACE` and ingest the complete corpus.**
Ordinary upserts do not remove old records. Switch the app to the new namespace
only after ingestion succeeds. Old namespaces can be removed manually in Pinecone
when no longer needed. Pinecone writes are eventually consistent; allow a short
delay before querying newly ingested records.

## Run the chatbot

```bash
streamlit run app.py
```

Open the local URL printed by Streamlit (usually `http://localhost:8501`). Ask complete
questions about your PDFs. Expand **View source excerpts** to check the filename,
page number, and original text behind each answer. **Clear conversation** resets
only your browser session's chat history.

History is displayed for convenience but is not used as evidence or sent to the
model. Follow-up questions should restate the subject. Unsupported questions return:

> I couldn't find that information in the provided PDF documents.

## Verification

```bash
python -m unittest discover -s tests -v
pythoningest.py --dry-run
python -m compileall -q app.pyingest.py src tests
```

Offline tests cover chunk overlap/content preservation, no-match/low-score refusal,
invalid citation rejection, fabricated ingestion evidence, and supported answers.
Real API verification requires valid credentials, quota, and access to the configured
index. The Streamlit UI can also be tested with Streamlit's `AppTest` API.

## Verified in this workspace

- Both supplied PDFs extracted successfully: 4 page chunks, 21 Q&A vectors upserted.
- Six offline tests passed, along with Streamlit startup, chat submission,
  source display, and conversation clearing checks.
- Live OpenAI Q&A generation and 1024-dimensional embeddings succeeded.
- Live Pinecone document writes and retrieval succeeded on the OpenAI index.
- A benefits question returned a cited PDF answer; an unrelated astronomy
  question returned the configured refusal.

## Limits and troubleshooting

- **Authentication / quota error:** verify keys, model access, billing, and Pinecone project access.
  Raw provider errors are hidden to avoid exposing sensitive request details.
- **Dimension mismatch:** use a matching index or embedding dimension, then ingest into a fresh namespace.
- **No answers:** run ingestion, check the namespace, wait for index visibility,
  and test a question explicitly answered in the PDFs. Tune the score threshold
  using representative supported and unsupported questions.
- **Incomplete answers:** PDF table extraction and Q&A generation can miss content.
  Inspect the source PDF, excerpts, and cached Q&A. This simple version has no OCR,
  table reconstruction, reranker, or automatic namespace cleanup.
- **Grounding:** source-only prompts, evidence checks, score filtering, and citation
  validation reduce unsupported answers. Model output is probabilistic; these are
  not a mathematical guarantee against hallucinations or prompt injection. Verify
  consequential answers against the displayed original excerpts.
- **Privacy:** original excerpts and generated Q&A leave your machine during normal
  operation. The local cache contains document content. The supplied PDFs are not
  ignored by Git; review whether they should be committed. `.env` and cache files
  are ignored, and `.env.example` contains placeholders only.
- **Deployment:** this is a local starter app without authentication. Configure access
  control and managed secrets before exposing private documents to other users.

## SDK references

- [Official OpenAI Python SDK](https://github.com/openai/openai-python)
- [Structured output parsing](https://github.com/openai/openai-python/blob/main/helpers.md)
- [Pinecone vector API](https://sdk.pinecone.io/python/reference/sync-index.html)
