# Hội An Concierge

A multilingual RAG chatbot that answers hotel guests' questions for a group of boutique hotels in Hội An, Vietnam: check-in times, breakfast, airport transfer, house rules, payment, and more. When it does not have the answer, it hands the guest over to reception instead of guessing.

Everything runs locally on a laptop (RTX 3050 4 GB): embeddings, reranking, vector search and the LLM.

## How it works

```
Guest question (vi / en / ko / zh / ...)
   │
   ▼
bge-m3 embedding ──► Qdrant: top-10 candidate documents
   │
   ▼
bge-reranker-v2-m3: re-scores each (question, document) pair, keeps top 4
   │
   ├─ best rerank score < threshold ──► hand off to reception (no LLM call)
   │
   ▼
Gemma 4 E2B (Ollama) answers ONLY from the 4 documents, in the guest's language, citing sources
```

| Component | Choice |
|---|---|
| Embedding | `BAAI/bge-m3` (multilingual, 1024-d, CPU) |
| Reranker | `BAAI/bge-reranker-v2-m3` (cross-encoder) |
| Vector DB | Qdrant (Docker) |
| LLM | `gemma4:e2b-it-qat` via Ollama, OpenAI-compatible API, thinking disabled |
| Interface | Terminal chat (`prompt_toolkit`) |
| Language | Python 3.14 |

## Evaluation

`eval/questions.csv` contains **92 questions** in 7 languages (English, Vietnamese, Korean, Chinese, Japanese, French, German), written in real guest style: no diacritics, typos, paraphrases, multi-intent questions, false premises, and 24 questions the knowledge base cannot answer.

Metrics (`python -m scripts.run_evals`, no LLM calls):
- **Retrieval@1 / @4**: is a correct document ranked first / in the top 4 sent to the LLM?
- **Handoff accuracy**: does the bot hand off exactly the questions it should?

Each change was measured against the previous one:

| Step | Retrieval@1 | Retrieval@4 | Handoff |
|---|---|---|---|
| Baseline (dense only, threshold 0.55) | 93% | 100% | 82% |
| Split "house rules" into one file per rule | 91% | 100% | 87% |
| Rewrite documents with clearer titles and synonyms | 96% | 100% | 86% |
| Threshold chosen by sweep (0.52) | 96% | 100% | 90% |
| Add cross-encoder reranker | 96% | 100% | 95% |
| Fix documents based on error analysis | **100%** | **100%** | **99%** |

The handoff threshold is selected by `scripts/sweep_threshold.py`, which minimises `cost = 2 × missed handoffs + wrong handoffs` (answering a question the bot cannot answer is treated as worse than an unnecessary handoff).

> **Caveat:** documents and the threshold were tuned on this same 92-question set, so these numbers are optimistic. An unbiased estimate needs a held-out set of real guest messages, which is the next step.

## Design decisions

- **One topic per document.** A document mixing five house rules matched none of them strongly; splitting it raised handoff accuracy from 82% to 87%.
- **Reranker over threshold tweaking.** With dense cosine scores, answerable and unanswerable questions overlapped (a valid question scored 0.48, an unanswerable one 0.59), so no threshold could separate them. The cross-encoder pushes unanswerable questions to ~0 and fixed most handoff errors.
- **A margin signal (top-1 minus top-2 score) was tested and rejected**: it did not improve handoff on the eval set.
- **Fix documents, not labels.** When a question retrieved the wrong document, the fix was to remove the misleading keyword from the wrong document, not to copy eval questions into documents (data leakage). Labels were changed only when a second document genuinely answers the question.
- **Local LLM.** Gemma 4 E2B runs 100% on a 4 GB GPU (~1.7 GB VRAM). Swapping to a hosted model only requires editing `.env`.
- **Qdrant.** Runs locally in Docker, supports payload filtering (needed for per-property data) and hybrid dense + sparse search for later.

## Known limitations

- Vietnamese without diacritics (e.g. `may gio an sang vay`) is weaker than accented Vietnamese.
- Information that differs per property (e.g. Wi-Fi password) is not yet filtered by property, so the bot may answer for the wrong hotel.
- The eval measures retrieval and handoff; the final LLM answer is not scored automatically yet.

## Project structure

```
app/
  config.py      settings, thresholds, .env loading
  ingest.py      markdown files → embeddings → Qdrant
  retriever.py   dense search + reranker
  generator.py   prompt building + LLM call
  cli.py         terminal chat with score-based handoff
data/knowledge/  one markdown file per topic (YAML front matter)
eval/            questions.csv and saved results
scripts/
  check_knowledge.py   validate knowledge files
  run_evals.py         retrieval / handoff metrics
  sweep_threshold.py   choose the handoff threshold
```

## Running locally

Requirements: Python 3.12+, Docker, Ollama.

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
cp .env.example .env

docker run -d --name qdrant -p 6333:6333 -v $(pwd)/qdrant_data:/qdrant/storage qdrant/qdrant
ollama pull gemma4:e2b-it-qat

python scripts/check_knowledge.py
python -m app.ingest
python -m app.cli                 # chat in the terminal (Esc to quit)
python -m scripts.run_evals       # evaluation
```

## Roadmap

- FastAPI endpoint and web chat, served through a QR code in each room (one link per property)
- Held-out evaluation on real guest messages
- End-to-end evaluation of LLM answers
- Per-property filtering in retrieval
- WhatsApp / Zalo integration

## License

MIT
