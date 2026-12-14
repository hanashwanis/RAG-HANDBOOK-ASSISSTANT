# Handbook Assistant: a RAG-powered AI app

Ask questions about a document set and get answers grounded in it, with the retrieved
passages shown. The bundled documents describe a **fictional** robotics lab, so a correct
answer can only come from retrieval.

## How it works
`docs/` → heading-aware chunks → Gemini embeddings → FAISS (cosine) → top 4 passages →
engineered prompt → JSON answer with citations → chat UI

| Milestone requirement | Where |
|---|---|
| Deployed chat app over a document set | `app/main.py`, `static/index.html`, `render.yaml` |
| Real retrieval | `app/rag.py`, `app/chunking.py`; passages and similarity shown in the UI |
| Engineered prompts | `app/prompts.py`: system rules, 3 few-shot examples, structured output |
| Loading state and errors | `static/index.html` (status text, error box, retry) |
| Secrets in env vars | `app/config.py`, `.env.example`; `.env` is git-ignored |

An answer that cites no retrieved passage is replaced with "I don't know".

## Run locally
1. Create a key at https://aistudio.google.com/apikey
2. `python -m venv .venv`, then activate it
3. `pip install -r requirements.txt`
4. Copy `.env.example` to `.env` and paste the key
5. `uvicorn app.main:app --reload` and open http://127.0.0.1:8000

## Deploy on Render (free)
1. Push this folder to a new GitHub repository.
2. In Render: **New > Blueprint**, then select the repository.
3. Enter `GEMINI_API_KEY` when prompted, then deploy.
4. Ask the test questions below on the live URL, then submit that URL.

Free services sleep after 15 minutes without traffic and take about a minute to wake.
The index is rebuilt on the first question after each restart.

## Test questions
| Question | Expected |
|---|---|
| How long can I borrow a depth camera? | 5 days |
| What is the late return penalty? | 40 rupees per item per day; suspension after 10 days overdue |
| Who approves a GPU booking over 12 hours? | Faculty coordinator, 2 days in advance |
| When are scratch files deleted? | Sunday, 11 pm |
| What is the capital of France? | "I don't know" |
| How much does membership cost? | "I don't know" |

## Use your own documents
Replace the files in `docs/` with `.md`, `.txt` or text-based `.pdf` files, update the
`examples` list in `static/index.html` and the test questions above, and redeploy.
Do not index private material: the app is public, and Google may use free-tier content to
improve its products.

## Tests
`pip install -r requirements-dev.txt` then `python -m pytest`. They use a fake model client
and need no key.

## Limits
- Follow-ups use only your earlier questions, not earlier answers.
- Scanned PDFs need OCR first.
- The rate limit (10 questions per minute per visitor) is in memory and resets on restart.

## External references (web, checked 14 Dec 2026)
- Embedding usage: https://ai.google.dev/gemini-api/docs/embeddings
- Render free tier limits: https://render.com/docs/free
- Free-tier model list (third-party summary): https://www.maximem.ai/blog/gemini-api-pricing-2026

Everything else in this README describes the code in this repository.
