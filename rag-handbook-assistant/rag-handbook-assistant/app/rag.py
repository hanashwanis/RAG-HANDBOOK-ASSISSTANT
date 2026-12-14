"""Retrieval-augmented generation: embed, index in FAISS, retrieve, answer."""
import threading

import faiss
import numpy as np
from google import genai
from google.genai import types

from . import config
from .chunking import Chunk, load_chunks
from .prompts import SYSTEM_PROMPT, Answer, build_user_prompt

NOT_FOUND = "I don't know. The documents don't cover that."
BATCH = 50


class RagPipeline:
    def __init__(self, client=None, docs_dir=None):
        self._client = client
        self.chunks: list[Chunk] = load_chunks(docs_dir or config.DOCS_DIR)
        if not self.chunks:
            raise RuntimeError("No .md, .txt or .pdf documents with text were found.")
        self._index = None
        self._lock = threading.Lock()

    @property
    def client(self):
        if self._client is None:
            if not config.API_KEY:
                raise RuntimeError("GEMINI_API_KEY is not set on the server.")
            self._client = genai.Client(
                api_key=config.API_KEY,
                http_options=types.HttpOptions(
                    timeout=60_000,
                    retry_options=types.HttpRetryOptions(attempts=3),
                ),
            )
        return self._client

    def _embed(self, texts: list[str]) -> np.ndarray:
        vectors = []
        for start in range(0, len(texts), BATCH):
            # gemini-embedding-2 merges a list of plain strings into ONE vector,
            # so each text is wrapped in its own Content object.
            contents = [types.Content(parts=[types.Part(text=t)]) for t in texts[start:start + BATCH]]
            result = self.client.models.embed_content(
                model=config.EMBED_MODEL,
                contents=contents,
                config=types.EmbedContentConfig(output_dimensionality=config.EMBED_DIM),
            )
            vectors += [e.values for e in result.embeddings]
        if len(vectors) != len(texts):
            raise RuntimeError("Embedding count does not match input count.")
        matrix = np.asarray(vectors, dtype="float32")
        faiss.normalize_L2(matrix)  # inner product then equals cosine similarity
        return matrix

    def build_index(self):
        """Built once, on first use, so a bad key shows as a UI error and not a crash."""
        with self._lock:
            if self._index is None:
                docs = [f"title: {c.source} - {c.section} | text: {c.text}" for c in self.chunks]
                matrix = self._embed(docs)
                index = faiss.IndexFlatIP(matrix.shape[1])
                index.add(matrix)
                self._index = index
        return self._index

    def retrieve(self, question: str, history: list[str]) -> list[tuple[Chunk, float]]:
        index = self.build_index()
        queries = [question]
        if history:  # second query helps follow-ups such as "and how much is it?"
            queries.append(f"{history[-1]} {question}")
        vectors = self._embed([f"task: question answering | query: {q}" for q in queries])
        scores, ids = index.search(vectors, min(config.TOP_K, len(self.chunks)))
        best: dict[int, float] = {}
        for row_ids, row_scores in zip(ids, scores):
            for i, s in zip(row_ids, row_scores):
                best[int(i)] = max(float(s), best.get(int(i), -1.0))
        ranked = sorted(best.items(), key=lambda kv: kv[1], reverse=True)[: config.TOP_K]
        return [(self.chunks[i], s) for i, s in ranked]

    def ask(self, question: str, history: list[str] | None = None) -> dict:
        history = (history or [])[-3:]
        hits = self.retrieve(question, history)
        response = self.client.models.generate_content(
            model=config.CHAT_MODEL,
            contents=build_user_prompt(question, history, [c for c, _ in hits]),
            config=types.GenerateContentConfig(
                system_instruction=SYSTEM_PROMPT,
                response_mime_type="application/json",
                response_schema=Answer,
            ),
        )
        result = Answer.model_validate_json(response.text or "")
        cited = sorted({n for n in result.citations if 1 <= n <= len(hits)})
        # An answer with no valid citation is not grounded, so it is not shown.
        grounded = result.found and bool(cited)
        return {
            "answer": result.answer if grounded else NOT_FOUND,
            "found": grounded,
            "sources": [
                {
                    "id": n,
                    "file": c.source,
                    "section": c.section,
                    "text": c.text,
                    "score": round(score, 3),
                    "cited": grounded and n in cited,
                }
                for n, (c, score) in enumerate(hits, 1)
            ],
        }
