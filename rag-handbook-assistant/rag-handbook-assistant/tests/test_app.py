"""Offline tests: a fake model client stands in for Gemini, so no key is needed."""
import json
import re
import zlib
from types import SimpleNamespace

from fastapi.testclient import TestClient
from google.genai import errors

from app import config, main
from app.chunking import MAX_CHARS, load_chunks
from app.rag import NOT_FOUND, RagPipeline


class FakeModels:
    def __init__(self, reply):
        self.reply, self.prompt = reply, ""

    def embed_content(self, model, contents, config):
        out = []
        for content in contents:  # bag-of-words vectors: crude but deterministic
            vec = [0.0] * config.output_dimensionality
            body = content.parts[0].text.split("query: ")[-1].split("text: ")[-1]
            for word in re.findall(r"[a-z]{3,}", body.lower()):
                vec[zlib.crc32(word.encode()) % len(vec)] += 1.0
            out.append(SimpleNamespace(values=vec))
        return SimpleNamespace(embeddings=out)

    def generate_content(self, model, contents, config):
        self.prompt = contents
        if isinstance(self.reply, Exception):
            raise self.reply
        return SimpleNamespace(text=json.dumps(self.reply))


def client_with(reply):
    models = FakeModels(reply)
    main.pipeline = RagPipeline(client=SimpleNamespace(models=models))
    main._hits.clear()
    return TestClient(main.app), models


def test_chunks_respect_size_limit(tmp_path):
    (tmp_path / "big.txt").write_text("word " * 2000)
    chunks = load_chunks(tmp_path)
    assert len(chunks) > 1 and all(len(c.text) <= MAX_CHARS for c in chunks)


def test_answer_is_built_from_retrieved_passages():
    client, models = client_with({"found": True, "answer": "5 days.", "citations": [1]})
    body = client.post("/api/ask", json={"question": "Depth cameras borrowed days"}).json()
    assert body["found"] and body["answer"] == "5 days."
    assert "Depth cameras can be borrowed for 5 days" in models.prompt
    assert body["sources"][0]["cited"]


def test_uncited_answer_is_rejected():
    client, _ = client_with({"found": True, "answer": "Paris.", "citations": [99]})
    body = client.post("/api/ask", json={"question": "Capital of France?"}).json()
    assert body["answer"] == NOT_FOUND and not body["found"]


def test_provider_errors_are_readable():
    client, _ = client_with(errors.APIError(503, {"error": {"message": "x"}}))
    res = client.post("/api/ask", json={"question": "hello there"})
    assert res.status_code == 502 and "503" in res.json()["detail"]


def test_rate_limit():
    client, _ = client_with({"found": False, "answer": "no", "citations": []})
    codes = [client.post("/api/ask", json={"question": "hi all"}).status_code
             for _ in range(config.RATE_LIMIT_PER_MINUTE + 1)]
    assert codes[-1] == 429 and codes[0] == 200
