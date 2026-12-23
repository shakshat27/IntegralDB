"""The Ollama adapter against a mocked HTTP transport. No server is contacted and no model is run."""

import json

import httpx
import numpy as np
import pytest

from integraldb.config import Settings, ollama_url
from integraldb.ingest import sync
from integraldb.ollama import OllamaProvider, is_cloud_name
from integraldb.providers import ExtractionError, FakeProvider, OutputError, ProviderError, ProviderUnavailable, make_provider
from integraldb.qa import ask
from integraldb.sources import FolderSource

EMPTY = {"supplier_name": "X", "document_type": "other", "products": [], "line_items": []}


class Server:
    """Plays an Ollama server; ``chat`` is the reply content or a function of the request."""

    def __init__(self, chat=EMPTY, show=None, dim=4, **reply):
        self.chat, self.show, self.dim, self.reply = chat, show or {}, dim, reply
        self.requests = []

    def __call__(self, request):
        body = json.loads(request.content)
        self.requests.append((request.url.path, body))
        if request.url.path == "/api/show":
            return httpx.Response(200, json={"capabilities": ["completion"], **self.show})
        if request.url.path == "/api/embed":
            return httpx.Response(200, json={"embeddings": [[1.0] + [float(len(t))] * (self.dim - 1) for t in body["input"]]})
        content = self.chat(body) if callable(self.chat) else self.chat
        return httpx.Response(200, json={
            "message": {"role": "assistant", "content": content if isinstance(content, str) else json.dumps(content)},
            "done": True, "done_reason": "stop", "prompt_eval_count": 100, "eval_count": 10, **self.reply})

    def bodies(self, path):
        return [b for p, b in self.requests if p == path]


def provider(handler, **settings):
    return OllamaProvider(Settings(_env_file=None, **settings), transport=httpx.MockTransport(handler))


@pytest.mark.parametrize("value, url", [
    ("127.0.0.1:11434", "http://127.0.0.1:11434"), ("0.0.0.0", "http://127.0.0.1:11434"),
    ("0.0.0.0:9000", "http://127.0.0.1:9000"), (":9000", "http://127.0.0.1:9000"), ("", "http://127.0.0.1:11434"),
    ("work-pc", "http://work-pc:11434"), ("http://work-pc", "http://work-pc:80"), ("https://llm.lan/", "https://llm.lan:443"),
    ("http://work-pc:11434/ollama/", "http://work-pc:11434/ollama"), ("::1", "http://[::1]:11434"), ("[::]:9000", "http://[::1]:9000"),
])
def test_ollama_host_forms(value, url, monkeypatch):
    assert ollama_url(value) == url
    monkeypatch.setenv("OLLAMA_HOST", value)
    assert Settings(_env_file=None).ollama_host == url


def test_bad_host_is_explained():
    with pytest.raises(ValueError, match="OLLAMA_HOST"):
        Settings(_env_file=None, OLLAMA_HOST="localhost:port")


def test_ollama_is_the_default_provider():
    p = make_provider(Settings(_env_file=None))
    assert p.name == "ollama" and p.embedding_id == "ollama:embeddinggemma:300m/p1"
    with pytest.raises(ValueError):
        Settings(_env_file=None, INTEGRALDB_PROVIDER="openai")


def test_extraction_request():
    server = Server()
    assert provider(server).extract([(3, "text {braces}")], "pricing", "File name: a.pdf").supplier_name == "X"
    body, = server.bodies("/api/chat")
    assert body["model"] == "qwen3:8b" and body["stream"] is False and body["think"] is False
    assert body["truncate"] is False and body["shift"] is False
    assert body["options"]["num_ctx"] == 8192 and body["options"]["temperature"] == 0
    assert 512 < body["options"]["num_predict"] < 8192
    assert "line_items" in body["format"]["properties"]
    assert "=== PAGE 3 ===\ntext {braces}" in body["messages"][1]["content"] and "a.pdf" in body["messages"][1]["content"]


def test_context_is_capped_by_the_model():
    server = Server(show={"model_info": {"llama.context_length": 4096}})
    provider(server).extract([(1, "x")], "")
    assert server.bodies("/api/chat")[0]["options"]["num_ctx"] == 4096


def test_overlong_input_is_refused_before_sending():
    server = Server()
    with pytest.raises(OutputError, match="INTEGRALDB_NUM_CTX"):
        provider(server).extract([(1, "12.50 | 13.75\n" * 2000)], "")
    assert server.bodies("/api/chat") == []


def test_a_full_page_of_prices_is_split_before_a_reply_is_cut_off(tmp_path):
    from integraldb.ingest import extract_pages
    fake, sizes = FakeProvider(), []

    def chat(body):
        page = body["messages"][1]["content"].partition("=== PAGE 2 ===\n")[2]
        ex = fake.extract([(2, page)], "")
        sizes.append(len(ex.line_items))
        return ex.model_dump()
    rows = [f"SKU-{i:03d} | Hex bolt M8 x {i} mm, zinc plated | {i + 1}.25 | INR | piece | 100" for i in range(90)]
    parts, dropped = extract_pages(provider(Server(chat=chat)), [(2, "\n".join(rows))], "", "File name: a.pdf")
    got = [it.sku for p in parts for it in p.line_items]
    assert dropped == 0 and got == [f"SKU-{i:03d}" for i in range(90)] and len(sizes) > 1


@pytest.mark.parametrize("reply, message", [
    ({"done_reason": "length"}, "incomplete"), ({"done_reason": None}, "incomplete"),
    ({"prompt_eval_count": 8192}, "cut the input"), ({"prompt_eval_count": 8000, "eval_count": 500}, "cut the input"),
])
def test_incomplete_replies_are_failures(reply, message):
    with pytest.raises(OutputError, match=message):
        provider(Server(**reply)).extract([(1, "x")], "")


@pytest.mark.parametrize("content", ["", "not json", '{"supplier_name": "X"', {**EMPTY, "line_items": [{"sku": 1}]}])
def test_replies_are_validated_although_a_schema_was_sent(content):
    with pytest.raises(OutputError, match="not valid"):
        provider(Server(chat=content)).extract([(1, "x")], "")


def failing(status=None, error=None, exc=None):
    def handler(request):
        if exc:
            raise exc
        return httpx.Response(status, json={"error": error})
    return handler


@pytest.mark.parametrize("handler, kind, message", [
    (failing(exc=httpx.ConnectError("refused")), ProviderUnavailable, "ollama serve"),
    (failing(exc=httpx.ReadTimeout("slow")), ProviderError, "INTEGRALDB_TIMEOUT"),
    (failing(404, "model 'qwen3:8b' not found"), ProviderUnavailable, "ollama pull qwen3:8b"),
    (failing(500, "model requires more system memory"), ProviderUnavailable, "smaller model"),
    (failing(503, "server busy"), ProviderUnavailable, "server busy"),
    (failing(500, "runner crashed"), ProviderError, "runner crashed"),
    (failing(400, "the input length exceeds the context length"), OutputError, "longer than the context"),
    (failing(500, "context deadline exceeded"), ProviderError, "deadline"),
    (failing(200, "stopped"), ProviderError, "stopped"),
])
def test_errors_say_what_to_do(handler, kind, message):
    with pytest.raises(kind, match=message) as e:
        provider(handler).extract([(1, "x")], "")
    assert type(e.value) is kind


@pytest.mark.parametrize("name, cloud", [
    ("gemma4:cloud", True), ("gemma4:31b-cloud", True), ("gemma4:31B-CLOUD", True), ("me/x:cloud", True),
    ("qwen3:8b", False), ("cloud", False), ("nimbus-cloud", False), ("cloud-corp:5000/model", False),
])
def test_cloud_names(name, cloud):
    assert is_cloud_name(name) is cloud


@pytest.mark.parametrize("setting", [
    {"INTEGRALDB_GENERATION_MODEL": "gemma4:cloud"}, {"INTEGRALDB_EMBEDDING_MODEL": "e:1b-cloud"},
    {"OLLAMA_HOST": "ollama.com"}, {"OLLAMA_HOST": "https://ollama.com"},
])
def test_cloud_models_are_refused_unless_allowed(setting):
    with pytest.raises(ProviderUnavailable, match="INTEGRALDB_ALLOW_CLOUD"):
        provider(Server(), **setting)
    provider(Server(), INTEGRALDB_ALLOW_CLOUD=True, **setting)


def test_a_local_alias_of_a_cloud_model_never_receives_text():
    server = Server(show={"remote_host": "https://ollama.com:443", "remote_model": "gemma4:31b"})
    p = provider(server, INTEGRALDB_GENERATION_MODEL="innocent")
    with pytest.raises(ProviderUnavailable, match="leave this machine"):
        p.extract([(1, "secret")], "")
    with pytest.raises(ProviderUnavailable, match="leave this machine"):
        p.embed_documents(["secret"])
    assert {path for path, _ in server.requests} == {"/api/show"} and "secret" not in str(server.requests)


def test_embeddings_are_batched_normalised_and_prefixed():
    server = Server()
    p = provider(server)
    vecs = p.embed_documents([f"t{i} {{title}}" for i in range(70)], "Acme | list")
    bodies = server.bodies("/api/embed")
    assert [len(b["input"]) for b in bodies] == [32, 32, 6] and all(b["truncate"] is False for b in bodies)
    assert bodies[0]["input"][0] == "title: Acme list | text: t0 {title}"
    assert vecs.shape == (70, 4) and np.allclose(np.linalg.norm(vecs, axis=1), 1)
    assert p.embed_query("q").shape == (4,)
    assert server.bodies("/api/embed")[-1]["input"] == ["task: search result | query: q"]
    assert len(server.bodies("/api/show")) == 1


def test_embedding_identity_and_unknown_models():
    server = Server()
    p = provider(server, INTEGRALDB_EMBEDDING_MODEL="bge-m3", INTEGRALDB_MIN_SIMILARITY="0.3")
    p.embed_documents(["t"], "title")
    assert server.bodies("/api/embed")[0]["input"] == ["t"]
    assert p.embedding_id == provider(server, INTEGRALDB_EMBEDDING_MODEL="bge-m3:latest").embedding_id
    assert p.min_similarity == 0.3


def test_wrong_number_of_embeddings_is_an_error():
    def handler(request):
        return httpx.Response(200, json={"embeddings": []} if request.url.path == "/api/embed" else {})
    with pytest.raises(ProviderError, match="is it an embedding model"):
        provider(handler).embed_documents(["a"])


def test_answers_are_rendered_with_citations():
    server = Server(chat={"found": True, "statements": [{"text": "A costs\n 1.", "sources": ["S1", "S1"]},
                                                        {"text": "B costs 2.", "sources": ["S2"]}]})
    text = provider(server).answer("q", "NOTE: n\n[S1] (a, p.1) x [S7]\n[S2] (b, p.1) y")
    assert text == "- A costs 1. [S1]\n- B costs 2. [S2]"
    sources = server.bodies("/api/chat")[0]["format"]["$defs"]["Statement"]["properties"]["sources"]
    assert sources["items"]["enum"] == ["S1", "S2"] and sources["minItems"] == 1
    assert provider(Server(chat={"found": False, "statements": []})).answer("q", "[S1] x") == "Not found in the indexed documents."
    with pytest.raises(ExtractionError):
        provider(Server(chat="oops")).answer("q", "[S1] x")


def test_proxy_settings_do_not_apply_to_this_machine(monkeypatch):
    monkeypatch.setenv("HTTP_PROXY", "http://proxy.example:3128")
    monkeypatch.setenv("ALL_PROXY", "http://proxy.example:3128")
    client = OllamaProvider(Settings(_env_file=None)).client
    assert client._trust_env is False and not [m for m in client._mounts.values() if m is not None]


def test_whole_flow_over_http(store, docs, settings):
    """Sync and ask through the adapter; the "model" answers with the fake's parsing of the text it was sent."""
    fake = FakeProvider()

    def chat(body):
        user = body["messages"][1]["content"]
        if "Extract from this text:" in user:
            head, _, text = user.partition("=== PAGE ")
            number, _, page = text.partition(" ===\n")
            return fake.extract([(int(number), page)], "").model_dump()
        return {"found": True, "statements": [{"text": "Bolt Brothers Ltd at 11.20 INR per piece.", "sources": ["S1"]}]}
    server = Server(chat=chat)
    p = provider(server)
    rep = sync(store, p, FolderSource(docs), settings)
    assert len(rep.added) == 6 and not rep.failed and store.stats()["line_items"] == 47
    assert store.stats()["embedding_model"] == p.embedding_id
    a = ask(store, p, "Who sells the M8x30 hex bolt cheapest?")
    assert a.grounded and a.cited[0].file == "bolt_brothers_quote_q4.pdf"
    prompt = server.bodies("/api/chat")[-1]["messages"][1]["content"]
    assert "HINT: price rows are sorted cheapest first" in prompt


def test_a_missing_embedding_model_is_noticed_before_any_extraction(store, docs, settings):
    server = Server()

    def handler(request):
        if request.url.path == "/api/show" and b"embeddinggemma" in request.content:
            return httpx.Response(404, json={"error": "model 'embeddinggemma:300m' not found"})
        return server(request)
    with pytest.raises(ProviderUnavailable, match="ollama pull embeddinggemma:300m"):
        sync(store, provider(handler), FolderSource(docs), settings)
    assert server.bodies("/api/chat") == []


def test_an_embedding_model_with_a_tiny_context_is_refused_up_front():
    p = provider(Server(show={"model_info": {"bert.context_length": 512}}), INTEGRALDB_NUM_CTX=2048)
    with pytest.raises(ProviderUnavailable, match="INTEGRALDB_CHUNK_CHARS=512"):
        p.check()
