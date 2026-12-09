"""Thin, disk-cached wrapper around Ollama with JSON-schema-constrained output.

Every LLM call of the project (query generation, verification, multihop sufficiency check, error
triage) goes through `chat_json`. Two properties matter for the experiment:
  - the answer is forced into a JSON schema, so it can always be parsed (e.g. the label can only be
    one of the four PUBHEALTH labels);
  - the answer is cached on disk, keyed by everything that could change it, so re-running the
    pipeline is free and gives identical results.
"""
import hashlib
import json
import time

from ollama import Client

from .config import CACHE_DIR, LLM_OPTIONS, VERIFIER_MODEL

_client = None  # created on first use, so importing this module does not need a running Ollama


def _get_client() -> Client:
    """Return the shared Ollama client (it talks to the local Ollama server, default port 11434)."""
    global _client
    if _client is None:
        _client = Client()
    return _client


def chat_json(prompt: str, schema: dict, system: str | None = None,
              model: str = VERIFIER_MODEL, namespace: str = "llm",
              extra_options: dict | None = None) -> dict:
    """Return the parsed JSON object produced by the model (cached on disk).

    prompt     : the user message.
    schema     : a JSON schema; Ollama constrains generation so the output matches it.
    system     : optional system message (the model's role).
    namespace  : sub-folder of cache/ for this kind of call (e.g. "queries", "llm").

    `extra_options` is merged into LLM_OPTIONS for this call only; it enters the cache key only when
    given, so existing caches (e.g. the search queries) stay valid."""
    options = {**LLM_OPTIONS, **(extra_options or {})}
    # The cache key is a hash of everything that influences the answer: model, prompts, schema and
    # generation options. Changing any of them gives a new key, hence a fresh LLM call.
    key_parts = [model, system, prompt, schema, LLM_OPTIONS] + ([extra_options] if extra_options else [])
    key_src = json.dumps(key_parts, sort_keys=True)
    key = hashlib.sha256(key_src.encode()).hexdigest()
    path = CACHE_DIR / namespace / f"{key}.json"
    if path.exists():
        return json.loads(path.read_text())

    messages = ([{"role": "system", "content": system}] if system else []) + \
               [{"role": "user", "content": prompt}]
    for attempt in range(4):  # the local llama runner occasionally crashes under memory pressure
        try:
            resp = _get_client().chat(model=model, messages=messages, format=schema,
                                      options=options)
            break
        except Exception:
            if attempt == 3:
                raise
            time.sleep(5 * (attempt + 1))  # wait 5, 10, 15 s before retrying
    content = resp.message.content
    try:
        out = json.loads(content)
    except json.JSONDecodeError:
        out = {"_raw": content}  # should not happen with a schema; kept so callers can inspect it
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(out))
    return out
