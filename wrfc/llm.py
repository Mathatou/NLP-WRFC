"""Thin, disk-cached wrapper around Ollama with JSON-schema-constrained output."""
import hashlib
import json
import time

from ollama import Client

from .config import CACHE_DIR, LLM_OPTIONS, VERIFIER_MODEL

_client = None


def _get_client() -> Client:
    global _client
    if _client is None:
        _client = Client()
    return _client


def chat_json(prompt: str, schema: dict, system: str | None = None,
              model: str = VERIFIER_MODEL, namespace: str = "llm",
              extra_options: dict | None = None) -> dict:
    """Return the parsed JSON object produced by the model (cached on disk).

    `extra_options` is merged into LLM_OPTIONS for this call only; it enters the cache key only when
    given, so existing caches (e.g. the search queries) stay valid."""
    options = {**LLM_OPTIONS, **(extra_options or {})}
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
            time.sleep(5 * (attempt + 1))
    content = resp.message.content
    try:
        out = json.loads(content)
    except json.JSONDecodeError:
        out = {"_raw": content}
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(out))
    return out
