"""Fetch web pages and extract their main text + publication date (cached)."""
import hashlib
import json
from concurrent.futures import ThreadPoolExecutor

import httpx
import trafilatura

from .config import CACHE_DIR

HEADERS = {
    "User-Agent": "Mozilla/5.0 (X11; Linux x86_64) AppleWebKit/537.36 "
                  "(KHTML, like Gecko) Chrome/124.0 Safari/537.36",
    "Accept-Language": "en-US,en;q=0.9",
}
MAX_BYTES = 3_000_000


def fetch_page(url: str) -> dict:
    """{'url', 'text', 'date', 'title', 'error'}; text is '' on failure."""
    key = hashlib.sha256(url.encode()).hexdigest()
    path = CACHE_DIR / "pages" / f"{key}.json"
    if path.exists():
        return json.loads(path.read_text())
    out = {"url": url, "text": "", "date": None, "title": None, "error": None}
    try:
        with httpx.Client(headers=HEADERS, follow_redirects=True, timeout=20) as c:
            r = c.get(url)
        ctype = r.headers.get("content-type", "")
        if r.status_code != 200:
            out["error"] = f"http {r.status_code}"
        elif "html" not in ctype:
            out["error"] = f"content-type {ctype}"
        else:
            extracted = trafilatura.extract(r.content[:MAX_BYTES], url=url, output_format="json",
                                            with_metadata=True, include_comments=False,
                                            include_tables=False, favor_precision=True)
            if extracted:
                meta = json.loads(extracted)
                out.update(text=meta.get("text") or "", date=meta.get("date"),
                           title=meta.get("title"))
            else:
                out["error"] = "extraction failed"
    except Exception as e:  # network errors, decoding errors, ...
        out["error"] = f"{type(e).__name__}: {e}"[:300]
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(out))
    return out


def fetch_pages(urls: list[str], workers: int = 8) -> list[dict]:
    with ThreadPoolExecutor(workers) as ex:
        return list(ex.map(fetch_page, urls))
