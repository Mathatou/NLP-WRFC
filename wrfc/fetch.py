"""Fetch web pages and extract their main text + publication date (cached).

Step 2 of the pipeline: each URL returned by the search is downloaded once, and trafilatura keeps
only the article body (no menus, ads, comments or tables). Failures are cached too, so a page that
refused us is not retried on every run.
"""
import hashlib
import json
from concurrent.futures import ThreadPoolExecutor

import httpx
import trafilatura

from .config import CACHE_DIR

# A normal browser's headers: some sites reject requests with a default library User-Agent.
# We do not try anything beyond this: pages that still refuse (HTTP 403, bot protection) are
# left out and only contribute their search snippet (see pools.web_passages).
HEADERS = {
    "User-Agent": "Mozilla/5.0 (X11; Linux x86_64) AppleWebKit/537.36 "
                  "(KHTML, like Gecko) Chrome/124.0 Safari/537.36",
    "Accept-Language": "en-US,en;q=0.9",
}
MAX_BYTES = 3_000_000  # only the first 3 MB of a page are parsed (protects against huge pages)


def fetch_page(url: str) -> dict:
    """{'url', 'text', 'date', 'title', 'error'}; text is '' on failure.

    'error' explains a failure: "http 403", "content-type application/pdf", "extraction failed",
    or a network exception. The result is cached under a hash of the URL.
    """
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
        elif "html" not in ctype:          # PDFs, images, ...: not parsed
            out["error"] = f"content-type {ctype}"
        else:
            # trafilatura finds the main content of the page and its metadata (title, date).
            # favor_precision: rather miss some text than include boilerplate.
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
    """Fetch several pages in parallel (8 at a time); results keep the order of `urls`."""
    with ThreadPoolExecutor(workers) as ex:
        return list(ex.map(fetch_page, urls))
