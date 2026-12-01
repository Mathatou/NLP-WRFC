"""Two-stage (multihop) retrieval.

Hop 1: rank PUBHEALTH paragraphs only, ask the LLM whether this evidence suffices to verify or
       dispute the claim.
Hop 2: if not, the LLM writes follow-up queries targeting the missing evidence; those are searched on
       the web (fact-checkers excluded), chunked, merged with the hop-1 pool and re-ranked.
The final label always comes from the same fixed verifier.
"""
import json

from .config import CACHE_DIR, TOP_K
from .llm import chat_json
from .pools import web_passages
from .rankers import RANKERS
from .verifier import format_evidence, verify_detail

SUFFICIENCY_SCHEMA = {
    "type": "object",
    "properties": {
        "sufficient": {"type": "boolean"},
        "missing": {"type": "string"},
        "queries": {"type": "array", "items": {"type": "string"}, "maxItems": 3},
    },
    "required": ["sufficient", "missing", "queries"],
}


def check_sufficiency(claim: str, passages: list[dict]) -> dict:
    prompt = (
        f"Claim: \"{claim}\"\n\nEvidence:\n{format_evidence(passages)}\n\n"
        "Is this evidence enough to confidently verify OR dispute the claim (including concluding "
        "that the claim lacks scientific support)? If yes, set \"sufficient\": true, \"missing\": \"\" "
        "and \"queries\": []. If not, set \"sufficient\": false, describe in \"missing\" what "
        "information is lacking, and give 1-3 short web search queries (keywords, no 'fact check' "
        "or 'hoax') that would find it.\n"
        'Answer only with JSON: {"sufficient": ..., "missing": ..., "queries": [...]}'
    )
    return chat_json(prompt, SUFFICIENCY_SCHEMA, namespace="multihop")


def run_multihop(row, pool: dict, method: str, k: int = TOP_K) -> dict:
    ranker = RANKERS[method]
    ctx = dict(claim_id=row["claim_id"], queries=pool["queries"], snippets=pool["snippets"])
    hop1 = ranker(row["claim"], pool["pubhealth"], k, pool_name="pubhealth", **ctx)
    suff = check_sufficiency(row["claim"], hop1)
    record = {"claim_id": row["claim_id"], "sufficient_hop1": bool(suff.get("sufficient")),
              "missing": suff.get("missing", ""), "hop2_queries": [], "n_hop2_passages": 0}
    evidence = hop1
    if not record["sufficient_hop1"]:
        queries = [q for q in suff.get("queries", []) if isinstance(q, str) and q.strip()][:3] \
                  or pool["queries"]
        cache = CACHE_DIR / "hop2" / f"{row['claim_id']}.json"
        if cache.exists():
            hop2 = json.loads(cache.read_text())
        else:
            hop2, _ = web_passages(queries, tag="hop2")
            cache.parent.mkdir(parents=True, exist_ok=True)
            cache.write_text(json.dumps(hop2))
        record.update(hop2_queries=queries, n_hop2_passages=len(hop2))
        if hop2:
            evidence = ranker(row["claim"], pool["pubhealth"] + hop2, k, pool_name="combined", **ctx)
    record["evidence"] = evidence
    v = verify_detail(row["claim"], evidence)
    record.update(pred=v["label"], rationale=v["rationale"])
    return record
