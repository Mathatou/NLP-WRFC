"""The single, fixed LLM verifier: claim + evidence -> one PUBHEALTH label (strict JSON)."""
from .config import LABELS
from .llm import chat_json

SYSTEM = (
    "You are a careful fact-checker of public-health claims. You judge a claim using the "
    "evidence passages you are given."
)

LABEL_DEFS = (
    "- true: the claim is accurate and supported.\n"
    "- false: the claim is inaccurate or contradicted.\n"
    "- mixture: the claim is partly true and partly false, or only true with major qualifications.\n"
    "- unproven: there is not enough reliable evidence to prove or disprove the claim."
)

LABEL_SCHEMA = {
    "type": "object",
    "properties": {"label": {"type": "string", "enum": LABELS}},
    "required": ["label"],
}

MAX_PASSAGE_WORDS = 180


def format_evidence(passages: list[dict]) -> str:
    if not passages:
        return "(no evidence provided)"
    lines = []
    for i, p in enumerate(passages, 1):
        words = p["text"].split()
        text = " ".join(words[:MAX_PASSAGE_WORDS]) + (" ..." if len(words) > MAX_PASSAGE_WORDS else "")
        meta = p.get("domain") or "unknown source"
        if p.get("date"):
            meta += f", {p['date']}"
        lines.append(f"[{i}] ({meta}) {text}")
    return "\n\n".join(lines)


def build_prompt(claim: str, passages: list[dict]) -> str:
    return (
        f"Claim: \"{claim}\"\n\n"
        f"Evidence:\n{format_evidence(passages)}\n\n"
        "Decide the veracity of the claim. Base your decision on the evidence; if the evidence "
        "is missing or irrelevant, use your best judgement.\n"
        f"Labels:\n{LABEL_DEFS}\n\n"
        'Answer only with JSON: {"label": "<true|false|mixture|unproven>"}'
    )


def verify(claim: str, passages: list[dict]) -> str:
    out = chat_json(build_prompt(claim, passages), LABEL_SCHEMA, system=SYSTEM, namespace="verifier")
    label = str(out.get("label", "")).strip().lower()
    return label if label in LABELS else "invalid"
