"""The single, fixed LLM verifier: claim + evidence -> one PUBHEALTH label (strict JSON).

The model writes a short rationale *before* the label (the schema fixes that order), which gives a
small model room to reason and leaves a trace for the error analysis. The label is still forced to
one of the four PUBHEALTH classes.
"""
from .config import LABELS
from .llm import chat_json

SYSTEM = (
    "You are a careful fact-checker of public-health claims. You judge a claim using the "
    "evidence passages you are given."
)

LABEL_DEFS = (
    "- true: the claim's main assertion is accurate.\n"
    "- false: the claim's main assertion is wrong or contradicted.\n"
    "- mixture: the claim combines accurate and inaccurate parts (e.g. a real finding that is "
    "exaggerated, or a correct fact used for a misleading conclusion). Only choose it when you can "
    "name both a true part and a false part; do not use it as a hedge when you are unsure.\n"
    "- unproven: the claim asserts something (often a cause, cure or risk) that the available "
    "science or reporting cannot confirm or refute, e.g. the support is anecdotal, preliminary, "
    "disputed or missing. This describes the state of knowledge about the claim in the world, "
    "not whether passages were given to you."
)

LABEL_SCHEMA = {
    "type": "object",
    "properties": {
        "rationale": {"type": "string"},
        "label": {"type": "string", "enum": LABELS},
    },
    "required": ["rationale", "label"],
}

GEN_OPTIONS = {"num_predict": 256}  # caps the rationale; the label follows it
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
        "Decide the veracity of the claim. Base your decision on the evidence. If the evidence is "
        "missing or irrelevant, rely on your own knowledge: never choose 'unproven' merely because "
        "no useful passages were given.\n"
        f"Labels:\n{LABEL_DEFS}\n\n"
        "Rule: if the claim asserts a cause, effect, cure or risk and the evidence says this link "
        "has not been established (no conclusive studies, insufficient data, only anecdotes or "
        "ongoing investigation), choose 'unproven' rather than 'mixture' or 'false'.\n\n"
        "First write a rationale of at most two sentences on what is known about the claim's main "
        "assertion, then give the label.\n"
        'Answer only with JSON: {"rationale": "...", "label": "<true|false|mixture|unproven>"}'
    )


def verify_detail(claim: str, passages: list[dict]) -> dict:
    """{'label': one of LABELS or 'invalid', 'rationale': str}"""
    out = chat_json(build_prompt(claim, passages), LABEL_SCHEMA, system=SYSTEM,
                    namespace="verifier", extra_options=GEN_OPTIONS)
    label = str(out.get("label", "")).strip().lower()
    return {"label": label if label in LABELS else "invalid",
            "rationale": str(out.get("rationale", out.get("_raw", ""))).strip()}


def verify(claim: str, passages: list[dict]) -> str:
    return verify_detail(claim, passages)["label"]
