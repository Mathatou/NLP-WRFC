"""Stratified sampling of health claims from PUBHEALTH.

PUBHEALTH mixes health claims with general news, and its labels are skewed (66 % "true" among
health claims). We keep health claims only and draw the same number per label, so that a verifier
cannot score well by always answering the majority label, and chance level is exactly 25 %.
"""
import re

import pandas as pd

from .config import CLEANED_DATASET_PATH, LABELS, SAMPLE_PATH, SAMPLE_PER_LABEL, SEED

# A claim counts as a health claim if its PUBHEALTH "subjects" field matches one of these word
# stems (case-insensitive), e.g. "vaccin" matches "vaccine", "vaccines", "vaccination".
HEALTH_SUBJECTS = re.compile(
    r"health|medic|disease|cancer|vaccin|nutrition|diet|drug|covid|coronavirus|virus|"
    r"obesity|diabet|heart|mental|pharma|hospital|food|fitness|pregnan|abortion|marijuana|"
    r"science|alzheimer|autism|flu|infect|epidem|pandemic|surgery|sleep",
    re.I,
)


def clean_claim(text: str) -> str:
    """Undo CSV double-quote escaping left in the raw PUBHEALTH claims.

    Example: '"She said ""no"" to the vaccine"'  ->  'She said "no" to the vaccine'
    """
    t = str(text).strip()
    if len(t) > 1 and t[0] == t[-1] == '"':  # strip one pair of surrounding quotes
        t = t[1:-1]
    return t.replace('""', '"').strip()       # "" is how CSV escapes a single "


def sample_health_claims(per_label: int = SAMPLE_PER_LABEL, seed: int = SEED) -> pd.DataFrame:
    """Draw `per_label` health claims per label, save them to SAMPLE_PATH and return them."""
    df = pd.read_csv(CLEANED_DATASET_PATH, sep="\t")
    df = df[df["label"].isin(LABELS)]                                # drop malformed labels
    df = df[df["subjects"].fillna("").str.contains(HEALTH_SUBJECTS)]  # health claims only
    # PUBHEALTH paragraphs are one of the evidence pools: require a usable main_text.
    df = df[df["main_text"].fillna("").str.split().str.len() >= 80]
    df = df[df["claim"].fillna("").str.split().str.len() >= 4]       # drop near-empty claims
    # Same seed for every label: the sample is reproducible.
    parts = [df[df["label"] == lab].sample(n=per_label, random_state=seed) for lab in LABELS]
    out = pd.concat(parts).reset_index(drop=True)
    out["claim_id"] = out["claim_id"].astype(str)  # ids are used in file names: keep them as text
    out["claim"] = out["claim"].apply(clean_claim)
    SAMPLE_PATH.parent.mkdir(parents=True, exist_ok=True)
    out.to_csv(SAMPLE_PATH, sep="\t", index=False)
    return out


def load_sample() -> pd.DataFrame:
    """Load the saved sample, drawing it first if it does not exist yet.

    Always reuse the saved file: re-sampling would give other claims and invalidate every cache.
    """
    if not SAMPLE_PATH.exists():
        return sample_health_claims()
    df = pd.read_csv(SAMPLE_PATH, sep="\t", dtype={"claim_id": str})
    return df
