"""Stratified sampling of health claims from PUBHEALTH."""
import re

import pandas as pd

from .config import CLEANED_DATASET_PATH, LABELS, SAMPLE_PATH, SAMPLE_PER_LABEL, SEED

HEALTH_SUBJECTS = re.compile(
    r"health|medic|disease|cancer|vaccin|nutrition|diet|drug|covid|coronavirus|virus|"
    r"obesity|diabet|heart|mental|pharma|hospital|food|fitness|pregnan|abortion|marijuana|"
    r"science|alzheimer|autism|flu|infect|epidem|pandemic|surgery|sleep",
    re.I,
)


def clean_claim(text: str) -> str:
    """Undo CSV double-quote escaping left in the raw PUBHEALTH claims."""
    t = str(text).strip()
    if len(t) > 1 and t[0] == t[-1] == '"':
        t = t[1:-1]
    return t.replace('""', '"').strip()


def sample_health_claims(per_label: int = SAMPLE_PER_LABEL, seed: int = SEED) -> pd.DataFrame:
    df = pd.read_csv(CLEANED_DATASET_PATH, sep="\t")
    df = df[df["label"].isin(LABELS)]
    df = df[df["subjects"].fillna("").str.contains(HEALTH_SUBJECTS)]
    # PUBHEALTH paragraphs are one of the evidence pools: require a usable main_text.
    df = df[df["main_text"].fillna("").str.split().str.len() >= 80]
    df = df[df["claim"].fillna("").str.split().str.len() >= 4]
    parts = [df[df["label"] == lab].sample(n=per_label, random_state=seed) for lab in LABELS]
    out = pd.concat(parts).reset_index(drop=True)
    out["claim_id"] = out["claim_id"].astype(str)
    out["claim"] = out["claim"].apply(clean_claim)
    SAMPLE_PATH.parent.mkdir(parents=True, exist_ok=True)
    out.to_csv(SAMPLE_PATH, sep="\t", index=False)
    return out


def load_sample() -> pd.DataFrame:
    if not SAMPLE_PATH.exists():
        return sample_health_claims()
    df = pd.read_csv(SAMPLE_PATH, sep="\t", dtype={"claim_id": str})
    return df
