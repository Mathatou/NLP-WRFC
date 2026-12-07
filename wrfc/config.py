"""Central configuration for the WRFC pipeline."""
import os
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
CLEANED_DATASET_PATH = ROOT / "SampledDataset" / "CleanedTrainDataset.tsv"
SAMPLE_PATH = ROOT / "SampledDataset" / "HealthSample.tsv"
CACHE_DIR = ROOT / "cache"          # API / LLM / page caches (re-runs are free)

LABELS = ["true", "false", "mixture", "unproven"]
SAMPLE_PER_LABEL = 25
SEED = 42

# --- Web search -----------------------------------------------------------
# Fact-checking sites PUBHEALTH is sourced from: excluded to avoid leaking the answer.
PUBHEALTH_SOURCES = [
    "snopes.com", "politifact.com", "truthorfiction.com", "factcheck.org",
    "fullfact.org", "apnews.com", "reuters.com", "healthnewsreview.org",
]
# Other fact-checkers that would hand the verifier a ready-made verdict.
# Only applied as a post-filter (Google limits query length).
EXTRA_FACTCHECKERS = [
    "leadstories.com", "healthfeedback.org", "sciencefeedback.co", "factcheck.afp.com",
    "checkyourfact.com", "web.archive.org", "archive.ph", "archive.is",
]
BLACKLIST = PUBHEALTH_SOURCES + EXTRA_FACTCHECKERS

N_QUERIES = 3            # LLM-generated search queries per claim
RESULTS_PER_QUERY = 10   # Serper results per query
N_PAGES = 10             # top-N unique pages fetched per claim

# --- Passages ---------------------------------------------------------------
CHUNK_WORDS = 150
CHUNK_STRIDE = 120
MIN_CHUNK_WORDS = 30
MAX_CHUNKS_PER_PAGE = 40

TOP_K = 5

# --- Models -----------------------------------------------------------------
VERIFIER_MODEL = os.environ.get("WRFC_VERIFIER", "gemma3:4b")
# One results folder per verifier model, so comparing verifiers never overwrites a run.
# gemma3:4b keeps the original "results/" folder; override with WRFC_RESULTS_DIR.
RESULTS_DIR = ROOT / os.environ.get(
    "WRFC_RESULTS_DIR",
    "results" if VERIFIER_MODEL == "gemma3:4b"
    else "results_" + VERIFIER_MODEL.replace(":", "_").replace("/", "_"))
LLM_OPTIONS = {"temperature": 0, "seed": 0, "num_ctx": 4096}
DENSE_MODEL = "BAAI/bge-small-en-v1.5"
DENSE_QUERY_PREFIX = "Represent this sentence for searching relevant passages: "
CROSS_MODEL = "cross-encoder/ms-marco-MiniLM-L-6-v2"


def serper_key() -> str:
    key = os.environ.get("SERPER_API_KEY")
    if key:
        return key.strip()
    path = ROOT / "APIKEY.txt"
    if not path.exists():
        raise FileNotFoundError("Set SERPER_API_KEY or create APIKEY.txt with your Serper key.")
    return path.read_text().strip()
