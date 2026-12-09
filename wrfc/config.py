"""Central configuration for the WRFC pipeline.

Every tunable number of the experiment lives here, so that the other modules never hard-code a
setting. Changing a value here changes it everywhere (search, chunking, ranking, verification).

Note on caching: LLM answers are cached under a key that includes LLM_OPTIONS and the exact prompt,
and searches under a key that includes the exact query. Changing LLM_OPTIONS, the query prompt or
the search settings therefore invalidates the caches and re-spends Serper credits.
"""
import os
from pathlib import Path

# --- Paths ------------------------------------------------------------------
ROOT = Path(__file__).resolve().parent.parent          # project root (the folder above wrfc/)
CLEANED_DATASET_PATH = ROOT / "SampledDataset" / "CleanedTrainDataset.tsv"  # PUBHEALTH train split
SAMPLE_PATH = ROOT / "SampledDataset" / "HealthSample.tsv"  # our 100-claim sample (written by data.py)
CACHE_DIR = ROOT / "cache"          # API / LLM / page caches (re-runs are free)

# --- Sample -----------------------------------------------------------------
LABELS = ["true", "false", "mixture", "unproven"]  # the four PUBHEALTH veracity labels
SAMPLE_PER_LABEL = 25    # balanced sample: 25 claims per label -> 100 claims, chance = 25 %
SEED = 42                # seed for the sample and the bootstrap

# --- Web search -----------------------------------------------------------
# Fact-checking sites PUBHEALTH is sourced from: excluded to avoid leaking the answer.
# They are excluded inside the Google query itself with "-site:" operators (see search.py).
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
BLACKLIST = PUBHEALTH_SOURCES + EXTRA_FACTCHECKERS  # every result from these domains is dropped

N_QUERIES = 3            # LLM-generated search queries per claim
RESULTS_PER_QUERY = 10   # Serper results per query
N_PAGES = 10             # top-N unique pages fetched per claim

# --- Passages ---------------------------------------------------------------
# Pages and articles are cut into overlapping windows of words ("chunks" or "passages").
CHUNK_WORDS = 150        # words per passage
CHUNK_STRIDE = 120       # a new passage starts every 120 words, so consecutive ones overlap by 30
MIN_CHUNK_WORDS = 30     # shorter leftovers (e.g. the tail of a page) are dropped
MAX_CHUNKS_PER_PAGE = 40 # caps very long pages so that one page cannot flood the pool

TOP_K = 5                # number of passages every selection method hands to the verifier

# --- Models -----------------------------------------------------------------
# The verifier is chosen with an environment variable, e.g.  WRFC_VERIFIER=gemma3:12b python main.py run
VERIFIER_MODEL = os.environ.get("WRFC_VERIFIER", "gemma3:4b")
# One results folder per verifier model, so comparing verifiers never overwrites a run.
# gemma3:4b keeps the original "results/" folder; override with WRFC_RESULTS_DIR.
RESULTS_DIR = ROOT / os.environ.get(
    "WRFC_RESULTS_DIR",
    "results" if VERIFIER_MODEL == "gemma3:4b"
    else "results_" + VERIFIER_MODEL.replace(":", "_").replace("/", "_"))
# Deterministic generation: temperature 0 and a fixed seed, so a re-run gives the same answers.
# num_ctx is the context window in tokens (claim + 5 passages + instructions fit in 4096).
LLM_OPTIONS = {"temperature": 0, "seed": 0, "num_ctx": 4096}
# Dense bi-encoder: embeds claim and passages separately, ranks by cosine similarity.
DENSE_MODEL = "BAAI/bge-small-en-v1.5"
# bge models expect this instruction in front of a *query* (not in front of passages).
DENSE_QUERY_PREFIX = "Represent this sentence for searching relevant passages: "
# Cross-encoder: reads (claim, passage) together and outputs a relevance score; trained on MS MARCO.
CROSS_MODEL = "cross-encoder/ms-marco-MiniLM-L-6-v2"


def serper_key() -> str:
    """Return the Serper.dev API key, from $SERPER_API_KEY or from APIKEY.txt (never committed)."""
    key = os.environ.get("SERPER_API_KEY")
    if key:
        return key.strip()
    path = ROOT / "APIKEY.txt"
    if not path.exists():
        raise FileNotFoundError("Set SERPER_API_KEY or create APIKEY.txt with your Serper key.")
    return path.read_text().strip()
