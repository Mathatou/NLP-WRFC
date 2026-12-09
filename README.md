# NLP-WRFC
Web-Retrieval Fact-Checking of Health Claims --- What would be the best ranking system of health claims fact-checking to enable a maximum level of prevention ?

## Pipeline (`main.py`, package `wrfc/`)

| Stage | Command | What it does |
|---|---|---|
| sample | `python main.py sample` | 25 health claims per label (true/false/mixture/unproven) from the cleaned train split, filtered on health subjects → `SampledDataset/HealthSample.tsv` |
| pools | `python main.py pools` | gemma3 writes 3 search queries per claim → Serper (PUBHEALTH fact-checkers excluded in the query *and* post-filtered) → top-10 pages fetched + extracted → 150-word passages. PUBHEALTH `main_text` is chunked too (explicit verdict sentences removed). **Uses Serper credits (~3/claim).** |
| run | `python main.py run` | every ranker × pool through one fixed verifier, + no-evidence control, + multihop |
| evaluate | `python main.py evaluate` | `results/metrics.csv`, `results/summary.md`, `results/confusion/` |
| figure | `python main.py figure` | accuracy + 95% CI per pool × method for every verifier found (`results/`, `results_gemma3_12b/`) → `figures/verifier_comparison.png` / `.pdf`, plus per-label, error-category, dataset-statistics and latency figures |
| stats | `python main.py stats` | pool sizes, passage length per source, label distribution → `results/dataset_stats.md` |
| latency | `python main.py latency [--pool web]` | ranking time per method (CPU), + verifier time from the run logs → `results/latency.md` |
| errors | `python main.py errors [--condition bm25@web]` | 30 mismatches stratified by gold label, with LLM-suggested category (retrieval / verifier / stale) to confirm by hand |

`python main.py all` chains everything; `--limit N` runs on N claims per label (smoke test).
Everything is cached under `cache/` (search results, pages, LLM calls), so re-running never re-spends credits.

### Conditions
* **Rankers** (`wrfc/rankers.py`): `baseline` (API snippets of the top-k pages, no reranking; lead paragraphs on the PUBHEALTH pool), `random` (random passages — verifier baseline), `bm25`, `bm25_qe` (BM25 + LLM query rewriting: claim expanded with the generated queries), `dense` (bge-small bi-encoder), `cross` (MiniLM-L6 MS-MARCO cross-encoder).
* **Pools**: `combined` (PUBHEALTH paragraphs + web), `web` only, `pubhealth` only → the ablation.
* **Controlled pools** (built by `python main.py pools` from the cached searches, no new credits;
  `cache/pools_extra/`). The *gold paragraph* is the chunk of the claim's own article most similar
  (bge-small) to the expert explanation.
  * `pubhealth_hard`: the whole own article + chunks of random other PUBHEALTH health articles,
    padded to the size of the claim's web pool, so retrieval is as hard as on the web.
  * `combined_gold`: the gold chunk + the claim's web passages + other-article chunks (as many as
    the own article's non-gold chunks, so it has the size of the old `combined` pool).
  * No `baseline` there (no search-API snippets); `gold_recall` = share of claims whose gold chunk
    reaches the top-k.
* **Controls**: `no_evidence`, `random@<pool>`.
* **Multihop** (`wrfc/multihop.py`): hop 1 ranks PUBHEALTH paragraphs only; the LLM judges whether they suffice to verify/dispute the claim; if not, it writes follow-up queries → web search → re-rank PUBHEALTH + new web passages. Uses the best ranker on `combined` (or `--multihop-method`).
* **Verifier** (`wrfc/verifier.py`): gemma3:4b via Ollama, temperature 0, output constrained by JSON schema to `{"rationale": "<≤2 sentences>", "label": "true|false|mixture|unproven"}` (rationale written first, label forced to the 4 classes). v1 (label only) results are kept in `results_v1_label_only/`: it never predicted `unproven` when given evidence and over-used `mixture`. Change with `WRFC_VERIFIER=<ollama model>`; point at a remote GPU (e.g. Kaggle) with `OLLAMA_HOST`.

### Metrics
Verifiability rate (accuracy) with bootstrap 95% CI, macro-F1, per-label recall, predicted-label distribution, exact McNemar p-values vs. `no_evidence` and vs. `random` on the same pool, and `expl_sim` (max cosine between the gold journalist explanation and the top-k evidence) as a gold-free retrieval-quality proxy.

### Known limitations
* PUBHEALTH `main_text` is the fact-check article itself: explicit ratings are scrubbed but its reasoning remains, so the `pubhealth`/`combined` pools are partially leaky by construction.
* ~1/3 of pages refuse automated fetching (HTTP 403, e.g. cdc.gov); those pages contribute their search snippet as a single passage.

### Comparing verifiers
`WRFC_VERIFIER=gemma3:12b python main.py run` writes to `results_gemma3_12b/` (gemma3:4b keeps `results/`).
`--conditions no_evidence,bm25@combined,bm25@web` runs a subset (add `multihop` to include it);
`--skip-multihop` avoids new Serper searches (a new verifier writes new follow-up queries).
Everything else (search results, pages, pools) is reused from `cache/`.
