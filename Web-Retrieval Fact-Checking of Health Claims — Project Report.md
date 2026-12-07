# Web-Retrieval Fact-Checking of Health Claims

AUBRY Mathias, CHENAL Hadrien · Dec 5, 2026

## 1. Experimental conditions

Each condition is one way of choosing 5 passages from one evidence pool; 19 conditions were run with each verifier, every one on the same 100 claims.

**Selection methods.** All rank passages against the claim text.

| Method | How it picks the top 5 |
| --- | --- |
| Baseline | No ranking: the search API's own snippets of its top 5 pages (web pool), or the first 5 paragraphs of the article (PUBHEALTH pool). |
| Random (control) | 5 passages drawn at random from the pool, with a fixed seed per claim. |
| BM25 | Lexical scoring (Okapi BM25) of the claim's words against each passage. |
| BM25 + query expansion | BM25 with the claim expanded by the 3 LLM-written search queries (LLM query rewriting). |
| Dense bi-encoder | Cosine similarity between embeddings from BAAI/bge-small-en-v1.5. |
| Cross-encoder | Each (claim, passage) pair scored by cross-encoder/ms-marco-MiniLM-L-6-v2, over the whole pool. |

**Evidence pools.** *Combined*: PUBHEALTH paragraphs and web passages together. *Web*: web passages only (median 102 per claim). *PUBHEALTH*: article paragraphs only (median 6 per claim, so with k = 5 most methods return nearly the whole pool).

**Controls.** *No evidence*: the verifier answers from its own knowledge. *Random*: random passages from the same pool, the baseline that a ranking method must beat.

**Multihop.** Stage 1 ranks PUBHEALTH paragraphs only and asks the LLM whether they suffice to verify or dispute the claim. If not, the LLM writes up to 3 follow-up queries targeting the missing information; the new web results are chunked, merged with the PUBHEALTH paragraphs and re-ranked (with BM25) before verification.

**Verifiers.** We ran three verifier versions, all through Ollama at temperature 0:

1. **v1:** gemma3:4b, label-only output.
2. **v2:** gemma3:4b, rationale first, sharper label definitions and an explicit rule for "unproven". All 4B numbers below are v2 unless stated.
3. **12B:** gemma3:12b with the v2 prompt, run on a Kaggle GPU.

**Metrics.** *Verifiability rate*: accuracy against the gold label, with a 95% bootstrap confidence interval (2,000 resamples). Macro-F1 and per-label accuracy, to catch a verifier that scores well by favouring one label. Exact McNemar tests on paired predictions, against no evidence and against random evidence from the same pool. *expl\_sim*: the highest cosine similarity between the gold explanation and any of the 5 passages, a retrieval-quality signal that does not depend on the verifier.

## 2. Results

Ranked evidence beats no evidence and random evidence only in the combined pool; on web-only evidence nothing beats either control, with either verifier.

&#91;image: Verifiability rate by evidence pool and ranking method, gemma3:4b vs gemma3:12b\]

*Figure 2. Verifiability rate for every method and pool, with both verifiers. Dots are accuracy, lines 95% bootstrap confidence intervals; dashed lines are each verifier's no-evidence score; the grey row is the random-evidence control.*

The paired tests below compare two conditions on the same 100 claims (exact McNemar test). With 100 claims, a 95% confidence interval spans about ±10 points, so only gaps of roughly 15 points reach significance.

*How to read p.* The test ignores claims that both conditions get right or both get wrong, and counts only the claims where they disagree. If the two conditions were equally good, each disagreement would be a coin flip. The p-value is the probability of a split at least as uneven as the one observed under that assumption. We call a difference significant when p < 0.05. A p-value says how unlikely the gap is to be chance, not how large it is, and not the probability that a hypothesis is true. The table holds about 20 tests, so at the 0.05 threshold roughly one could pass by chance alone: values well below it (0.002–0.006) are solid, values close to it (0.017–0.028) should be read with more caution.

| Comparison | gemma3:4b | gemma3:12b |
| --- | --- | --- |
| BM25 (combined) vs no evidence | 55% vs 34%, p = 0.004 | 60% vs 39%, p = 0.002 |
| BM25 (combined) vs random (combined) | 55% vs 37%, p = 0.006 | 60% vs 44%, p = 0.026 |
| Cross-encoder (combined) vs random (combined) | 45% vs 37%, p = 0.24 | 59% vs 44%, p = 0.017 |
| BM25 + query exp. (combined) vs random (combined) | 49% vs 37%, p = 0.09 | 59% vs 44%, p = 0.028 |
| Dense (combined) vs random (combined) | 46% vs 37%, p = 0.16 | 55% vs 44%, p = 0.11 |
| BM25 vs cross-encoder (combined) | 55% vs 45%, p = 0.052 | 60% vs 59%, p = 1.0 |
| BM25 vs dense (combined) | 55% vs 46%, p = 0.15 | 60% vs 55%, p = 0.36 |
| BM25: combined vs web | 55% vs 42%, p = 0.019 | 60% vs 45%, p = 0.014 |
| BM25 (web) vs no evidence | 42% vs 34%, p = 0.28 | 45% vs 39%, p = 0.43 |
| BM25 (web) vs random (web) | 42% vs 42%, p = 1.0 | 45% vs 47%, p = 0.85 |

Four findings hold with both verifiers:

1. **Evidence helps only when PUBHEALTH text is in the pool.** BM25 over the combined pool beats both controls by 16–21 points. The same method on web-only evidence loses 13–15 points (p ≤ 0.019).
2. **Web-only evidence is no better than no evidence.** Every web method scores 32–47%; none beats no evidence or random web passages.
3. **The ranking method matters little.** Within the combined pool, the 12B verifier puts BM25, query expansion and cross-encoder within one point of each other. With the 4B verifier, BM25 led by 9–10 points, but that lead did not survive the stronger verifier.
4. **Rankers do find better evidence than chance.** expl\_sim rises from 0.73 (random web passages) to 0.77–0.78 for the web rankers, and from 0.75 to 0.83 in the combined pool. The verifier does not turn this into correct web labels.

The larger verifier helps everywhere: accuracy rises by 1 to 14 points across the 19 conditions, significantly so in four (cross-encoder on the combined and PUBHEALTH pools, dense on the PUBHEALTH and web pools).

## 3. Per-label behaviour

Aggregate accuracy hides a verifier that uses only some of the four labels; per-label accuracy shows each verifier version has a different blind spot.

&#91;image: Accuracy per gold label for BM25, three verifier versions, combined and web pools\]

*Figure 3. Accuracy per gold label with BM25, for the three verifier versions. v1 never gets an unproven claim right when given evidence; the 12B verifier is strongest on true and mixture claims; on web-only evidence every version fails on false claims.*

- **v1 never predicted "unproven" when given evidence** (0% accuracy on unproven claims) and answered "mixture" 51–67% of the time. Its high accuracy on mixture claims was guessing, not skill. Without evidence it did the opposite, answering "unproven" for 78% of claims.
- **v2 fixed this with the prompt alone.** Asking for a short rationale before the label, defining "unproven" as the state of scientific knowledge (not the absence of passages), and adding an explicit rule raised unproven accuracy to 52% (BM25, combined) and macro-F1 from 0.47 to 0.56, with accuracy unchanged (54% → 55%).
- **The 12B verifier trades back.** It is better on true, false and mixture claims but falls to 20% on unproven claims, again leaning on "mixture" (47% of predictions). Unproven vs mixture stays the hardest distinction for every verifier.
- **False claims fail on web evidence.** With BM25 on the web pool, accuracy on false claims is 16% (4B) and 20% (12B), against 44% and 56% when PUBHEALTH text is available. Without a refuting passage, the verifier calls a false claim "unproven" (4B) or "mixture" (12B).

The no-evidence control also changes meaning across verifiers. The 4B verifier answers "unproven" for 81% of claims, so its 34% mostly reflects that default. The 12B verifier spreads its answers over all four labels and reaches 39% from its own knowledge, which may include memorised fact-checks from 2010–2020.

## 4. Ablation and multihop

PUBHEALTH paragraphs alone verify as well as PUBHEALTH plus web, and adding a second, targeted web search on top gives nothing measurable.

| Configuration (BM25) | gemma3:4b | gemma3:12b |
| --- | --- | --- |
| PUBHEALTH only | 50% | 60% |
| PUBHEALTH + web (combined) | 55% | 60% |
| Web only | 42% | 45% |
| Multihop: PUBHEALTH, then web if insufficient | 55% | 58% |
| Share of claims sent to the second (web) stage | 73% | 58% |

- **PUBHEALTH only ≈ combined > web only.** For the 12B verifier, PUBHEALTH-only beats web-only by 15 points (p = 0.017). Part of this advantage is leakage by construction: the PUBHEALTH paragraphs are the fact-check article itself. We removed sentences that state the verdict, but its reasoning remains.
- **Ranking cannot matter in the PUBHEALTH pool.** The median article yields 6 passages and k = 5, so every method returns nearly the same passages; random selection scores 63% with the 12B verifier, level with the best method.
- **Multihop matches single-stage retrieval but does not beat it** (12B: 58% vs 60% for both PUBHEALTH-only and combined, p ≥ 0.77). The larger model judges PUBHEALTH evidence sufficient more often (42% of claims vs 27% for the 4B), and when it does search, the web passages it adds are no more useful than in the web-only condition.

## 5. Error analysis

Web-only errors are mostly retrieval failures, while errors with PUBHEALTH evidence are mostly the verifier's: the web limits what can be verified, and the verifier limits how much of the available evidence is used.

We hand-labelled the mismatches of the 12B verifier with BM25: 28 on the web pool and 23 on the combined pool, sampled up to 7 per gold label. For each one we noted the fact that decides the gold label (from the journalist's explanation), then checked whether it appears in the 5 passages:

- **Retrieval:** the deciding fact is not in the passages.
- **Stale:** the passages describe a different period, and that changes the answer.
- **Verifier:** the fact is there, but the verifier misjudged it.
- **Label:** the gold label depends on something outside the claim's wording. All 9 cases are healthnewsreview.org items, whose label rates a press release's reporting rather than the finding.

&#91;image: Manual error categories: web only vs PUBHEALTH + web\]

*Figure 4. Manual error categories for the gemma3:12b verifier with BM25, per evidence pool.*

- **False claims cannot be refuted from the open web.** 5 of the 7 false-claim errors on the web pool are retrieval failures. With fact-checking sites excluded, the refutation is often nowhere else.
- **With PUBHEALTH text, there were no retrieval failures.** 17 of 23 errors were the verifier hedging with "mixture" on claims that are clearly true or unproven given the article.
- **Stale evidence is rare but harmful.** In all 3 stale web cases, the no-evidence run was correct: the outdated passages turned a right answer into a wrong one.
- **The LLM could not triage its own errors.** Asked to categorise each mismatch, gemma3:12b answered "verifier" for 50 of 51 and agreed with the manual labels on only 25% of web cases.

| Claim (gold → predicted, pool) | What the evidence showed | Category |
| --- | --- | --- |
| "Johns Hopkins University published this 'excellent summary' on avoiding COVID-19" (false → unproven, web) | Passages about Johns Hopkins webinars; nothing about the fake list or its DNA/RNA error | Retrieval |
| "A jewelry company is making jewelry out of unwanted human embryos" (true → false, web) | Passages on the ethics of embryo research; the Australian jeweller never appears | Retrieval |
| "Trump will announce that a scientist finally found vaccine to cure corona virus" (false → mixture, web; claim from April 2020) | Passages from December 2020, when vaccines existed and Trump called them a "miracle" | Stale |
| "Yoga may lessen side effects in men undergoing prostate cancer treatment" (false → true, both pools) | Good evidence that yoga helps; the "false" label judged the press release's reporting | Label |
| "A 9-year-old girl was paralyzed as a result of receiving a flu shot" (unproven → mixture, combined) | The article says no causal link is established and the data are insufficient | Verifier |

## 6. Limitations and future work

The conclusions are robust across two verifiers, but the setup has six known weaknesses.

- **Sample size.** 100 claims give confidence intervals of about ±10 points; differences under about 15 points between methods cannot be resolved.
- **Leakage in the PUBHEALTH pool.** The paragraphs come from the fact-check article itself. Explicit verdict sentences were removed, but the reasoning remains, so PUBHEALTH and combined scores overstate what a real tool would achieve.
- **Incomplete web pages.** 44% of the 1,620 retrieved pages refused automated download (mostly HTTP 403, e.g. cdc.gov) and contribute only their search snippet. We did not try to bypass sites' bot protection.
- **Label noise.** News headlines labelled "true" and healthnewsreview.org press-release ratings (12 of 100 claims) make some gold labels unreachable from the claim text.
- **One model family, one run.** Both verifiers are Gemma 3, and the search queries were written by the 4B model. All runs used temperature 0 with a fixed seed, so there is no run-to-run variance estimate.
- **Manual error analysis by the authors.** The categories were assigned by us, without a second independent annotator, so no agreement score is reported.

## Appendix: reproducing the results

The whole experiment runs from `main.py`; with the `cache/` folder present, every stage after `pools` needs no Serper credits.

```bash
pip install -r requirements.txt          # plus Ollama with gemma3:4b (or gemma3:12b)
python main.py sample                    # stratified health sample -> SampledDataset/HealthSample.tsv
python main.py pools                     # queries, search, fetch, chunk (about 3 Serper credits per claim)
python main.py run                       # 19 conditions + multihop through the verifier
python main.py evaluate                  # metrics.csv, summary.md, confusion matrices
python main.py errors --condition bm25@web   # mismatch sample for manual labelling
python main.py errors-summary            # tables from the hand-filled manual_category column
python main.py figure                    # figures/verifier_comparison.png and .pdf

WRFC_VERIFIER=gemma3:12b python main.py run   # same experiment with another verifier -> results_gemma3_12b/
```

Useful options: `--limit N` (N claims per label, for a smoke test), `--conditions no_evidence,bm25@combined,multihop` (a subset), `--skip-multihop`.

| Output | Contents |
| --- | --- |
| `results/`, `results_gemma3_12b/` | One folder per verifier (gemma3:4b v2 and gemma3:12b); `results_v1_label_only/` holds the first 4B prompt. |
| `metrics.csv`, `summary.md` | One row per condition: accuracy, CI, macro-F1, per-label accuracy, predicted-label shares, expl\_sim, p-values. |
| `runs/*.jsonl` | Every prediction with its rationale and the 5 passages the verifier saw. |
| `confusion/*.csv` | Gold × predicted counts per condition. |
| `error_analysis_*.csv` / `.md`, `error_analysis_summary.md` | The hand-labelled mismatches and their summary. |

Run times: about 4.5 seconds per verifier call for gemma3:4b on a 4 GB laptop GPU (about 5 hours for the full run); gemma3:12b ran on a Kaggle T4 GPU for 5 hours.
