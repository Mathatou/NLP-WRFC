# Manual error analysis (results_gemma3_12b)

51 mismatches labelled by hand. Categories: retrieval (needed fact absent from top-k), verifier (fact present, misjudged), stale (evidence from a period that changes the answer), label (gold label questionable).

## Categories per condition

| condition | label | retrieval | stale | verifier |
|---|---|---|---|---|
| bm25@combined | 5 (22%) | 0 (0%) | 1 (4%) | 17 (74%) |
| bm25@web | 4 (14%) | 16 (57%) | 3 (11%) | 5 (18%) |

## bm25@combined: category by gold label

| gold | label | stale | verifier | total |
|---|---|---|---|---|
| false | 3 | 1 | 3 | 7 |
| mixture | 2 | 0 | 1 | 3 |
| true | 0 | 0 | 6 | 6 |
| unproven | 0 | 0 | 7 | 7 |
| total | 5 | 1 | 17 | 23 |

## bm25@web: category by gold label

| gold | label | retrieval | stale | verifier | total |
|---|---|---|---|---|---|
| false | 1 | 5 | 1 | 0 | 7 |
| mixture | 3 | 2 | 1 | 1 | 7 |
| true | 0 | 5 | 0 | 2 | 7 |
| unproven | 0 | 4 | 1 | 2 | 7 |
| total | 4 | 16 | 3 | 5 | 28 |

## Objective signals per category

share_correct_without_evidence = the no-evidence run got this claim right, i.e. the retrieved evidence made the verifier worse.

| condition / category | n | mean_expl_sim | share_low_expl_sim | share_correct_without_evidence | median_evidence_years_after_claim |
|---|---|---|---|---|---|
| bm25@combined / label | 5.0 | 0.89 | 0.0 | 0.0 | 6.6 |
| bm25@combined / stale | 1.0 | 0.84 | 0.0 | 0.0 | 14.2 |
| bm25@combined / verifier | 17.0 | 0.8 | 0.41 | 0.35 | 3.8 |
| bm25@web / label | 4.0 | 0.86 | 0.0 | 0.0 | 3.45 |
| bm25@web / retrieval | 16.0 | 0.75 | 0.44 | 0.31 | 3.65 |
| bm25@web / stale | 3.0 | 0.71 | 0.33 | 1.0 | 3.9 |
| bm25@web / verifier | 5.0 | 0.81 | 0.2 | 0.4 | -0.05 |

## Agreement with the LLM triage suggestion

| condition | agreement | LLM suggestions |
|---|---|---|
| bm25@combined | 0.78 | {'verifier': 22, 'stale': 1} |
| bm25@web | 0.18 | {'verifier': 28} |
