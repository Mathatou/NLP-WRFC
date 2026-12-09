# Latency

Ranking time per claim on the **web** pool (CPU, 3 repeats, median kept; 100 claims, top-5). Models are loaded before timing.

| method | mean ms | median ms | p95 ms | passages ranked |
|---|---|---|---|---|
| random | 0.01 | 0.01 | 0.02 | 102 |
| baseline | 0.0 | 0.0 | 0.0 | 102 |
| bm25 | 6.53 | 6.42 | 14.24 | 102 |
| bm25_qe | 6.93 | 6.82 | 14.86 | 102 |
| dense | 5390.86 | 5859.93 | 11175.37 | 102 |
| cross | 3381.89 | 3533.38 | 7013.98 | 102 |

Verifier (one LLM call, uncached, n = 642): mean 6.83 s, median 4.83 s. 

Ranking is negligible next to the verifier except for dense, cross, which embed or score every passage at query time.
