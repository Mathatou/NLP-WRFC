# Dataset statistics

100 claims. Web pages fetched per claim: 10; chunks are 150-word windows (stride 120); a page that could not be fetched contributes its search snippet.

## Pool sizes

| pool (passages per claim) | mean | median | min | max |
|---|---|---|---|---|
| pubhealth | 6.6 | 6.0 | 1.0 | 17.0 |
| web | 102.1 | 101.5 | 14.0 | 235.0 |
| combined | 108.7 | 108.0 | 20.0 | 240.0 |
| pubhealth_hard | 102.1 | 101.5 | 14.0 | 235.0 |
| combined_gold | 108.7 | 108.0 | 20.0 | 240.0 |

## Passage length by source

PUBHEALTH passages average 141 words, web passages 142 (web pages alone 147; snippets 33). Both are cut by the same chunker, so full chunks are 150 words; the gap comes from short last chunks and snippets.

| passage source (words) | count | mean | median | std |
|---|---|---|---|---|
| negative (other article) | 9558.0 | 135.9 | 150.0 | 29.8 |
| pubhealth | 660.0 | 141.3 | 150.0 | 24.6 |
| web page | 9743.0 | 147.4 | 150.0 | 14.5 |
| web snippet (page not fetched) | 464.0 | 33.0 | 33.0 | 6.7 |

## Label distribution

| label | PUBHEALTH train | health subset | our sample |
|---|---|---|---|
| true | 5078 | 3644 | 25 |
| false | 3001 | 1252 | 25 |
| mixture | 1434 | 549 | 25 |
| unproven | 291 | 83 | 25 |
