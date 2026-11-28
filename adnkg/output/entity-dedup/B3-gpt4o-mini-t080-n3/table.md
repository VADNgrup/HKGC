| Method | Nodes | Edges | Gold entities represented | Gold mentions | Gold positive pairs | Pair P | Pair R | Pair F1 | B³ P | B³ R | B³ F1 | TP | FP | FN |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| MiniRAG | 634 | 565 | 332/2250 | 1541 | 27879 | 1.0000 | 0.9698 | 0.9847 | 1.0000 | 0.9577 | 0.9784 | 27038 | 0 | 841 |
| NDAKG (CRA, shared-neighbor min=3) | 579 | 559 | 323/2250 | 1283 | 13401 | 0.9928 | 0.9850 | 0.9889 | 0.9825 | 0.9786 | 0.9805 | 13200 | 96 | 201 |

### Common-mention intersection comparison (1201 mentions, 323 entities)

| Method | Pair P | Pair R | Pair F1 | B³ P | B³ R | B³ F1 | TP | FP | FN |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| MiniRAG | 1.0000 | 0.9802 | 0.9900 | 1.0000 | 0.9654 | 0.9824 | 10870 | 0 | 220 |
| NDAKG (CRA, shared-neighbor min=3) | 0.9913 | 0.9869 | 0.9891 | 0.9813 | 0.9788 | 0.9800 | 10945 | 96 | 145 |

Pair and B³ metrics are conditional on gold mention occurrences whose surface is represented in each indexed graph. Unmatched graph nodes are reported separately and are not treated as false positives.
