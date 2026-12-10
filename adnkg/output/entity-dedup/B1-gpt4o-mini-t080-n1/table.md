| Method | Nodes | Edges | Gold entities represented | Gold mentions | Gold positive pairs | Pair P | Pair R | Pair F1 | B³ P | B³ R | B³ F1 | TP | FP | FN |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| MiniRAG | 634 | 565 | 332/2250 | 1541 | 27879 | 1.0000 | 0.9698 | 0.9847 | 1.0000 | 0.9577 | 0.9784 | 27038 | 0 | 841 |
| NDAKG (CRA, shared-neighbor min=1) | 448 | 392 | 290/2250 | 953 | 3784 | 0.6799 | 0.9490 | 0.7922 | 0.8323 | 0.9673 | 0.8947 | 3591 | 1691 | 193 |

### Common-mention intersection comparison (921 mentions, 290 entities)

| Method | Pair P | Pair R | Pair F1 | B³ P | B³ R | B³ F1 | TP | FP | FN |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| MiniRAG | 1.0000 | 0.9324 | 0.9650 | 1.0000 | 0.9549 | 0.9769 | 3036 | 0 | 220 |
| NDAKG (CRA, shared-neighbor min=1) | 0.6554 | 0.9506 | 0.7759 | 0.8305 | 0.9683 | 0.8941 | 3095 | 1627 | 161 |

Pair and B³ metrics are conditional on gold mention occurrences whose surface is represented in each indexed graph. Unmatched graph nodes are reported separately and are not treated as false positives.
