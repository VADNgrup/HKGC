| Method | Nodes | Edges | Gold entities represented | Gold mentions | Gold positive pairs | Pair P | Pair R | Pair F1 | B³ P | B³ R | B³ F1 | TP | FP | FN |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| MiniRAG | 634 | 565 | 332/2250 | 1541 | 27879 | 1.0000 | 0.9698 | 0.9847 | 1.0000 | 0.9577 | 0.9784 | 27038 | 0 | 841 |
| NDAKG (CRA-v2, shared-neighbor min=3) | 621 | 559 | 332/2250 | 1812 | 56605 | 1.0000 | 0.9861 | 0.9930 | 1.0000 | 0.9704 | 0.9850 | 55820 | 0 | 785 |

### Common-mention intersection comparison (1541 mentions, 332 entities)

| Method | Pair P | Pair R | Pair F1 | B³ P | B³ R | B³ F1 | TP | FP | FN |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| MiniRAG | 1.0000 | 0.9698 | 0.9847 | 1.0000 | 0.9577 | 0.9784 | 27038 | 0 | 841 |
| NDAKG (CRA-v2, shared-neighbor min=3) | 1.0000 | 0.9718 | 0.9857 | 1.0000 | 0.9652 | 0.9823 | 27094 | 0 | 785 |

Pair and B³ metrics are conditional on gold mention occurrences whose surface is represented in each indexed graph. Unmatched graph nodes are reported separately and are not treated as false positives.
