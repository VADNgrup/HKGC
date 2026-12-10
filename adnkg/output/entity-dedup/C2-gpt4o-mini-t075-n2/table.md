| Method | Nodes | Edges | Gold entities represented | Gold mentions | Gold positive pairs | Pair P | Pair R | Pair F1 | B³ P | B³ R | B³ F1 | TP | FP | FN |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| MiniRAG | 634 | 565 | 332/2250 | 1541 | 27879 | 1.0000 | 0.9698 | 0.9847 | 1.0000 | 0.9577 | 0.9784 | 27038 | 0 | 841 |
| NDAKG (CRA, shared-neighbor min=2) | 539 | 530 | 312/2250 | 1237 | 13324 | 0.9415 | 0.9865 | 0.9635 | 0.9408 | 0.9814 | 0.9606 | 13144 | 817 | 180 |

### Common-mention intersection comparison (1155 mentions, 312 entities)

| Method | Pair P | Pair R | Pair F1 | B³ P | B³ R | B³ F1 | TP | FP | FN |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| MiniRAG | 1.0000 | 0.9800 | 0.9899 | 1.0000 | 0.9640 | 0.9817 | 10793 | 0 | 220 |
| NDAKG (CRA, shared-neighbor min=2) | 0.9769 | 0.9887 | 0.9828 | 0.9473 | 0.9817 | 0.9642 | 10889 | 257 | 124 |

Pair and B³ metrics are conditional on gold mention occurrences whose surface is represented in each indexed graph. Unmatched graph nodes are reported separately and are not treated as false positives.
