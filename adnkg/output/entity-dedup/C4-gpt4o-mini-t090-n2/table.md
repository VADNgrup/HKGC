| Method | Nodes | Edges | Gold entities represented | Gold mentions | Gold positive pairs | Pair P | Pair R | Pair F1 | B³ P | B³ R | B³ F1 | TP | FP | FN |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| MiniRAG | 634 | 565 | 332/2250 | 1541 | 27879 | 1.0000 | 0.9698 | 0.9847 | 1.0000 | 0.9577 | 0.9784 | 27038 | 0 | 841 |
| NDAKG (CRA, shared-neighbor min=2) | 595 | 576 | 320/2250 | 1243 | 12290 | 0.9970 | 0.9856 | 0.9912 | 0.9921 | 0.9780 | 0.9850 | 12113 | 37 | 177 |

### Common-mention intersection comparison (1185 mentions, 320 entities)

| Method | Pair P | Pair R | Pair F1 | B³ P | B³ R | B³ F1 | TP | FP | FN |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| MiniRAG | 1.0000 | 0.9801 | 0.9899 | 1.0000 | 0.9649 | 0.9821 | 10827 | 0 | 220 |
| NDAKG (CRA, shared-neighbor min=2) | 0.9966 | 0.9869 | 0.9917 | 0.9917 | 0.9785 | 0.9851 | 10902 | 37 | 145 |

Pair and B³ metrics are conditional on gold mention occurrences whose surface is represented in each indexed graph. Unmatched graph nodes are reported separately and are not treated as false positives.
