| Method | Nodes | Edges | Gold entities represented | Gold mentions | Gold positive pairs | Pair P | Pair R | Pair F1 | B³ P | B³ R | B³ F1 | TP | FP | FN |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| MiniRAG | 634 | 565 | 332/2250 | 1541 | 27879 | 1.0000 | 0.9698 | 0.9847 | 1.0000 | 0.9577 | 0.9784 | 27038 | 0 | 841 |
| NDAKG (CRA, shared-neighbor min=2, ablation: no-neighborhood) | 567 | 552 | 323/2250 | 1297 | 13558 | 0.9837 | 0.9852 | 0.9844 | 0.9699 | 0.9789 | 0.9744 | 13357 | 221 | 201 |

### Common-mention intersection comparison (1215 mentions, 323 entities)

| Method | Pair P | Pair R | Pair F1 | B³ P | B³ R | B³ F1 | TP | FP | FN |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| MiniRAG | 1.0000 | 0.9799 | 0.9899 | 1.0000 | 0.9644 | 0.9819 | 11021 | 0 | 226 |
| NDAKG (CRA, shared-neighbor min=2, ablation: no-neighborhood) | 0.9805 | 0.9871 | 0.9838 | 0.9678 | 0.9791 | 0.9734 | 11102 | 221 | 145 |

Pair and B³ metrics are conditional on gold mention occurrences whose surface is represented in each indexed graph. Unmatched graph nodes are reported separately and are not treated as false positives.
