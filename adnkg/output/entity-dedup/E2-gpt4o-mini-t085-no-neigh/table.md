| Method | Nodes | Edges | Gold entities represented | Gold mentions | Gold positive pairs | Pair P | Pair R | Pair F1 | B³ P | B³ R | B³ F1 | TP | FP | FN |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| MiniRAG | 634 | 565 | 332/2250 | 1541 | 27879 | 1.0000 | 0.9698 | 0.9847 | 1.0000 | 0.9577 | 0.9784 | 27038 | 0 | 841 |
| NDAKG (CRA, shared-neighbor min=2, ablation: no-neighborhood) | 584 | 556 | 323/2250 | 1300 | 13570 | 0.9905 | 0.9847 | 0.9876 | 0.9849 | 0.9776 | 0.9812 | 13363 | 128 | 207 |

### Common-mention intersection comparison (1218 mentions, 323 entities)

| Method | Pair P | Pair R | Pair F1 | B³ P | B³ R | B³ F1 | TP | FP | FN |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| MiniRAG | 1.0000 | 0.9799 | 0.9899 | 1.0000 | 0.9645 | 0.9819 | 11033 | 0 | 226 |
| NDAKG (CRA, shared-neighbor min=2, ablation: no-neighborhood) | 0.9886 | 0.9866 | 0.9876 | 0.9838 | 0.9777 | 0.9808 | 11108 | 128 | 151 |

Pair and B³ metrics are conditional on gold mention occurrences whose surface is represented in each indexed graph. Unmatched graph nodes are reported separately and are not treated as false positives.
