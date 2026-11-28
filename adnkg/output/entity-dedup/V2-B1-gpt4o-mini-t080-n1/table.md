| Method | Nodes | Edges | Gold entities represented | Gold mentions | Gold positive pairs | Pair P | Pair R | Pair F1 | B³ P | B³ R | B³ F1 | TP | FP | FN |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| MiniRAG | 634 | 565 | 332/2250 | 1541 | 27879 | 1.0000 | 0.9698 | 0.9847 | 1.0000 | 0.9577 | 0.9784 | 27038 | 0 | 841 |
| NDAKG (CRA-v2, shared-neighbor min=1) | 451 | 364 | 315/2250 | 1674 | 53350 | 0.6861 | 0.9882 | 0.8099 | 0.7965 | 0.9779 | 0.8779 | 52723 | 24125 | 627 |

### Common-mention intersection comparison (1291 mentions, 315 entities)

| Method | Pair P | Pair R | Pair F1 | B³ P | B³ R | B³ F1 | TP | FP | FN |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| MiniRAG | 1.0000 | 0.9872 | 0.9935 | 1.0000 | 0.9665 | 0.9829 | 17398 | 0 | 226 |
| NDAKG (CRA-v2, shared-neighbor min=1) | 0.7234 | 0.9898 | 0.8359 | 0.7933 | 0.9741 | 0.8745 | 17445 | 6669 | 179 |

Pair and B³ metrics are conditional on gold mention occurrences whose surface is represented in each indexed graph. Unmatched graph nodes are reported separately and are not treated as false positives.
