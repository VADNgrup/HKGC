| Method | Nodes | Edges | Gold entities represented | Gold mentions | Gold positive pairs | Pair P | Pair R | Pair F1 | B³ P | B³ R | B³ F1 | TP | FP | FN |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| MiniRAG | 634 | 565 | 332/2250 | 1541 | 27879 | 1.0000 | 0.9698 | 0.9847 | 1.0000 | 0.9577 | 0.9784 | 27038 | 0 | 841 |
| NDAKG (CRA, shared-neighbor min=2, ablation: no-type-check) | 540 | 545 | 311/2250 | 1211 | 13022 | 0.9703 | 0.9894 | 0.9798 | 0.9475 | 0.9818 | 0.9643 | 12884 | 394 | 138 |

### Common-mention intersection comparison (1129 mentions, 311 entities)

| Method | Pair P | Pair R | Pair F1 | B³ P | B³ R | B³ F1 | TP | FP | FN |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| MiniRAG | 1.0000 | 0.9795 | 0.9896 | 1.0000 | 0.9632 | 0.9812 | 10491 | 0 | 220 |
| NDAKG (CRA, shared-neighbor min=2, ablation: no-type-check) | 0.9643 | 0.9923 | 0.9781 | 0.9436 | 0.9822 | 0.9625 | 10629 | 394 | 82 |

Pair and B³ metrics are conditional on gold mention occurrences whose surface is represented in each indexed graph. Unmatched graph nodes are reported separately and are not treated as false positives.
