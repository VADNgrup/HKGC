| Method | Nodes | Edges | Gold entities represented | Gold mentions | Gold positive pairs | Pair P | Pair R | Pair F1 | B³ P | B³ R | B³ F1 | TP | FP | FN |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| MiniRAG | 634 | 565 | 332/2250 | 1541 | 27879 | 1.0000 | 0.9698 | 0.9847 | 1.0000 | 0.9577 | 0.9784 | 27038 | 0 | 841 |
| NDAKG (CRA, shared-neighbor min=2, ablation: no-type-check) | 557 | 548 | 311/2250 | 1211 | 13022 | 0.9787 | 0.9894 | 0.9840 | 0.9582 | 0.9818 | 0.9699 | 12884 | 280 | 138 |

### Common-mention intersection comparison (1129 mentions, 311 entities)

| Method | Pair P | Pair R | Pair F1 | B³ P | B³ R | B³ F1 | TP | FP | FN |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| MiniRAG | 1.0000 | 0.9795 | 0.9896 | 1.0000 | 0.9632 | 0.9812 | 10491 | 0 | 220 |
| NDAKG (CRA, shared-neighbor min=2, ablation: no-type-check) | 0.9743 | 0.9923 | 0.9833 | 0.9552 | 0.9822 | 0.9685 | 10629 | 280 | 82 |

Pair and B³ metrics are conditional on gold mention occurrences whose surface is represented in each indexed graph. Unmatched graph nodes are reported separately and are not treated as false positives.
