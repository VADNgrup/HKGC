| Method | Nodes | Edges | Gold entities represented | Gold mentions | Gold positive pairs | Pair P | Pair R | Pair F1 | B³ P | B³ R | B³ F1 | TP | FP | FN |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| MiniRAG | 634 | 565 | 332/2250 | 1541 | 27879 | 1.0000 | 0.9698 | 0.9847 | 1.0000 | 0.9577 | 0.9784 | 27038 | 0 | 841 |
| NDAKG (CRA, shared-neighbor min=2, ablation: no-event-desc-guard) | 595 | 562 | 321/2250 | 1271 | 13364 | 0.9972 | 0.9850 | 0.9910 | 0.9923 | 0.9784 | 0.9853 | 13163 | 37 | 201 |

### Common-mention intersection comparison (1189 mentions, 321 entities)

| Method | Pair P | Pair R | Pair F1 | B³ P | B³ R | B³ F1 | TP | FP | FN |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| MiniRAG | 1.0000 | 0.9801 | 0.9899 | 1.0000 | 0.9650 | 0.9822 | 10833 | 0 | 220 |
| NDAKG (CRA, shared-neighbor min=2, ablation: no-event-desc-guard) | 0.9966 | 0.9869 | 0.9917 | 0.9918 | 0.9786 | 0.9851 | 10908 | 37 | 145 |

Pair and B³ metrics are conditional on gold mention occurrences whose surface is represented in each indexed graph. Unmatched graph nodes are reported separately and are not treated as false positives.
