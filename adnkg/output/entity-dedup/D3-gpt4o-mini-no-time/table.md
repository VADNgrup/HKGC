| Method | Nodes | Edges | Gold entities represented | Gold mentions | Gold positive pairs | Pair P | Pair R | Pair F1 | B³ P | B³ R | B³ F1 | TP | FP | FN |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| MiniRAG | 634 | 565 | 332/2250 | 1541 | 27879 | 1.0000 | 0.9698 | 0.9847 | 1.0000 | 0.9577 | 0.9784 | 27038 | 0 | 841 |
| NDAKG (CRA, shared-neighbor min=2, ablation: no-temporal-guard) | 575 | 544 | 321/2250 | 1268 | 13352 | 0.9928 | 0.9849 | 0.9888 | 0.9822 | 0.9784 | 0.9803 | 13151 | 96 | 201 |

### Common-mention intersection comparison (1186 mentions, 321 entities)

| Method | Pair P | Pair R | Pair F1 | B³ P | B³ R | B³ F1 | TP | FP | FN |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| MiniRAG | 1.0000 | 0.9801 | 0.9899 | 1.0000 | 0.9649 | 0.9822 | 10821 | 0 | 220 |
| NDAKG (CRA, shared-neighbor min=2, ablation: no-temporal-guard) | 0.9913 | 0.9869 | 0.9891 | 0.9810 | 0.9786 | 0.9798 | 10896 | 96 | 145 |

Pair and B³ metrics are conditional on gold mention occurrences whose surface is represented in each indexed graph. Unmatched graph nodes are reported separately and are not treated as false positives.
