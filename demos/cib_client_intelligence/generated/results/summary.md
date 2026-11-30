# CIB Client Intelligence - experiment results (synthetic data)

## 1. Cross-sell / Next Best Action
58 true needs across 25 focus client groups (55 have any observable signal).

| Method | Recommended | Correct | Precision | Recall | F1 |
|---|---:|---:|---:|---:|---:|
| A. current pipeline | 47 | 25 | 53% | 43% | 0.48 |
| B. silo product-gap model | 57 | 17 | 30% | 29% | 0.30 |
| C. graph (structured signals) | 64 | 45 | 70% | 78% | 0.74 |
| D. graph + call-report intent | 64 | 48 | 75% | 83% | 0.79 |

True needs found by graph+text that are not already in the pipeline: **26**

## 2. Event -> Opportunity
40 historical events, 69 (event, product) opportunities actually transacted.

| Method | Predicted | Correct | Precision | Recall |
|---|---:|---:|---:|---:|
| A. static event playbook | 135 | 69 | 51% | 100% |
| B. graph context (point-in-time) | 88 | 63 | 72% | 91% |

## 3. Relationship Intelligence
15 planted Client A <-> Company B connections; average path length 3.13 hops.

| Method | Connections found |
|---|---:|
| A. direct relationships of the parent entity | 3 / 15 |
| B. graph shortest path | 15 / 15 |

> Synthetic data: the signals were planted by `generate.py`, so these numbers show the
> mechanics and the shape of the comparison, not the size of the lift on real data.
