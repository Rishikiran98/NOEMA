# Repository questions, dev split (M4.3)

24 items. Cost unit: cpu seconds.

| Arm | Correct | Rate | Wilson 95% | Mean samples | Mean cpu seconds |
|---|---|---|---|---|---|
| Model alone | 1 / 24 | 4.2% | 0.7% to 20.2% | 4.0 | 272.43 |
| Model + retrieval, no checks | 20 / 24 | 83.3% | 64.1% to 93.3% | 3.67 | 1108.27 |
| NOEMA in full | 20 / 24 | 83.3% | 64.1% to 93.3% | 3.67 | 1108.27 |
| Model + retrieval, first answer only | 19 / 24 | 79.2% | 59.5% to 90.8% | 1 | not separated |

| Paired difference | Points | Bootstrap 95% | Only first right | Only second right |
|---|---|---|---|---|
| NOEMA in full minus model + retrieval, no checks | +0.0 | +0.0 to +0.0 | 0 | 0 |
| NOEMA in full minus model alone | +79.2 | +62.5 to +95.8 | 19 | 0 |
| Model + retrieval, no checks minus model alone | +79.2 | +62.5 to +95.8 | 19 | 0 |
| NOEMA in full minus model + retrieval, first answer only | +4.2 | +0.0 to +12.5 | 1 | 0 |

| Repository | Model alone | Model + retrieval, no checks | NOEMA in full | Model + retrieval, first answer only |
|---|---|---|---|---|
| more_itertools | 1 / 8 | 8 / 8 | 8 / 8 | 8 / 8 |
| noema | 0 / 16 | 12 / 16 | 12 / 16 | 11 / 16 |

NOEMA answers with clean citations: 13 / 15 right. Without: 7 / 9 right.

Search showed the gold lines on 19 / 24 questions; the first answer cited them on 16.

A clean citation means the cited lines exist and quotes match. Whether they support the answer is NOT CHECKED.
