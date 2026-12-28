# Injected bugs, dev split (M4.3)

40 items. Cost unit: wall seconds. CPU-seconds: NOT MEASURED.

| Arm | Correct | Rate | Wilson 95% | Mean samples | Mean wall seconds |
|---|---|---|---|---|---|
| Model alone | 0 / 40 | 0.0% | 0.0% to 8.8% | 3.6 | 262.67 |
| Model + retrieval, no checks | 19 / 40 | 47.5% | 32.9% to 62.5% | 2.1 | 445.43 |
| NOEMA in full | 20 / 40 | 50.0% | 35.2% to 64.8% | 2.1 | 489.55 |
| Model + retrieval, first answer only | 17 / 40 | 42.5% | 28.5% to 57.8% | 1 | not separated |

| Paired difference | Points | Bootstrap 95% | Only first right | Only second right |
|---|---|---|---|---|
| NOEMA in full minus model + retrieval, no checks | +2.5 | +0.0 to +7.5 | 1 | 0 |
| NOEMA in full minus model alone | +50.0 | +35.0 to +65.0 | 20 | 0 |
| Model + retrieval, no checks minus model alone | +47.5 | +32.5 to +62.5 | 19 | 0 |
| NOEMA in full minus model + retrieval, first answer only | +7.5 | +0.0 to +17.5 | 3 | 0 |

| Repository | Model alone | Model + retrieval, no checks | NOEMA in full | Model + retrieval, first answer only |
|---|---|---|---|---|
| more_itertools | 0 / 23 | 12 / 23 | 13 / 23 | 11 / 23 |
| noema | 0 / 17 | 7 / 17 | 7 / 17 | 6 / 17 |

Original code restored exactly: Model alone 0, Model + retrieval, no checks 10, NOEMA in full 11, Model + retrieval, first answer only 10.

The tests that grade a fix are the tests NOEMA selects with, so NOEMA cannot score below the arm without checks. Only the size of the gap is informative. Passing tests do not make a fix correct.
