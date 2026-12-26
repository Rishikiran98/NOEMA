# Injected bugs: NOEMA against untested patches (M4.3)

136 items. Cost unit: wall seconds. CPU-seconds: NOT MEASURED.

| Arm | Correct | Rate | Wilson 95% | Mean samples | Mean wall seconds |
|---|---|---|---|---|---|
| Model alone | NOT RUN | | | | |
| Model + retrieval, no checks | 61 / 136 | 44.9% | 36.8% to 53.2% | 2.24 | 440.92 |
| NOEMA in full | 69 / 136 | 50.7% | 42.4% to 59.0% | 2.24 | 469.98 |
| Model + retrieval, first answer only | 58 / 136 | 42.6% | 34.6% to 51.0% | 1 | not separated |

| Paired difference | Points | Bootstrap 95% | Only first right | Only second right |
|---|---|---|---|---|
| NOEMA in full minus model + retrieval, no checks | +5.9 | +2.2 to +10.3 | 8 | 0 |
| NOEMA in full minus model + retrieval, first answer only | +8.1 | +3.7 to +13.2 | 11 | 0 |

| Repository | Model + retrieval, no checks | NOEMA in full | Model + retrieval, first answer only |
|---|---|---|---|
| more_itertools | 42 / 80 | 48 / 80 | 40 / 80 |
| noema | 19 / 56 | 21 / 56 | 18 / 56 |

Original code restored exactly: Model + retrieval, no checks 34, NOEMA in full 38, Model + retrieval, first answer only 34.

The tests that grade a fix are the tests NOEMA selects with, so NOEMA cannot score below the arm without checks. Only the size of the gap is informative. Passing tests do not make a fix correct.

Source: `bugbench_dev_all.jsonl` (SHA-256 `69cfc82bb59b…`), the November 2026 dev run of [M4.1](../docs/bugbench.md):
`qwen3-coder-30b-a3b` Q4_K_M, CPU only, container backend, up to 4 candidates and 600 s per bug. No model was
called for this report. Dev split, so this is development evidence, not the held-out result.
