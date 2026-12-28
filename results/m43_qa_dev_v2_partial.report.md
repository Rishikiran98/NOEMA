# Repository questions, dev split, version 2: stopped run (M4.3)

**Incomplete: 4 of 24 questions.** Stopped on 2026-12-28 at the owner's request, not because of the
results. Four questions are too few to show whether the definition check helps.

Laptop, code `c119f79`, `qwen3-coder-30b-a3b` Q4_K_M, llama.cpp b13709, CPU only. This page was written by
hand from the saved rows, because `baselines qa` writes its report only at the end. Raw file
([`results/raw`](raw/README.md)): `m43_qa_dev_v2.jsonl`, 4 rows, SHA-256
`77f9d9ee57ac9170c50f8a4a850a6a9e8a22cb1a15594242be13a4ab5de0567a`.

Each cell: result, samples, CPU-seconds.

| Question | Model alone | Model + retrieval, no checks | NOEMA in full | First answer only | NOEMA samples that asked again |
|---|---|---|---|---|---|
| nq01 | wrong, 8, 401.0 | right, 2, 760.0 | right, 2, 760.0 | right, 1, 679.6 | 0 |
| nq03 | wrong, 8, 342.5 | wrong, 4, 1073.5 | right, 4, 1244.3 | wrong, 1, 812.4 | 1 |
| nq12 | wrong, 8, 536.5 | right, 2, 906.9 | right, 2, 1157.0 | right, 1, 799.3 | 2 |
| nq15 | wrong, 8, 371.1 | right, 2, 806.7 | right, 2, 806.7 | right, 1, 736.0 | 0 |
| **Right** | 0 / 4 | 3 / 4 | 4 / 4 | 3 / 4 | |

- `nq03` is the only difference between NOEMA and the arm without checks, and it is weak evidence. One of
  NOEMA's four samples looked up a definition and went from no answer to the right one; the other three
  gave no answer. Its citations did not pass the check, so NOEMA marked the answer as unchecked.
- On `nq12` the second look changed nothing and cost about 250 CPU-seconds.
- The check was designed on these dev questions, `nq03` among them.
- NOT RUN: the other 20 dev questions and the held-out split.
