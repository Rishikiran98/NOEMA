# Does NOEMA beat the plain model? (M4.2 and M4.3)

Code: [`cpu_platform/qabench.py`](../cpu_platform/qabench.py) (questions and grading) and
[`cpu_platform/baselines.py`](../cpu_platform/baselines.py) (the comparison). The go/no-go after M4
depends on this comparison.

## The three arms

| Arm | What the model sees | How one answer is kept |
|---|---|---|
| Model alone | the question, or the failing tests' output; nothing from the repository | majority vote |
| Model + retrieval | the excerpts NOEMA would show | majority vote, no checks |
| NOEMA in full | the same excerpts | questions: vote among samples whose citations check out; bugs: the first patch that passes the tests |

**Matched cost.** On every item, NOEMA's whole cost (model, search, checks) is the budget.
- Model + retrieval has the same prompts and seeds as NOEMA, so it reuses NOEMA's samples and is
  charged for them. The only difference between the two arms is the checking.
  (Version 2 of the question comparison, below, gives it further samples for NOEMA's extra calls.)
- The model alone draws its own samples while the next one is expected to fit, at least one and at
  most `--max-samples` (4). Its prompts are short, so it can end below the budget; the report shows
  each arm's mean cost. On bugs, the test run that produces the failing output it is shown counts
  towards its cost.

**The first answer only** is also reported: one attempt with retrieval, no vote and no checks.

## The question benchmark (M4.2)

[`data/repoqa/questions.jsonl`](../data/repoqa/questions.jsonl): 60 questions, 40 about NOEMA at
`7a0d95d` and 20 about the vendored more-itertools 10.5.0. Each has a short checkable answer (a number
or a name) and gold files and lines. The file is frozen by SHA-256, NOEMA by commit and
more-itertools by a digest of its files, with a seeded split into 24 dev
and 36 eval questions. They are new questions: the held-out half of the 40 retrieval questions
([retrieval.md](retrieval.md)) was already spent, and those have no checkable answers.

Grading compares the reply's last `ANSWER:` line with the accepted answers. The gold lines give two
extra figures: whether search showed them, and whether the first answer cited them.

Limits:
- The questions were written by Claude Code while reading the source. They are not independent user
  questions, and looking up one fact is easier than real engineering work.
- Both repositories are public, so the model alone may know some answers, mostly for more-itertools.

Without a model, search shows the gold lines on 19 of the 24 dev questions. The eval split was not
looked at.

## Replay of the November run: 136 injected bugs, dev split

Read off the saved November run, with no new model calls
([report](../results/m43_bugs_replay_dev.report.md)):

| Arm | Fixed | Rate | Wilson 95% |
|---|---|---|---|
| Model alone | NOT RUN on all 136 (40 below) | | |
| Model + retrieval, first answer only | 58 / 136 | 42.6% | 34.6 to 51.0% |
| Model + retrieval, no checks, same samples as NOEMA | 61 / 136 | 44.9% | 36.8 to 53.2% |
| NOEMA in full | 69 / 136 | 50.7% | 42.4 to 59.0% |

NOEMA minus the arm without checks is **+5.9 points** (paired bootstrap 95%: +2.2 to +10.3). Against
the first answer only it is +8.1 points (+3.7 to +13.2).

What this does and does not show:
- **NOEMA cannot lose this comparison.** The tests that grade a fix are the tests NOEMA selects with.
  Only the size of the gap is informative.
- Exact restores of the original code were 38 for NOEMA and 34 without checks.
- Costs are wall seconds. CPU-seconds: NOT MEASURED. The November file does not time the first test
  run separately, so the cost shown for the arm without checks leaves it out.
- It is the dev split and one configuration. Held-out eval: NOT RUN.

How the replay works: the results file has the outcome of every candidate. Without running tests,
the model would keep its first usable patch. A majority vote gives the same outcome, because NOEMA
stops at its first passing patch, which therefore occurs once, and identical patches have identical
test results.

## Real-model run on the laptop, dev splits (2026-12-26 and 27)

`qwen3-coder-30b-a3b`, llama.cpp b13709, CPU only, code `a676b25`. Reports:
[questions](../results/m43_qa_dev.report.md), [bugs](../results/m43_bugs_dev.report.md).

| Arm | 24 questions | 40 bugs (seeded sample) |
|---|---|---|
| Model alone | 1 (4.2%) | 0 (0.0%) |
| Model + retrieval, first answer only | 19 (79.2%) | 17 (42.5%) |
| Model + retrieval, no checks | 20 (83.3%) | 19 (47.5%) |
| NOEMA in full | 20 (83.3%) | 20 (50.0%) |

- **NOEMA beats the model alone** by +79.2 points on questions (paired bootstrap 95%: +62.5 to +95.8)
  and +50.0 on bugs (+35.0 to +65.0). The model alone cannot see the code, so this is a weak
  opponent: only 1 of its 144 patch attempts was usable.
- **Most of that gain is already there with retrieval alone.** On bugs this is weaker evidence, because
  the model-alone row differs in build and time used (see the limits). NOEMA minus the arm without checks is 0.0 points on
  questions, where both got the same ones right, and +2.5 on this bug sample (+0.0 to +7.5). The
  replay of all 136 bugs above is the better estimate for bugs: +5.9 (+2.2 to +10.3).
- **For the go/no-go,** which asks whether NOEMA beats model + retrieval: on questions it does not,
  on this set. On bugs it does by a small margin, on a metric it cannot lose.

Limits:
- The model alone stopped at 4 attempts, so it used less than the budget: 272 of 1,108 CPU-seconds
  per question, and 263 of 490 wall seconds per bug.
- On bugs only the model-alone row is new. The others are the November run on llama.cpp b12032, so
  that comparison mixes two builds. CPU-seconds on bugs: NOT MEASURED.
- One November row includes a suspended laptop (`nm-9e9e5b330e`). It counts as a result but not in the
  mean times, and its budget is the median. Another (`nm-e6b92b321e`) ended in a model error and
  counts as not fixed.
- The laptop restarted after bug 35. The run was resumed, and the last 5 bugs ran with very little
  free memory, which may have affected their times.
- Held-out eval, on questions and bugs: NOT RUN.

SHA-256 of the result files: [`m43_qa_dev_v1.jsonl`](../results/m43_qa_dev_v1.jsonl) (24 rows)
`bcdce0f8a953600ac127ae68930b5d6ec7ab94934e32df43e0729e97cfb0ec06`; `m43_bugs_dev.jsonl` (40 rows, in [`results/raw`](../results/raw/README.md))
`b14bbb54c933f2035d800a2e6358eff34080dc82eff23ad37f004c718f8df0d0`.

## Question comparison, version 2: stopped after 4 of 24 questions

The laptop run of 2026-12-28 was stopped at the owner's request ([partial
report](../results/m43_qa_dev_v2_partial.report.md)): on 4 questions NOEMA got 4 right, the arm without
checks 3, the model alone 0. That is too few to conclude anything.

What the 24 dev questions showed with version 1, read from the saved answers without a model:
- **All four wrong answers were context problems.** In three of them the model named something whose
  definition it was never shown (`tokenize`, `DEFAULT_POLICY`, `SMALL_DEFAULT`). The citation check
  cannot see that. In the fourth, search found the wrong function.
- **The citation check did not separate right from wrong:** 13 of 15 right with clean citations, 7 of 9
  without. Requiring clean citations to stop cost extra samples.

What changed:
- **Definition check** ([repo-qa.md](repo-qa.md)): NOEMA looks up such a definition and asks once more.
  On the saved answers it triggers on those 3 questions and on 2 that were right. For the 3, the text
  it adds contains the accepted answer. Whether the model then answers correctly was seen on one of them only (`nq03`).
- **NOEMA stops when two answers agree,** with or without clean citations. On the saved samples that is
  56 instead of 88, with the same 20 right.
- **The arms without checks get the freed budget:** model + retrieval keeps NOEMA's first replies and
  draws more samples for what NOEMA spent on second looks. It and the model alone may now draw up to
  8, which also makes the model alone a fairer opponent.

Version 3 (review fixes, 2026-12-28) differs from version 2 in the second look only: its prompt keeps the
12,000-character context budget, so the lowest-ranked excerpts can be dropped, and if the second reply
has no answer, the first reply counts together with its own citations. On the saved version 1 answers
the same definitions are found, and the budget changes the second prompt of 3 of 16 samples (`nq03`,
`nq28`), by one excerpt each. Version 2 is commit `c119f79`. With a real model, version 3 is NOT RUN.

The check was designed on these 24 dev questions, so a better dev score is expected and is not
evidence by itself. The held-out 36 are the test.

## How to repeat it

Smart App Control in Windows 11 blocked llama.cpp (b12032 and b13709) on this laptop, and the user
switched it off for the run.

Start the model in one PowerShell window and leave it running:

```powershell
py -m cpu_platform.launch --model qwen3-coder-30b-a3b --port 8080
```

In a second window, all three arms on the 24 dev questions, version 3 (CPU-seconds need `psutil`; version 1
is commit `a676b25`):

```powershell
py -m cpu_platform.baselines qa --split dev --expect-model qwen3-coder-30b-a3b --server-pid (Get-Process llama-server).Id --out results\m43_qa_dev_v3.jsonl --report results\m43_qa_dev_v3.report.md
```

Then the model alone on a seeded sample of 40 of the November bugs. Docker must be running:

```powershell
py -m cpu_platform.baselines bugs --results bugbench_dev_all.jsonl --sample 40 --expect-model qwen3-coder-30b-a3b --out results\m43_bugs_dev.jsonl --report results\m43_bugs_dev.report.md
```

Both save after every item. If one stops, run it again with `--resume`. Leave out `--sample 40` for
all 136 bugs.

The eval split is run once, with settings frozen on dev, and needs the user's approval
(`--i-have-approval-for-eval`; the run is logged).
