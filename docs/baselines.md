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

## Result so far: injected bugs, dev split

Read off the saved November run, with no new model calls
([report](../results/m43_bugs_replay_dev.report.md)):

| Arm | Fixed | Rate | Wilson 95% |
|---|---|---|---|
| Model alone | NOT RUN | | |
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

## Real-model run (laptop): NOT RUN

Start the model in one PowerShell window and leave it running:

```powershell
py -m cpu_platform.launch --model qwen3-coder-30b-a3b --port 8080
```

In a second window, all three arms on the 24 dev questions (CPU-seconds need `psutil`):

```powershell
py -m cpu_platform.baselines qa --split dev --expect-model qwen3-coder-30b-a3b --server-pid (Get-Process llama-server).Id --out results\m43_qa_dev.jsonl --report results\m43_qa_dev.report.md
```

Then the model alone on a seeded sample of 40 of the November bugs. Docker must be running:

```powershell
py -m cpu_platform.baselines bugs --results bugbench_dev_all.jsonl --sample 40 --expect-model qwen3-coder-30b-a3b --out results\m43_bugs_dev.jsonl --report results\m43_bugs_dev.report.md
```

Both save after every item. If one stops, run it again with `--resume`. Leave out `--sample 40` for
all 136 bugs.

The eval split is run once, with settings frozen on dev, and needs the user's approval
(`--i-have-approval-for-eval`; the run is logged).
