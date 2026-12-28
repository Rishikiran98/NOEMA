# NOEMA: where the project stands

**Work stopped on 2026-12-28 at the owner's request.** This page records what was built, what was
measured, what stayed open, and how to pick it up again. Details are in the linked pages, and the full
history is the progress log at the end of the [roadmap](ROADMAP.md).

## In short

- NOEMA answers questions about a repository and proposes bug fixes, with a local model on a CPU. It checks
  what can be checked and labels the rest as unverified.
- **It clearly beats the model alone, and almost all of that gain comes from its code search.** The model
  alone cannot see the code.
- **Against the same model with code search and no checks,** it adds nothing on 24 questions, and 5.9
  points on 136 injected bugs, on a metric where it cannot score lower.
- So the roadmap's go/no-go (beat model + retrieval at matched cost) is **not met on questions** and met
  by a small margin on bugs. It was never decided on held-out data. A definition check meant to improve
  the questions is built, but its real-model run was stopped after 4 of 24 questions.
- There is no installer, no user accounts and no outside user. It is a research preview.

## What was built

| Milestone | State |
|---|---|
| M0 Arithmetic baseline | M0.1 pilot run on 2026-12-20; the decision it was for (M0.2) was not made |
| M1 Engine foundation | Done, except a recorded tokens/s figure (M1.2): [contract](engine-contract.md), [audit of v0.10](audit-v0.10.md) |
| M2 Codebase grounding | Done, except a recorded laptop index time (M2.1): [index](repo-index.md), [search](retrieval.md), [questions](repo-qa.md), [citation check](citation-check.md), [injection hardening](injection.md) |
| M3 Execution and verification | Done; M3.5 stays open because its acceptance is the M4 comparison: [sandbox](sandbox.md), [container](container.md), [test runner](testrun.md), [patches](patch.md), [fix search](fix-search.md), [audit reports](audit.md) |
| M4 Evaluation | M4.1 [bug benchmark](bugbench.md) and M4.2 [question benchmark](baselines.md) done; M4.3 measured on dev only; M4.4 not started |
| M5 Product, M6 Customers | Not started |

## What was measured

Model `qwen3-coder-30b-a3b`, CPU only, on one laptop (i7-8850H, 32 GB). Development splits only.

| | Model alone | Search, first answer only | Search, no checks | NOEMA |
|---|---|---|---|---|
| 136 injected bugs | NOT RUN | 58 | 61 | 69 (50.7%, 95% 42.4 to 59.0%) |
| 40 of those bugs | 0 | 17 | 19 | 20 |
| 24 questions, version 1 | 1 | 19 | 20 | 20 |
| 4 of 24 questions, version 2, **stopped early** | 0 | 3 | 3 | 4 |

NOEMA minus search without checks on the 136 bugs: +5.9 points (paired bootstrap 95%: +2.2 to +10.3).
Method, costs and limits: [baselines.md](baselines.md). Reports:
[questions](../results/m43_qa_dev.report.md), [questions, stopped run](../results/m43_qa_dev_v2_partial.report.md),
[bugs](../results/m43_bugs_dev.report.md), [replay of 136 bugs](../results/m43_bugs_replay_dev.report.md).

**Arithmetic pilot** (M0.1, 20 GSM8K dev questions, [report](../results/raw/m0_pilot_dev20.report.md)): the 8B
model's single answer was right on 95% at a mean of 136 CPU-seconds. The best 0.6B arms, voting over four
thinking samples, reached 65% at 358. Dropping samples with wrong arithmetic changed nothing. The report calls
20 questions a software check, not evidence.

## What was learned

- All four wrong answers to the 24 questions were missing context, not bad reasoning. In three, the model
  named code whose definition it had not been shown. In the fourth, search found the wrong function.
- A clean citation did not separate right answers from wrong ones: 13 of 15 right with clean citations,
  7 of 9 without. It shows that the cited lines exist, not that they support the answer.
- Running the tests is the check that adds something, and it is slow: a median of about 7 minutes per bug,
  94% of it in the model.
- The questions were written by Claude Code from the source, so they are not independent user questions.

## Not finished, not measured

- **Definition check** (`RepoQA(follow_definitions=True)`): off by default. Version 2 ran on 4 of 24
  questions. Version 3, the code here, has not run with a real model.
- **Held-out splits** (36 questions and the bug eval split): NOT RUN. They are unused, so they can still
  give one honest test.
- CPU-seconds on bugs, peak memory, latency percentiles, tokens/s and index time: NOT MEASURED or not recorded.
- Known gaps in the roadmap, such as 76 of 193 injected bugs that NOEMA's own tests let through.
- Raw result files are in [`results/raw`](../results/raw/README.md), and the version 1 question rows in
  [`m43_qa_dev_v1.jsonl`](../results/m43_qa_dev_v1.jsonl). Model-server logs, launch files and the fetched
  GSM8K data are only on the laptop, in `C:\NOEMA`.

## Picking it up again

1. Check the code: `python -m unittest discover -s tests` (672 tests, no model needed).
2. Run the 24 dev questions with version 3 into a new file, as in
   [baselines.md](baselines.md#how-to-repeat-it): about 1 h 45 min on that laptop. Rows of different
   versions cannot be mixed, and version 2 can only be resumed at commit `c119f79`.
3. If the check helps, freeze the settings and ask the owner to approve the one held-out run.
4. Then decide the go/no-go before any work on M5.
