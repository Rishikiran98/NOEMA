# Raw result files

Copied from the laptop on 2026-12-28, when work on NOEMA stopped. They hold model replies, which are
unverified.

| File | What it is |
|---|---|
| `m41_bugs_dev.jsonl` | November run on the injected bugs, dev split (`bugbench_dev_all.jsonl` on the laptop) |
| `m43_bugs_dev.jsonl` | Model alone on 40 of those bugs |
| `m43_qa_dev_v2.jsonl` | Question comparison, version 2: stopped after 4 of 24 |
| `m0_pilot_dev20.*` | Arithmetic pilot of 2026-12-20: 20 GSM8K dev questions, 8B and 0.6B models |

The version 1 question rows are in [`../m43_qa_dev_v1.jsonl`](../m43_qa_dev_v1.jsonl). In the pilot's report
and summary, the Windows user folder was replaced with `%USERPROFILE%`, and all
line endings are LF. Nothing else was changed.

Not copied: model-server logs and launch files (they name the local user folder), and the fetched GSM8K data.
