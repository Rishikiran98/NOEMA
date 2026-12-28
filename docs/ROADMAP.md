# NOEMA roadmap

> **Work stopped on 2026-12-28 at the owner's request.** See [STATUS.md](STATUS.md) for what was built,
> measured and left open. The plan below is kept as it was.

**Definition of success:** NOEMA is a private, CPU-native reasoning engine that businesses can
deploy on their own infrastructure, trust with meaningful work, and pay to use.

**First product: NOEMA Engine.** Private reasoning infrastructure for software engineering
teams: deploy locally, connect a private codebase, ask complex engineering questions, run
controlled verification, and get auditable answers or proposed code changes, with no
cloud-hosted inference. First customers: teams with sensitive repositories, on-premises
requirements or strict inference-cost limits.

**Why this fits the architecture:** code comes with a real checker (tests and execution), and
claims about a codebase can be checked against its source. A local model proposes; exact
execution and source checks verify; search picks what survives. The differentiator is the
**audit trail**: what was executed, what passed, and which claims were verified against the
source.

How Claude Code uses this file: see [CLAUDE.md](../CLAUDE.md). Take the first unchecked task
in the current milestone, tick it in the same PR, and add a line to the progress log.

---

## v1.0 release gates

Proposed acceptance thresholds, not capabilities NOEMA has today. Numbers marked *TBD* are
fixed in M4, once a representative workload and hardware baseline exist.

| Dimension | v1.0 target |
|---|---|
| Accuracy | Measurable improvement over the direct-model baseline on the M4 workload, held-out, with a paired confidence interval |
| Verification | Every result separates verified facts (with the checker that verified them) from unverified model claims |
| Reliability | ≥ 99.5% of requests end in a well-formed result or explicit error under supported conditions |
| Privacy | Local-only by default; documented data retention; no mandatory external inference |
| Deployment | Reproducible install on supported Windows and Linux CPU hardware |
| Security | Isolated tool execution, access controls, security tests, no unresolved critical vulnerabilities |
| Performance | Published p50/p95 latency, RAM and CPU per supported hardware profile (*TBD targets*) |
| Commercial | ≥ 3 external pilots with repeat use, ≥ 1 paying customer |

---

## Status snapshot (v0.10.0)

**Works today:** CPU-only llama.cpp launcher with hardware detection and GPU hiding; local
API; exact arithmetic and propositional-logic checkers; reasoning-text arithmetic checker
with grounding; paired matched-compute experiment harness; frozen dev/eval splits with leak
guard; provenance (model SHA256, build, RSS); Markdown reports with failure labels; SQLite
jobs; 245 offline tests.

**Measured on real hardware so far:** Qwen3-0.6B at ~28 tokens/s on an i7-8850H (6 threads);
on 5 smoke questions, free-form reasoning 5/5 vs grammar-constrained plans 1/5.

**Not yet:** any codebase capability, code execution, a real-model benchmark beyond smoke
questions, installers, auth, or external users.

---

## Plan to v1.0 (agreed 2026-11-08)

The order in which the remaining milestones are worked. The task lists below stay the source
of truth for acceptance criteria; this section only sequences them.

**Where things stand (2026-11-08):**
- **M1:** done except M1.2 (laptop tokens/s).
- **M2:** done except M2.1 (laptop index time).
- **M3:** done; M3.5 stays open for the M4.3 comparison.
- **M4.1:** the benchmark is built and frozen (277 mutants); its first real-model dev run
  stopped with a model error (server not ready).
- **M0:** not started; it no longer blocks anything.

### Phase A: measure (M4)

1. **Dev run of the bug benchmark** (laptop). Run 20 dev mutants with the model server confirmed
   up (`/health` returns 200), then all 139.
2. **Tune on dev only.** Change the prompt, context, candidate count and budgets from the dev
   failures. Candidates to try: feeding a failed candidate's test output into the next attempt,
   and removing duplicate candidates. Re-run dev after each change.
3. **M4.2:** a repository-QA benchmark of at least 50 questions with gold files and lines,
   frozen. It extends the 40 retrieval questions.
4. **M4.3:** three baselines at matched CPU-seconds on both benchmarks: (a) the model alone,
   (b) the model plus retrieval, (c) NOEMA in full. Paired results with bootstrap intervals,
   then **one** eval run with settings frozen on dev, with the user's approval. This closes
   M3.5.
5. **M4.4:** a performance profile (p50/p95 latency, peak RAM, CPU-seconds, index time) that
   sets the TBD release gates. The open laptop measurements (M1.2 tokens/s, M2.1 index time)
   are taken at the same time.

**Go/no-go after M4** (as below): if NOEMA in full does not beat the model plus retrieval at
matched cost, revisit the search and verification design before M5.

### Phase B: productize (M5), in this order

1. **M5.4 installer:** Windows installer and Linux package, with a pinned llama.cpp build and
   model hashes. No pilot can start without it.
2. **M5.2 authentication and audit log:** API keys, roles, and a log of every request, fed by
   the M3.6 audit reports.
3. **M5.1 stable `/v2` API and Python SDK:** ask, fix and audit, plus a deprecation policy for
   the `/v1` routes.
4. **M5.3 security:** a threat model, tests against the OWASP LLM Top 10, secret redaction, and
   signed audit reports (left open in M3.6).
5. **M5.5 monitoring** (opt-in), then **M5.6 operations docs** (install, upgrade, retention).

### Phase C: customers (M6)

Three local pilots on real repositories. Their failures feed back into M2 to M4. Then the
willingness-to-pay test and pricing, and v1.0 once every release gate is met.

### Known gaps to close along the way

- [ ] NOEMA's own tests let 76 of 193 injected bugs through in the M4.1 build (39%).
  Strengthen them; this also makes the benchmark harder.
- [ ] One unidentified test failed once (2026-11-07) and did not recur; find it if it returns.
- [ ] No `/v2` endpoint for audit reports yet (CLI only).
- [ ] The M4.1 build keeps a mutant after a single failing run, so a flaky test can admit one:
  `nm-042093970d` (a 120 to 119 size margin) was "caught" by an in-flight counter test and is not
  caught on the laptop. A rebuild (or M4.1 v2) should confirm each catch with a second run;
  until then such mutants show up as `not_caught_here` and are left out of the rate.
- [ ] Python repositories only; other languages wait until after v1.0 unless pilots need them.

---

## M0: Evidence baseline (parallel with M1; runs on the user's laptop)

Closes out the arithmetic research thread so its result informs the engine design.

- [x] **M0.1** Run the 20-question GSM8K pilot on the frozen **dev** split and commit its `results/*.report.md`.
  *Setup (once):* `py -m pip install datasets psutil`; `py scripts\fetch_gsm8k.py --limit 200`;
  `py -m cpu_platform.datasets freeze` only if `data\splits\manifest.json` does not exist yet
  (never `--force`); then `py -m cpu_platform.datasets validate`.
  *Servers:* two model servers, each in its own PowerShell window left running:
  `py -m cpu_platform.launch --model qwen3-0.6b --port 8080` and
  `py -m cpu_platform.launch --model qwen3-8b --port 8081`.
  *Run:* `scripts\run_windows_pilot.ps1 --dataset data/splits/dev.jsonl --limit 20 --output results/m0_pilot_dev20.jsonl`
  (later arguments override the script's defaults). The report header must read `split: **dev**`, not `unregistered` or `eval`.
  *Accept:* `results/m0_pilot_dev20.report.md` committed (`.gitignore` admits `results/*.report.md`); progress log records accuracy and CPU-seconds per arm.
- [ ] **M0.2** Decide which reasoning mode NOEMA Engine uses by default (prose reasoning, native thinking, sampled + checked) based on M0.1.
  *Accept:* decision and evidence written in `docs/decisions/0001-default-reasoning-mode.md`.

## M1: Engine foundation

- [x] **M1.1** Gap audit: v0.10 against the product goal (security, API stability, execution, retrieval, packaging, observability).
  *Accept:* `docs/audit-v0.10.md` with a prioritized gap list; each gap mapped to a roadmap task or marked out of scope.
- [ ] **M1.2** Coder-model presets in `hardware.py` / `launch.py`: Qwen3-Coder-30B-A3B (MoE, ~3B active parameters per token) and a dense 7B coder as fallback; RAM-fit checks.
  Each preset declares whether the model supports thinking; thinking flags (`/no_think`, `enable_thinking`, `--reasoning`) are sent only to models that do, not to anything whose name contains `qwen3` (audit G4).
  *Accept:* `--list-models` shows them; dry-run tests; user runs one and records tokens/s in the progress log.
- [x] **M1.3** Versioned request/result contract (`EngineRequest`, `EngineResult`) with fields for evidence, verified claims, unverified claims, execution records, cost and NOT RUN items.
  *Accept:* dataclasses plus JSON schema in `docs/`; contract tests; existing endpoints unchanged.
- [x] **M1.4** Model adapter interface: llama.cpp adapter validates model identity, context size and per-request thinking before serving (audit G5); transport failures (connection, timeout, HTTP error) are reported as retryable upstream errors, internal errors are not (audit G3).
  *Accept:* clear startup errors on mismatch; tests with `fake_llama.py`, including a programming error that must not come back as 503 retryable.

- [x] **M1.5** API hardening (audit G1, G2): reject requests whose `Host` is not a loopback name or the bound address, or whose `Origin` is cross-site, with 403 (DNS-rebinding defence); a catch-all handler turns any unexpected exception into `500 {"error": "internal_error", "request_id": ...}` and logs the traceback locally without request bodies; the launcher documents or sets `--api-key` for llama.cpp.
  *Accept:* regression tests for a foreign `Host`, a cross-site `Origin`, and an injected internal exception (client gets a JSON 500, not a dropped connection); all existing tests pass.

## M2: Codebase grounding

- [ ] **M2.1** Local repository indexer: walks a repo honouring `.gitignore`; skips binaries, large files and likely secrets (`.env`, keys); chunks Python by function/class via `ast`, other files by line windows; incremental re-index by mtime and hash.
  *Accept:* indexes NOEMA itself in < 10 s on the laptop; tests for ignore rules, secret skipping and incremental updates.
- [x] **M2.2** Retrieval: BM25 keyword search over chunks plus symbol lookup (definitions, call sites). Standard library only.
  *Accept:* retrieval eval on ≥ 30 hand-written NOEMA questions with gold files; recall@5 reported.
- [x] **M2.3** Grounded codebase Q&A: retrieve, answer with `file:line` citations, return an EngineResult.
  *Accept:* `/v2/repo/ask` endpoint (or CLI) works against a fake model; real-model run recorded.
- [x] **M2.4** Citation verifier: every cited file exists, line ranges are valid, quoted code matches the source exactly; unverifiable citations are labelled, not dropped silently.
  *Accept:* adversarial tests (invented file, wrong lines, paraphrased quote, real-but-irrelevant citation flagged as "exists, relevance NOT CHECKED").
- [x] **M2.5** Prompt-injection hardening for repository content (comments or docs telling the model to ignore instructions).
  *Accept:* adversarial fixtures; repository text always passed as data, never as instructions.

## M3: Execution and verification

- [x] **M3.1** Sandbox interface (`run(command, workdir, timeout, network=False) -> ExecutionRecord`) with a `dev` backend: temporary copy of the repo, timeouts, output caps, network-disabling environment, resource limits where the OS supports them.
  *Accept:* every ExecutionRecord states its backend and that `dev` is **not a security boundary**; tests for timeout, output cap, and no writes to the original repo.
- [x] **M3.2** Container backend (Docker or WSL2): no network, read-only base, CPU/RAM limits, non-root.
  *Accept:* same contract tests as M3.1 pass; documented setup on Windows and Linux.
- [x] **M3.3** Test runner: detect and run `unittest` / `pytest`; parse pass/fail per test; record duration.
  *Accept:* works on NOEMA's own suite inside the sandbox.
- [x] **M3.4** Patch pipeline: model proposes a unified diff; validate it (applies cleanly, touches only allowed paths, size limit); apply in the sandbox copy only.
  *Accept:* adversarial diffs (path traversal, binary, huge, touching tests to make them pass) are rejected or flagged.
- [ ] **M3.5** Propose-and-test search: N candidate patches, run targeted then full tests, keep passing ones, prefer the smallest diff; stop early when one passes.
  *Accept:* matched-cost comparison against single-shot in M4.
- [x] **M3.6** Audit report: Markdown and JSON per request, covering question, retrieved evidence, citations and their status, commands run, test results, patch, cost, and what was NOT checked.
  *Accept:* a human can reproduce every verified claim from the report alone.

## M4: Evaluation (the accuracy gate)

- [x] **M4.1** Injected-bug benchmark: AST mutation operators (flip comparison, off-by-one, swapped operands, wrong constant, dropped condition) applied to functions covered by tests; keep only mutants the tests catch; the engine must restore passing tests without editing tests.
  *Accept:* ≥ 200 mutants from NOEMA plus ≥ 1 other open-source Python repo; frozen dev/eval split using `cpu_platform.datasets`; generator seeds recorded.
- [x] **M4.2** Repository-QA benchmark: questions with gold files/lines and checkable answers.
  *Accept:* ≥ 50 questions, frozen split.
- [ ] **M4.3** Baselines at matched CPU-seconds: (a) model alone, no retrieval; (b) model + retrieval, no verification; (c) NOEMA full (retrieval + citation check + sandboxed tests + search).
  *Accept:* paired results with bootstrap intervals; held-out eval run once with settings frozen on dev.
- [ ] **M4.4** Performance profile per supported hardware: p50/p95 latency, peak RAM, CPU-seconds, index time.
  *Accept:* published table; sets the *TBD* release-gate numbers.

**Go/no-go after M4:** if NOEMA full doesn't beat model + retrieval at matched cost, revisit the
search and verification design before M5. The audit trail alone may still be a product, but
the claim changes.

## M5: Productization

- [ ] **M5.1** Stable versioned API plus Python SDK; deprecation policy for legacy routes.
- [ ] **M5.2** Authentication (local API keys → configurable), roles, audit log of every request.
- [ ] **M5.3** Threat model and security test suite (OWASP LLM Top 10 as reference); secrets redaction in logs and traces.
- [ ] **M5.4** Windows installer and Linux package with pinned llama.cpp build and model hashes; no PowerShell steps for end users.
- [ ] **M5.5** Monitoring: health, request metrics, error rates, resource use; opt-in only.
- [ ] **M5.6** Deployment and operations docs; upgrade and data-retention controls.

## M6: Customer validation

- [ ] **M6.1** Three external pilots on real repositories (on their hardware, their data stays local).
- [ ] **M6.2** Failure taxonomy from pilot use feeds back into M2–M4.
- [ ] **M6.3** Willingness-to-pay test; pricing and licensing model.
- [ ] **M6.4** v1.0 launch when every release gate is met.

---

## Out of scope until after v1.0

Pretraining or fine-tuning foundation models; general-intelligence claims; multi-node
clusters; public internet-facing SaaS; autonomous agents acting outside the sandbox; new
arithmetic benchmark modes not needed by M0.

## Known risks

- **Model capability:** small models may not pick correct fixes often enough for search to
  help; mitigated by MoE coder models (M1.2) and measured in M4.
- **CPU latency:** large repos and multi-candidate search can be slow; M4.4 decides the supported envelope.
- **Sandbox escape:** the `dev` backend is not isolation; nothing customer-facing ships on it (M3.2).
- **Benchmark leakage:** public code benchmarks are in training data; injected-bug and
  private-repo evaluations (M4.1, M6) are the primary evidence.
- **Overclaiming:** passing tests don't prove a fix is correct; reports say exactly what was checked.

---

## Progress log

One line per merged PR: `YYYY-MM-DD | task | change | measured result (or NOT RUN)`.

- 2026-11-03 | — | Roadmap and CLAUDE.md created | NOT RUN
- 2026-11-03 | M1.1 | `docs/audit-v0.10.md`: 20 prioritized gaps mapped to tasks; added M1.5; M0.1 instructions fixed (dev split, two servers, report commit) | 2 P0 gaps confirmed by local probe (DNS-rebinding Host accepted; internal error drops connection); no model run
- 2026-11-03 | M1.5 | Host/Origin allowlist (403) + `--allowed-host`; catch-all JSON 500 with request id; JSON 405 for PUT/PATCH/OPTIONS; opt-in `LLAMA_API_KEY` sent by all model clients, launcher records whether llama.cpp enforces it; 21 new tests (266 total) | Offline only; real llama.cpp key enforcement NOT RUN
- 2026-11-03 | M1.2 (code; task stays open) | Presets `qwen3-coder-30b-a3b` (MoE, 3.3B active) and `qwen2.5-coder-7b`; per-preset thinking flag (fixes audit G4: no `/no_think` / `--reasoning` for non-hybrid models), KV-cache size, 16k context; RAM budget max(60%, RAM − 10 GB); `--list-models` shows role, active params, memory need; 16 new tests (282 total) | tokens/s NOT RUN: awaiting laptop run
- 2026-11-03 | M1.3 | `cpu_platform/contract.py`: EngineRequest/EngineResult 1.0 (evidence, checked claims verified/refuted, unverified claims, executions, cost, NOT RUN), strict stdlib decoder + cross-field rules (dev backend never a security boundary; unmeasured cost must be in not_run); generated `docs/engine-contract-v1.schema.json`; v1 ask/logic adapters; /v1 unchanged; 28 new tests (310 total) | Offline only; no model run
- 2026-11-03 | M1.4 | `cpu_platform/model_adapter.py` + `--expect-model/--min-ctx/--expect-sha256`: served model's identity, context and file hash checked before serving, fail closed (G5); model errors classified transport (503, retryable) / rejected 4xx (502) / bad response (502) / mismatch (503), bugs no longer reported as retryable outages (G3); thinking requests to non-thinking models are 400; 29 new tests (339 total), suite 28 s → 18 s | Offline only; real llama.cpp `/props` fields and `-hf` model ids NOT RUN
- 2026-11-04 | M2.1 (code; task stays open for the laptop timing) | `cpu_platform/repo_index.py` + `ignore.py`: gitignore-compatible walker (matches `git ls-files -co --exclude-standard` on a tricky fixture and on NOEMA), no symlink/junction following, binary/non-UTF-8/large/secret (name + content) skipping without storing secrets, `ast` chunks per function/method/class header + 60-line windows, symbols, SQLite index outside the repo (0600), incremental by size/mtime then SHA256; 24 new tests (363 total) | Cloud container: NOEMA 117 files / 1,182 chunks in 0.22 s, unchanged re-index 0.005 s; laptop NOT RUN
- 2026-11-04 | M2.2 (code; task stays open for the held-out run) | `cpu_platform/retrieval.py`: code-aware BM25 (path/symbol weighting, definition bonus, docs/tests × 0.6), `defs` and `calls` (call sites with enclosing function; index schema 2 adds refs, v1 auto-upgrades); 40 frozen questions written before the code (20 dev / 20 eval, SHA256 manifest), `.noemaignore` keeps them unindexed; 22 new tests (385 total) | dev (tuned on): recall@5 0.80 plain BM25 → 0.95 frozen, recall@1 0.75, MRR 0.82; held-out eval (user-approved, run once at `978a353`): recall@5 0.95, recall@1 0.70, MRR 0.80; one miss (q25, lexical gap)
- 2026-11-04 | M2.3 (code; task stays open for the real-model run) | `cpu_platform/repo_qa.py` + `POST /v2/repo/ask` + CLI: retrieve, line-numbered untrusted excerpts (delimiters neutralised), answer with `[path:START-END]`, `EngineResult` with every excerpt as `file_span` evidence and the answer + each citation (inside/overlapping/outside the excerpts) as unverified claims; no model call when nothing is retrieved; server answers only for `--repo NAME=PATH` registrations; 26 new tests (411 total) | Fake model only; real-model run NOT RUN
- 2026-11-04 | M2.3 real run, M1.4 real check | User's laptop, Qwen3-Coder-30B-A3B Q4_K_M at `ecb99ef`: `--expect-model qwen3-coder-30b-a3b` passed on real llama.cpp; 3 questions answered in 58.7 s / 99.8 s / 158.8 s (1,766-3,424 prompt tokens); human-checked: 2 correct with exact real citations, 1 wrong basis (retrieval missed `core.py:96-97`, model cited docs and invented "a test case"); parser now reads `[E3:59]`-style citations the model used | Tokens/s split NOT MEASURED (M1.2 open); RAM not measured (working set read 0.02 GB, mmap'd weights not counted)
- 2026-11-04 | M2.4 | `cpu_platform/citation_check.py`, run by `repo_qa` on every answer: path safety (no absolute, `..`, symlink escapes), reads only files the index accepted (secret/ignored files never opened), file and line-range checks, quotes (inline exact, fenced modulo indentation) tied to the citation that follows them, results as `citation_check.file/lines/quote` checked claims; relevance always NOT CHECKED; `verify` CLI re-checks saved results; bracketed dotfile/extensionless citations now parsed; 24 new tests (435 total) | On the real laptop answers: Q1's 4 citations and 2 quotes verified (a first version falsely refuted 2 of them, caught and fixed); Q2's doc citations verify as existing with relevance NOT CHECKED, so the checker cannot catch that answer's error
- 2026-11-04 | M2.5 | `cpu_platform/injection.py` + `injection_eval.py`, wired into `repo_qa`: repository text only inside escaped `<excerpt>` blocks (tested for every fixture), chat-template tokens / `<think>` / bidi and zero-width characters made inert and visible, rule restated after the excerpts, instruction-like excerpts flagged (never dropped) and answer echoes flagged; 8 adversarial fixtures with canaries in `data/injection/` (not indexed as NOEMA code); 18 new tests (453 total) | Flags on NOEMA: 11 of 1,401 chunks, all model-directed text; fixtures 8/8 flagged (development number); stand-ins 8/8 vs 0/8; real-model attack success rate NOT RUN
- 2026-11-04 | M3.1 | `cpu_platform/sandbox.py`: `Sandbox.run(command, workdir, timeout, network) -> ExecutionRecord` + limits report; `dev` backend (requires explicit acknowledgement; every record `backend=dev`, `security_boundary=false`): temporary copy without ignored/secret/symlinked files, argv only, process-tree kill on timeout, output tail cap + flood kill, credential-free environment with dead-port proxies (network NOT blocked), POSIX rlimits (memory, file size, CPU, core); `changes()` diff; CLI; 25 new tests (478 total) | Linux: all pass (60 s sleep killed at 1 s; surviving grandchild killed, mutation-checked; 2 GiB allocation refused at 512 MiB; original repo hash unchanged); Windows NOT RUN
- 2026-11-05 | M3.3 | `cpu_platform/testrun.py`: detect pytest (config + importable) or unittest; per-test outcome/duration from a nonce-checked results file (NOEMA's unittest runner script, or pytest `--junitxml`), subtests/setUpClass/import errors, targeted runs, exit-code consistency check; documented limit: in-process forgery not detectable (pinned by a test). Fixed 3 M3.1 sandbox bugs found by the acceptance run: dead-port proxy captured loopback, copy applied `.noemaignore`, HOME/TEMP inside the copy (self-copy, index refused); 19 new tests (497 total) | NOEMA's own suite in a dev sandbox: 477 passed, 1 skipped (no `.git`), 0 failed, ~36 s; full local suite now ~81 s; Windows NOT RUN
- 2026-11-06 | M3.2 (code; task stays open for the real-Docker acceptance run) | `cpu_platform/container.py`: Docker backend (`--network none`, `--read-only` + tmpfs, single `--mount` of the sandbox folder, `--user 65534`, `--cap-drop ALL`, `no-new-privileges`, memory/CPU/pids/fsize limits, `--pull never`, `docker kill` on timeout); `security_boundary=True` only after an in-container probe (non-root, read-only root, no outbound connection, writable work area) passes, else refuses; sandbox launch refactored into backend hooks; `--backend container` on the sandbox and testrun CLIs; `tests/fake_docker.py` stand-in; docs with Windows/Linux setup; 24 new tests (521 total, 5 real-Docker skipped) | Offline through the fake: all pass (flags, every probe gate, kill on timeout, output cap, no writes, test runner); real Docker NOT RUN
- 2026-11-07 | M3.2 real run | User's laptop: Docker Desktop 4.98 (engine 29.9.2, WSL2 kernel 6.18.54.1), image `python:3.12-slim` (`sha256:4840d514c583…`), code at `4b87d43`: `py -m unittest tests.test_m32_container -v` | RealDocker 5/5 passed: isolation probe; no outbound connection, `/etc` not writable, non-root, host home not visible; timeout, output cap, no writes to the original; 1 GiB allocation refused at 256 MiB; test runner in the container. 14 fake-Docker tests skip on Windows (POSIX-only, expected). M3.2 ticked
- 2026-11-07 | fixes from the first container run of the full suite | User's laptop, `py -m cpu_platform.testrun . --backend container`: 507 passed, 2 failed, 1 error, 11 skipped (tools absent from `python:3.12-slim`), 111 s, `security_boundary: true`. Causes: Git for Windows CRLF checkout changed the frozen question file's raw SHA256 (fixed: `frozen_sha256` reads CRLF as LF, same manifest hash; `.gitattributes` `data/** -text`; regression test); a test expected output ending in exactly `OK` (now accepts `OK (skipped=N)`) | Re-run on the laptop NOT RUN yet
- 2026-11-07 | M3.4 | `cpu_platform/patch.py`: unified-diff parser (also inside ```diff fences), validation with reject/flag (path traversal, absolute/UNC, `.git`/CI/secret/start-up-hook paths, test files and pytest config protected, binary/NUL/non-UTF-8, renames/modes/symlinks, Trojan Source characters, size limits, duplicates; test-machinery tampering flagged), atomic exact-context application to the sandbox copy only (unique offsets, CRLF, no-final-newline), `changes()` cross-check; `check`/`try` CLI; 22 new tests (544 total) | Fix loop on a fixture: tests fail, patch, tests pass, original byte-identical; a test-editing "fix" is rejected; real model diffs NOT RUN
- 2026-11-07 | first full suite on Windows (host) | User's laptop at `f2f2c32`, `py -m unittest discover -s tests`: 544 tests in 396 s, 1 failure, 6 errors, 24 skipped. Causes, all fixed: (1) early 401/403/413 replies without reading the request body; Windows resets such connections, so clients got WinError 10053 instead of the response (4 errors): the server now drains up to 1 MiB, with a 5 s timeout, before replying; (2) `RepoIndex` kept its SQLite file open when refusing another repository's index, and a test leaked a connection; Windows cannot delete open files (2 errors, plus the nested-suite failure that contained them). The Windows sandbox (taskkill tree kill) and test-runner paths passed. A second laptop run, still at `f2f2c32` without these fixes, repeated them and showed one more case of the same Windows reset in two *test* fake servers (`LauncherKeyStatus`, and `fake_llama`'s 401 path) that replied before reading the body; both fixed | Re-run with the fixes: see next line
- 2026-11-07 | Windows + container verification at `78495c9` | User's laptop: `py -m unittest discover -s tests` 546 tests, **OK (skipped=24)**, 0 failures, 0 errors, 396 s (first fully green Windows run; M3.1 `taskkill` and M3.3 paths included); `py -m cpu_platform.testrun . --backend container` **535 passed, 0 failed, 0 errors**, 11 skipped (jsonschema/git/pytest absent from `python:3.12-slim`, RealDocker and nested-suite guards), 115.6 s, `security_boundary: true` | Verified on Windows host and in Docker
- 2026-11-07 | M3.5 (code; task stays open for the M4 matched-cost comparison) | `cpu_platform/fix_search.py`: baseline run, context (traceback frames, functions the failing tests call and their module code, failing test source, BM25), up to N candidates (temperature 0 then 0.7, distinct seeds), each validated (M3.4), applied to a fresh copy, targeted then full tests, smallest passing diff chosen, early stop; `EngineResult` repo_fix with every run as an execution and verified/refuted claims per candidate, "fixes the bug" unverified; 3 buggy fixtures in `data/fix_fixtures` (reference fixes only in tests); 19 new tests (565 total) | Scripted stand-in only; real model NOT RUN
- 2026-11-07 | M3.5 first real-model run | User's laptop, `qwen3-coder-30b-a3b`, container backend, `-n 4`: `inventory_offbyone` **fixed** by candidate 1 (2 changed lines, `<` to `<=`; targeted and full suites passed; 1 call, 658+103 tokens, 42 s model, 62 s total). `pricing_wrong_constant`: 4/4 candidates `does_not_apply` (51 s). `text_dropped_condition`: 4/4 `malformed` (75 s). So 1/3 fixtures passed, and the two failures were the diff format, not the tests. Fix: the patch reader now recounts hunk bodies (and no longer silently drops lines an undercounting header leaves out), accepts `@@ @@` headers, and places hunks with up to 2 context lines trimmed per end, then whitespace-insensitively, only where they match one place, all flagged. Also a new refuted/verified "patch applies" claim, problem messages in the CLI, and `--show-answers`. 13 new tests (579 total) | Real model 1/3 before the fix; re-run NOT RUN. The raw answers were not captured, so the diagnosis is inferred
- 2026-11-07 | M3.5 real-model re-run at `a339b95` | User's laptop, same settings: **3/3 fixtures passed** (targeted + full suites) on candidate 1 each: inventory 13 s, pricing 17 s (689+90 tokens), slug 18 s (644+152 tokens); flags showed the model's miscounted headers and a dropped blank line, confirming the diagnosis. Follow-up: the reported patch is now the applied change regenerated as a clean diff (the printed one was still the model's text, which `git apply` refuses); 1 changed test (it asserted the answer's last line), 1 new test (580 total) | 3/3 on hand-made fixtures; says little about capability (M4.1). Correctness of the fixes NOT CHECKED
- 2026-11-07 | M3.6 | `cpu_platform/audit.py`: Markdown + JSON report per request (`--audit DIR` on `fix_search` and `repo_qa`, `audit render` from saved files) with request, repository state (new evidence `repo`: tree SHA-256 of the files a sandbox copies, git commit/dirty), answer, patch, every checked claim with a reproduction recipe (commands + expected output; manual steps for v1 checkers; `reproducible: false` with the reason otherwise), citations, test results (new per-run evidence: selection, patch, counts, non-passing tests), commands, evidence, cost, NOT checked. Helpers: `audit digest`, `audit span`, `audit save`, `patch try --no-tests`; fix_search records each applied diff as evidence `D<n>`. 13 new tests (593 total): a scripted reader using only the saved JSON reproduces all 11 claims of a fix_search run and every citation claim of a repo_qa run (verified and refuted); editing the repository breaks the affected reproductions | Offline. A person reproducing a real-model report: NOT RUN. Digest cost on large repositories NOT MEASURED
- 2026-11-07 | M3.6 reproduced by hand | User's laptop at `4311770`, real-model report for `pricing_wrong_constant` (container backend): the report's commands gave the expected output for the baseline (the same 2 failing tests), the policy check (`ok`, flag `recounted`), lenient apply of the model's diff (`applied`, 2 flags), and the applied diff `D1` (applies with no flags, 3/3 tests pass); `audit digest` 3 files, clean at `4311770` | Reproduced; digest equality with the report and the targeted-run claim not separately checked
- 2026-11-07 | M4.1 | `cpu_platform/mutate.py` (5 AST operators as minimal source edits in function bodies) and `cpu_platform/bugbench.py` (build/check/run/status): bases NOEMA at `8e833cf` (git archive; 6 process/sandbox/network modules excluded) and more-itertools 10.5.0 (MIT, vendored with provenance); a mutant is kept only if the test modules naming its function pass on the base and fail with it; dev/eval split by function (seed 20261108), frozen with SHA-256; eval needs `--i-have-approval-for-eval` and is logged. **277 mutants** (NOEMA 117 of 193 tested, 76 survived; more-itertools 160 of 179, 15 survived, 4 timed out), dev 139 / eval 138, all 5 operators in both repos. fix_search gains a scoped confirming run (`full_select`), `index_db`, and doctest-id fallback. 21 new tests (614 total) | Build offline (dev backend, cloud). Oracle/null stand-ins: 1/1 and 0/n solved. Real model on dev: NOT RUN. Eval: not run (needs approval)
- 2026-11-08 | planning | Added "Plan to v1.0": phase A measure (dev run, tuning on dev, M4.2, M4.3 with one approved eval run, M4.4), phase B productize (M5.4 → M5.2 → M5.1 → M5.3 → M5.5/M5.6), phase C pilots (M6), plus known gaps | Planning only; nothing measured
- 2026-11-12 | M4.1 laptop run + Windows fixes | Laptop at `2c0e96e`: `bugbench status`/`check --run-tests 5 --backend container` OK; dev run reached the model but calls timed out (client default 180 s; mutant 1 then solved with an exact restore in 82.6 s, mutant 2 timed out and stopped the run). Windows suite: 615 tests, 3 failures + 5 errors, all CRLF: the regenerated diff carried `\r` in every line (would not apply on CRLF checkouts), and the mutant builder applied LF offsets to CRLF bytes. Fixed: diffs compared as LF (applying keeps the file's endings), builder normalizes and restores endings, `--model-timeout` (default 900 s) for fix_search and bugbench, a timed-out mutant no longer stops a run (3 model errors in a row or a refused connection still do). 5 new tests (619 total); each CRLF test fails without its fix | Dev benchmark: 1 solved of 2 attempted before the stop, NOT a result; re-run pending
- 2026-11-13 | Windows suite + M4.1 dev run (partial) | Laptop at `6451692`: Windows suite **619 tests, OK (skipped=24)**. Dev benchmark (`qwen3-coder-30b-a3b`, container, `-n 4`), first 28 mutants (all more-itertools, ids sorted): **14 solved**, 14 incomplete, 4-16 min per mutant; mutant 29 `baseline_failed` (its bug loops `repeatfunc` forever; here a MemoryError fails the test, in the container the process is likely killed before results are written). Change: such mutants are reported as `baseline_unusable` and left out of the rate like `not_caught_here`; `bugbench summarize RESULTS` recomputes the summary from a (partial) results file. 1 new test (620 total) | Partial, run still going; 14/28 is NOT the dev result
- 2026-11-13 | M4.1 run tooling | `bugbench summarize` on the laptop's 29 rows: 14/28 solved (Wilson 95% 0.33-0.67), 9 exact restores, 70 model calls, 13,310 s of 13,847 s in the model (~190 s per call). Added `run --resume` (keeps finished mutants, retries model errors; dev only), `candidate_outcomes` in the summary, and a mutant that is `baseline_unusable` is no longer also listed as `not_caught_here`. 1 new test (621 total) | Partial; the dev run stopped after 29 of 139
- 2026-11-15 | M4.1 failure split | Laptop partial dev run (59 of 139 done): 36/58 solved (62%, Wilson 0.49-0.73), 21 exact restores; candidate outcomes passed 36, full_failed 48, does_not_apply 19, targeted_failed 15, other 3. `full_failed` mixed "bug not fixed" with "broke other tests" because doctest failures cannot be targeted. Now each failed confirming run records the original failures still failing and the new failures (ids compared without the `tests.` prefix, a mismatch the new tests caught), rows keep every candidate's diff, and `summarize` reports `failed_candidates` (not_fixed / broke_others / both / no_detail / untargeted). 3 new tests (625 total) | Applies to mutants run after the update; the 59 earlier rows count as no_detail
- 2026-11-15 | M4.1 run robustness | Laptop resumed run: 23 more more-itertools mutants then the first NOEMA ones; the run crashed reading `cpu_platform/datasets.py` from the base copy in `%TEMP%`, which had vanished during the previous mutant (no NOEMA code path writes there; cause not identified, likely outside NOEMA). The mutant just before (`nm-042093970d`) ended with 0 failing baseline tests and should be redone. Now the base copy is hashed when made and checked before every mutant (rebuilt and logged if damaged, `base_repaired` in the row), the original file is read before the search, and `--redo ID` re-runs chosen rows with `--resume`. 2 new tests (627 total) | Run continuing; NOT a result yet
- 2026-11-18 | M4.1 run: model loading | Laptop resume: the redo of `nm-042093970d` again found no failing tests on an intact base (a flaky catch at build time, see known gaps); the next mutant got HTTP 503 (model still loading) and stopped the run. Now `run` waits for the model server before starting (up to 15 min) and, on a 503 mid-run, waits and retries that mutant once. 2 new tests (629 total) | Dev run at 85 of 139; 49/83 solved so far (59%, Wilson 0.48-0.69), NOEMA 1/3
- 2026-11-20 | M4.1 dev run, NOEMA mutants | Laptop at `2e89b7a`: 52 more mutants (all NOEMA): by my count from the log 19 solved, 32 incomplete, 1 model timeout (to retry); the base copy in `%TEMP%` lost 5 files during the run again and was detected and rebuilt before the next mutant (so no result used a damaged copy); two mutants show 19-23 h of wall time (machine suspended). Added `run --scratch DIR` (all temporary copies outside the system temp folder) and `summarize` time figures that leave out rows over 4 h (`time_outliers`, `time_without_outliers`, median per mutant). 2 new tests (631 total) | NOEMA roughly 20/53 vs more-itertools 48/80 so far (my tally; summarize gives exact numbers); 2 mutants + 1 retry left
- 2026-11-20 | M4.1 dev run complete | Laptop, `qwen3-coder-30b-a3b`, container, `-n 4`, 600 s wall budget per mutant (contract default, not set on purpose): **69/136 solved (51%, Wilson 0.42-0.59)**; more-itertools 48/80 (60%), NOEMA 21/56 (38%); 38 exact restores; 3 not scored (2 baseline crashes, 1 flaky catch), 1 model timeout counted unsolved. Of 304 candidates, 64 (21%) never reached the tests (46 did not apply, 12 no diff, 6 rejected); all 73 failures with the new split were `not_fixed`, none `broke_others`. Added `bugbench run --max-wall-seconds` (default 600, recorded in the summary). 1 new test (632 total) | Dev only; eval NOT RUN. Time figures pending `summarize` with outliers excluded
- 2026-11-20 | M4.1 dev run: time | `summarize` with suspended rows left out (3 mutants of 19-25 h): 136 mutants in 62,588 s wall (17.4 h), of which 58,643 s (94%) in the model; median 426 s per mutant; 297 model calls (~197 s each); ~900 s per solved mutant | CPU-seconds and peak RAM NOT MEASURED
- 2026-12-26 | M4.2, M4.3 (code; M4.3 stays open for the real-model runs) | `cpu_platform/qabench.py`: 60 frozen questions with checkable answers and gold lines (NOEMA at `7a0d95d` 40, more-itertools 20; dev 24 / eval 36). `cpu_platform/baselines.py`: model alone, model + retrieval and NOEMA at matched cost, paired bootstrap, eval guard; `replay` reads the arm without checks off a saved bugbench run. `RepoQA.ask` takes an answer format, temperature and seed (defaults unchanged). 23 new tests | Dev bugs, replayed from the November run (no new model calls): NOEMA 69/136 (50.7%), same samples without checks 61/136 (44.9%), first answer only 58/136 (42.6%); +5.9 points (95% +2.2 to +10.3) and +8.1 (+3.7 to +13.2). NOEMA cannot score lower on this metric. Model alone, all question arms, CPU-seconds and eval: NOT RUN
- 2026-12-26 | CI + README | Checks run on every pull request and push to `main` (closes audit G17; the repository is public, where standard GitHub runners are free). Two Windows causes behind the failed 2026-11-07 hosted run fixed: `SandboxResult.workdir` was wrong when `%TEMP%` is an 8.3 short name (`RUNNER~1`), and the sandbox dropped `PSModulePath`, so each hardware detection inside it hung for 45 s and failed (3 s outside), which pushed the nested suite past its 900 s limit. README: public, covers codebase questions, bug fixing, audit reports and the dev-only 51% with no baseline. 1 new test (633 total) | Linux offline suite passes; hosted Linux and Windows results are on the pull request; laptop NOT RUN
- 2026-12-27 | M4.3 dev runs (task stays open for the held-out eval and CPU-seconds on bugs) | Laptop at `a676b25`, `qwen3-coder-30b-a3b`, llama.cpp b13709. 24 dev questions: model alone 1, model + retrieval without checks 20, NOEMA 20, first answer only 19. Seeded sample of 40 dev bugs: model alone 0; from the November run (b12032) without checks 19, NOEMA 20, first answer only 17 | NOEMA minus model alone: +79.2 points on questions (95% +62.5 to +95.8), +50.0 on bugs (+35.0 to +65.0). NOEMA minus model + retrieval, the go/no-go comparison: 0.0 on questions, +2.5 on these bugs (+0.0 to +7.5), +5.9 on all 136 (+2.2 to +10.3). Eval NOT RUN
- 2026-12-28 | M4.3 follow-up: definition check | From the saved dev answers: 3 of the 4 wrong answers named code whose definition was never shown. `cpu_platform/definitions.py` finds such names; `RepoQA(follow_definitions=True)` shows the definitions and asks once more (off by default). `baselines qa` version 2: NOEMA uses it and stops at two equal answers; the arms without checks get matching budget, up to 8 samples. 9 new tests | Offline replay of the saved answers: triggers on those 3 questions and 2 right ones; the added text contains the accepted answer for all 3; 56 samples instead of 88 with the same 20 right. Real-model run: NOT RUN
- 2026-12-28 | M4.3 follow-up: review fixes | Nine findings on the definition check and the comparison: no crash when search finds nothing; a failed or answerless second reply keeps the first reply and its citations; the second prompt keeps the context budget; module-level assignments are read with `ast` (whole, once, also inside `if`/`try`); the first answer's citations are counted from the first answer; `--resume` checks every saved row. Question comparison is now version 3. 7 new tests | Offline replay: the same definitions are found on the saved answers; 3 of 16 second prompts lose one excerpt. Real-model run of version 3: NOT RUN
- 2026-12-28 | Work stopped | At the owner's request. `docs/STATUS.md` records the state of the project; README and this page link to it | Version 2 question run stopped after 4 of 24: NOEMA 4, without checks 3, model alone 0, too few to conclude (`results/m43_qa_dev_v2_partial.report.md`). Held-out eval: NOT RUN
- 2026-12-28 | M0.1 | Pilot run on the laptop on 2026-12-20, recorded now with the other raw result files in `results/raw` | 20 GSM8K dev questions (accuracy, mean CPU-seconds): 8B single answer 95%, 136; 0.6B single 35%, 18; thinking 45%, 89; vote of 8 55%, 138; thinking vote of 4 65%, 358; the arithmetic checker changed neither vote. Under 30 questions: a software check, not evidence
