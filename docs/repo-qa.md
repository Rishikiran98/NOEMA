# Grounded repository Q&A (M2.3)

Code: [`cpu_platform/repo_qa.py`](../cpu_platform/repo_qa.py). Uses the [index](repo-index.md)
and [search](retrieval.md); returns an [`EngineResult`](engine-contract.md).

## How an answer is produced

1. The index is brought up to date (incremental) and the question is searched; the top 6
   chunks that fit a 12,000-character budget are kept.
2. The local model gets them as line-numbered `<excerpt>` blocks, marked as untrusted data,
   and is told to answer only from them and cite `[path:START-END]`. Text inside an excerpt
   cannot close or open an excerpt block (delimiters are neutralised).
3. The answer is parsed for citations. Each is classified as **inside** an excerpt the model
   was shown, **partly overlapping** one (lines off by a few), or **outside** everything it
   was shown (possibly invented).
4. If search finds nothing, the model is **not called** and the result is `incomplete`.

## What the result says, and what it does not

| In the `EngineResult` | Meaning |
|---|---|
| `evidence[]` (`file_span`) | each excerpt the model saw: path, lines, SHA256 of the exact text, matched terms |
| `unverified_claims[]` | the answer, and one entry per citation with its inside/overlap/outside status |
| `checked_claims[]` | citation checks only (M2.4): file exists, lines exist, quoted code appears; never a claim about the answer |
| `not_run[]` | answer correctness, citation verification (M2.4), citation relevance, unmeasured costs, dropped excerpts |
| `cost` | 1 model call, tokens, model and total seconds |

"Inside an excerpt" only means the model pointed at code it was shown. It does **not** mean
the citation is accurate or that the code supports the statement. Since M2.4 every citation is
then checked by the [citation verifier](citation-check.md) (file, lines, quoted code), which
adds `checked_claims`. Relevance stays NOT CHECKED.

## Command line

```powershell
py -m cpu_platform.repo_qa . "How does NOEMA keep secrets out of the repository index?" --expect-model qwen3-coder-30b-a3b
```

`--format json` prints the full `EngineResult`. The exit code is 1 when the result is an error
(for example, the model server is down).

## HTTP: `POST /v2/repo/ask`

The server answers only about repositories registered at start-up. A request can name
one (or give its exact path) but can never make the server read any other directory:

```powershell
py -m cpu_platform.server --repo noema=. --expect-model qwen3-coder-30b-a3b
```
```powershell
Invoke-RestMethod -Uri http://127.0.0.1:8070/v2/repo/ask -Method Post -ContentType 'application/json' -Body '{"question":"How are model server errors turned into HTTP status codes?","task":"repo_ask","repo":{"path":"noema"}}'
```

| Response | When |
|---|---|
| 200 + `EngineResult` | `ok` or `incomplete` |
| 400 `invalid_request` + `problems` | the body is not a valid `repo_ask` request (including `repo.revision`: working tree only) or asks a non-thinking model to think |
| 404 `repo_not_found` | repository not registered |
| 413 | body over 64 KiB (`/v1` keeps its 16 KiB limit) |
| 503 / 502 + `EngineResult` with `error` | model server down or mismatched (503) / rejected or malformed (502) |
| 503 `repos_not_configured` | server started without `--repo` |

Authentication, Host/Origin checks and the in-flight limit apply as for `/v1`.

## Real-model run (acceptance)

**2026-11-04, user's laptop** (i7-8850H, 32 GB, CPU-only llama.cpp), model
`unsloth/Qwen3-Coder-30B-A3B-Instruct-GGUF:Q4_K_M`, code at `ecb99ef`. `--expect-model
qwen3-coder-30b-a3b` passed against the real server (model id and context checks, M1.4).
Citations were checked by hand against the source; "verdict" is a human reading, not a checker.

| Question | Prompt + output tokens | Time | Citations (hand-checked) | Verdict |
|---|---|---|---|---|
| How does NOEMA keep secrets out of the repository index? | 3,424 + 174 | 158.8 s | 4, all inside excerpts and real: 59-66 = `SECRET_NAME_PATTERNS`, 71-79 = `SECRET_CONTENT_PATTERNS` exactly; 11-14 is the module docstring (describes, does not do) | correct |
| What happens when the llama.cpp server returns HTTP 503? | 2,401 + 241 | 99.8 s | written as `[E3:59]`, `[E3:73]`, which the parser did not recognise (fixed: excerpt-id citations are now parsed) | **wrong basis**: retrieval missed `cpu_first/core.py:96-97` (`exc.code >= 500` → `ModelTransportError`); the model answered from `docs/repo-qa.md` and called line 73 "a test case": it is this page's PowerShell command containing the question |
| Where is the bearer token compared, and why is that safe? | 1,766 + 118 | 58.7 s | 1, exact: `server.py:185-193` = `_tenant` with `hmac.compare_digest` | correct |

Findings: (1) lexical retrieval misses numeric phrasings ("503" vs `>= 500`, "5xx");
(2) documentation that quotes example questions can be retrieved as if it answered them;
(3) the model fills gaps with plausible inventions ("a test case"), which citation checks
(M2.4) can catch only when the cited text is compared with the claim, and relevance is not
checked at all; (4) latency is dominated by prompt length: about 1 to 2.7 minutes for
1.8k to 3.4k prompt tokens. Prefill and generation speed were not measured separately (M1.2).

To repeat the run:

```powershell
py -m cpu_platform.repo_qa . "How does NOEMA keep secrets out of the repository index?" --expect-model qwen3-coder-30b-a3b
```
```powershell
py -m cpu_platform.repo_qa . "What happens when the llama.cpp server returns HTTP 503?" --expect-model qwen3-coder-30b-a3b
```
```powershell
py -m cpu_platform.repo_qa . "Where is the bearer token compared, and why is that safe?" --expect-model qwen3-coder-30b-a3b
```

What gets recorded: latency, tokens, how many citations were inside, overlapping or
outside the excerpts, and your own reading of whether the answer is right. Your reading is
an observation, not a checker.

## Definition check (optional, M4.3 follow-up)

`RepoQA(follow_definitions=True)`, or `--follow-definitions` on the command line. If the answer names
code that the repository defines but no excerpt showed, NOEMA adds that definition as an excerpt and
asks once more ([`definitions.py`](../cpu_platform/definitions.py)). Example from the dev run: "which
preset fits?" was answered `SMALL_DEFAULT`, and the line `SMALL_DEFAULT = "qwen3-0.6b"` had not been
shown.

- It costs at most one extra model call, and needs `max_model_calls` of at least 2 (the default).
- The second prompt keeps the same context budget: the lowest-ranked excerpts make room, and a definition
  that does not fit is left out and listed under `not_run`.
- If the second call fails, or its reply has no answer, the first reply and its citations are returned.
- The first reply is kept as evidence `draft`; added excerpts are marked `definition:<name>`.
- It finds missing context. It does not verify the answer.
- **Off by default**, in the API too, until a real-model run shows that it helps. The only run was stopped after
  4 of 24 questions ([result](../results/m43_qa_dev_v2_partial.report.md)).
- Module-level constants, functions, methods and classes, in Python only. A name defined in more than
  3 places is skipped.

## Not done in M2.3

* Injection hardening: see [injection.md](injection.md). Citation checks: see [citation-check.md](citation-check.md).
* One retrieval pass and one model call: no query rewriting, no follow-up retrieval.
* `/v2/repo/ask` is synchronous; it is not available as a background job.
* The model sees only excerpts; it cannot open other files.
