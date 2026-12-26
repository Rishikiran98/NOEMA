"""Repository-QA benchmark (roadmap M4.2). Standard library only.

    python -m cpu_platform.qabench status
    python -m cpu_platform.qabench check       # hashes, splits, gold lines at the pinned state

Each question has a short answer that a program can check (a number or a name) and the gold file
and lines that contain it. Two repositories, both pinned: NOEMA at a commit (``git archive``) and
the vendored more-itertools of the bug benchmark. The questions are frozen by SHA-256 in
``data/repoqa/manifest.json`` with a seeded dev/eval split per repository. ``freeze`` refuses to
overwrite it. The three-way comparison that uses it is ``cpu_platform.baselines`` (M4.3).

Grading reads only the last ``ANSWER:`` line of a reply and compares it with the accepted answers.
It says nothing about the reasoning or the citations around it.
"""
from __future__ import annotations

import argparse
from collections import Counter
from decimal import Decimal, InvalidOperation
import json
from pathlib import Path
import random
import re
import sys
import tempfile

from .audit import tree_digest
from .bugbench import REPOS, materialize, read_jsonl
from .retrieval import frozen_sha256

BENCH_DIR = Path("data/repoqa")
DEFAULT_SEED = 20261226
DEV_SHARE = 0.4
ANSWER_TYPES = ("integer", "number", "name")
NOT_FOUND = "NOT FOUND"
ANSWER_LINE = re.compile(r"^[\s>*_`#-]*ANSWER[\s*_`]*:[\s*]*(.*?)\s*$", re.I | re.M)

FORMATS = {"integer": "<integer>", "number": "<number>", "name": "<name only, as written in the code>"}


def answer_format(answer_type: str) -> str:
    return (f"End your reply with exactly one line in this form: ANSWER: {FORMATS[answer_type]}\n"
            f"If you cannot tell, end it with: ANSWER: {NOT_FOUND}")


def extract_answer(text: str | None) -> str | None:
    """The value on the last ``ANSWER:`` line, unquoted; None if there is none or it says NOT FOUND."""
    found = ANSWER_LINE.findall(text or "")
    if not found:
        return None
    value = found[-1].strip().strip("`'\"*").rstrip(".").strip("`'\"* ")
    value = re.sub(r"\s*\[[^\]]*:\d+[^\]]*\]$", "", value)      # a citation after the value
    value = value.strip("`'\"* ")
    return None if not value or value.upper() == NOT_FOUND else value


def normalize(value: str | None, answer_type: str) -> str | None:
    """Canonical form for comparing and voting, or None when it is not of the asked type."""
    if value is None:
        return None
    if answer_type in ("integer", "number"):
        try:
            number = Decimal(value.replace(",", "").replace("_", ""))
        except InvalidOperation:
            return None
        if not number.is_finite() or (answer_type == "integer" and number != number.to_integral_value()):
            return None
        return format(number.normalize(), "f")
    return re.sub(r"\(\s*\)$", "", value).strip().casefold() or None


def is_correct(value: str | None, question: dict) -> bool:
    got = normalize(value, question["answer_type"])
    if got is None:
        return False
    accepted = {normalize(a, question["answer_type"]) for a in question["accept"]}
    if got in accepted:
        return True
    # A qualified name (module.function) is the same answer as the bare one.
    return question["answer_type"] == "name" and re.fullmatch(r"[\w.]+", got) is not None \
        and got.rsplit(".", 1)[-1] in accepted


def assign_splits(questions: list[dict], seed: int) -> dict[str, list[str]]:
    splits: dict[str, list[str]] = {"dev": [], "eval": []}
    for repo in sorted({q["repo"] for q in questions}):
        ids = sorted(q["id"] for q in questions if q["repo"] == repo)
        random.Random(f"{seed}:{repo}").shuffle(ids)
        cut = round(len(ids) * DEV_SHARE)
        splits["dev"] += ids[:cut]
        splits["eval"] += ids[cut:]
    return {k: sorted(v) for k, v in splits.items()}


def load(split: str | None = None, out_dir: Path = BENCH_DIR) -> tuple[dict, list[dict]]:
    manifest = json.loads((out_dir / "manifest.json").read_text(encoding="utf-8"))
    path = out_dir / "questions.jsonl"
    if frozen_sha256(path) != manifest["sha256"]:
        raise SystemExit(f"{path} does not match its frozen manifest SHA-256; restore the original file")
    rows = read_jsonl(path)
    if split:
        wanted = set(manifest[split])
        rows = [q for q in rows if q["id"] in wanted]
    return manifest, rows


def materialize_pinned(manifest: dict, name: str, dest: Path, root: Path = Path(".")) -> Path:
    """Copy a benchmark repository to ``dest``, refusing source that is not the frozen state."""
    info = manifest["repos"][name]
    base = materialize(REPOS[name], dest, commit=info["commit"], root=root)
    if not info["commit"] and tree_digest(base)[0] != info["tree_sha256"]:
        raise SystemExit(f"{name}: {info['path']} differs from the source the questions were frozen on "
                         "(tree SHA-256); restore the original files")
    return base


def freeze(noema_commit: str, seed: int = DEFAULT_SEED, out_dir: Path = BENCH_DIR, created: str = "") -> dict:
    target = out_dir / "manifest.json"
    if target.exists():
        raise SystemExit(f"{target} exists: the benchmark is frozen")
    questions = read_jsonl(out_dir / "questions.jsonl")
    splits = assign_splits(questions, seed)
    manifest = {
        "schema": "noema-repoqa/1", "frozen_utc": created, "file": "data/repoqa/questions.jsonl",
        "sha256": frozen_sha256(out_dir / "questions.jsonl"), "count": len(questions),
        "repos": {"noema": {"commit": noema_commit},
                  "more_itertools": {"commit": None, "path": REPOS["more_itertools"].path,
                                     "tree_sha256": tree_digest(REPOS["more_itertools"].path)[0]}},
        "split_seed": seed, "dev": splits["dev"], "eval": splits["eval"],
        "written": "by Claude Code from the source, before any model or retrieval result on them was seen",
        "bias_note": "the author read the code while writing; these are not independent user questions, and "
                     "lookups of one fact are easier than real engineering questions",
        "contamination_note": "both repositories are public; a model may know more-itertools by heart",
        "use": {"dev": "tune prompts, context and budgets",
                "eval": "one run with settings frozen on dev; needs the user's approval (CLAUDE.md)"},
    }
    target.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    return manifest


def check(out_dir: Path = BENCH_DIR, root: Path = Path(".")) -> list[str]:
    """Problems ([] = fine): splits, ids, answer types, and gold lines at the pinned repositories."""
    manifest, questions = load(None, out_dir)
    problems = []
    ids = [q["id"] for q in questions]
    if len(set(ids)) != len(ids) or len(ids) != manifest["count"]:
        problems.append("duplicate ids or a wrong count")
    if sorted(manifest["dev"] + manifest["eval"]) != sorted(ids):
        problems.append("dev and eval do not partition the questions")
    if len({q["question"].casefold() for q in questions}) != len(ids):
        problems.append("duplicate questions")
    with tempfile.TemporaryDirectory(prefix="noema-repoqa-") as tmp:
        bases = {name: materialize_pinned(manifest, name, Path(tmp) / name, root) for name in manifest["repos"]}
        for q in questions:
            if q["answer_type"] not in ANSWER_TYPES or not all(is_correct(a, q) for a in q["accept"]):
                problems.append(f"{q['id']}: accepted answers do not grade as correct")
            if not q["gold"]:
                problems.append(f"{q['id']}: no gold lines")
            for g in q["gold"]:
                path = bases[q["repo"]] / g["path"]
                lines = path.read_text(encoding="utf-8").splitlines() if path.is_file() else []
                if not 1 <= g["start"] <= g["end"] <= len(lines):
                    problems.append(f"{q['id']}: gold span {g['path']}:{g['start']}-{g['end']} does not exist")
                elif not lines[g["start"] - 1].strip().startswith(g["first_line"]):
                    problems.append(f"{q['id']}: gold span {g['path']}:{g['start']} starts with other text")
    return problems


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="NOEMA repository-QA benchmark (M4.2)")
    parser.add_argument("command", choices=("status", "check"))
    args = parser.parse_args(argv)
    if args.command == "check":
        problems = check()
        print(json.dumps({"ok": not problems, "problems": problems}, indent=2))
        return 0 if not problems else 1
    manifest, questions = load()
    side = {i: s for s in ("dev", "eval") for i in manifest[s]}
    table = Counter(f"{q['repo']}/{side[q['id']]}" for q in questions)
    print(json.dumps({"count": manifest["count"], "sha256": manifest["sha256"], "repos": manifest["repos"],
                      "table": dict(sorted(table.items()))}, indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
