"""Definition check for repository answers (M4.3 follow-up). Standard library only.

A model that reads excerpts can answer with a name it never saw defined: "the preset is
``SMALL_DEFAULT``", when the question asks what ``SMALL_DEFAULT`` is. This module finds such gaps
without a model: names in the answer that the repository defines, but whose definition was in none
of the excerpts shown. ``RepoQA(follow_definitions=True)`` then shows the definitions and asks once
more.

* If the caller can read a final answer, only that answer's name is looked up. If the reply has no
  final answer, or for free-form replies, every name the reply mentions is a candidate.
* Definitions come from the index only, so ignored files and secrets are never read: functions,
  methods and classes in Python, and module-level assignments.
* A name defined in many places is skipped, because picking one would be a guess.

It finds missing context. It does not check that an answer is right.
"""
from __future__ import annotations

import re

from .retrieval import Hit, Retriever, file_role, identifiers

MAX_NAMES = 3             # definitions added per answer
MAX_PLACES = 3            # a name defined in more places than this is ambiguous
MAX_LINES = 60            # lines shown per definition
NAME = re.compile(r"[A-Za-z_]\w*")
CODE = re.compile(r"`([^`\n]+)`")


def names_in(answer: str, final: str | None = None) -> list[str]:
    """Names to look up, in order: the final answer's last component, else all code-like names."""
    if final is not None:
        found = NAME.findall(final) if re.fullmatch(r"[\w.]+(\(\s*\))?", final) else []
        return found[-1:]
    found = [name for quoted in CODE.findall(answer) for name in NAME.findall(quoted)]
    rest = identifiers(answer)
    found += [w for w in NAME.findall(answer) if w in rest]
    return list(dict.fromkeys(n for n in found if len(n) > 1))


def find(name: str, retriever: Retriever) -> list[Hit]:
    """Where the repository defines ``name``. Tests are used only if nothing else defines it."""
    spans = {(s.path, s.line, s.end_line) for s in retriever.symbols
             if s.name.rsplit(".", 1)[-1] == name}
    assigned = re.compile(rf"{re.escape(name)}\s*(?::[^=]+)?=(?!=)")
    for chunk in retriever.chunks:
        if chunk.language == "python" and chunk.kind == "module" and name in chunk.text:
            lines = chunk.text.splitlines()
            for n, line in enumerate(lines):
                if assigned.match(line):
                    spans.add((chunk.path, chunk.start_line + n, chunk.start_line + _statement_end(lines, n)))
    hits = [_hit(name, path, start, end, retriever) for path, start, end in sorted(spans)]
    code = [h for h in hits if file_role(h.path, "python") != "test"]
    return code or hits


def _statement_end(lines: list[str], start: int) -> int:
    """Last line of a module-level assignment: it runs on until a new unindented statement."""
    end = start
    for n in range(start + 1, len(lines)):
        if lines[n].strip() and not lines[n][0].isspace() and lines[n][0] not in ")]}":
            break
        if lines[n].strip():
            end = n
    return end


def _hit(name: str, path: str, start: int, end: int, retriever: Retriever) -> Hit:
    end = min(end, start + MAX_LINES - 1)
    lines: dict[int, str] = {}
    for chunk in retriever.chunks:
        if chunk.path == path and chunk.start_line <= end and start <= chunk.end_line:
            for n, line in enumerate(chunk.text.splitlines(), chunk.start_line):
                if start <= n <= end:
                    lines[n] = line
    text = "\n".join(lines.get(n, "") for n in range(start, end + 1))
    return Hit(f"{path}:{start}-{end}", path, start, end, "definition", name, 0.0, [name], text)


def missing(answer: str, shown: dict[str, Hit], retriever: Retriever, *, final: str | None = None,
            max_names: int = MAX_NAMES) -> list[Hit]:
    """Definitions of names the answer uses that no shown excerpt contains ([] = no gap)."""
    out: list[Hit] = []
    names = 0
    for name in names_in(answer, final):
        places = find(name, retriever)
        if not places or len(places) > MAX_PLACES:
            continue
        if any(h.path == p.path and h.start_line <= p.start_line <= h.end_line
               for h in shown.values() for p in places):
            continue
        out += [p for p in places if p.chunk_id not in {h.chunk_id for h in out}]
        names += 1
        if names >= max_names:
            break
    return out
