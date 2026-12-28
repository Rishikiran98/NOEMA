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

import ast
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
    paths = {c.path for c in retriever.chunks
             if c.language == "python" and c.kind == "module" and name in c.text}
    for path in paths:
        spans |= {(path, start, end) for start, end in _assignments(name, _source(path, retriever))}
    hits = [_hit(name, path, start, end, retriever) for path, start, end in sorted(spans)]
    code = [h for h in hits if file_role(h.path, "python") != "test"]
    return code or hits


def _source(path: str, retriever: Retriever, start: int = 1, end: float = float("inf")) -> str:
    """Lines ``start``-``end`` of an indexed file, put together from its chunks (which overlap, and
    leave out some blank lines)."""
    lines: dict[int, str] = {}
    for chunk in retriever.chunks:
        if chunk.path == path and chunk.start_line <= end and start <= chunk.end_line:
            lines.update((n, line) for n, line in enumerate(chunk.text.splitlines(), chunk.start_line)
                         if start <= n <= end)
    return "\n".join(lines.get(n, "") for n in range(start, max(lines, default=0) + 1))


def _assignments(name: str, source: str) -> list[tuple[int, int]]:
    """Line spans of the module-level assignments to ``name``, also inside ``if``, ``try`` and the like."""
    try:
        todo: list[ast.AST] = [ast.parse(source)]
    except (SyntaxError, ValueError):       # the index has no symbols for such a file either
        return []
    spans = []
    while todo:
        node = todo.pop()
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
            continue
        if isinstance(node, ast.Assign) or isinstance(node, ast.AnnAssign) and node.value:
            targets = node.targets if isinstance(node, ast.Assign) else [node.target]
            if any(isinstance(n, ast.Name) and isinstance(n.ctx, ast.Store) and n.id == name
                   for target in targets for n in ast.walk(target)):
                spans.append((node.lineno, node.end_lineno))
        elif not isinstance(node, ast.expr):
            todo += ast.iter_child_nodes(node)
    return spans


def _hit(name: str, path: str, start: int, end: int, retriever: Retriever) -> Hit:
    end = min(end, start + MAX_LINES - 1)
    return Hit(f"{path}:{start}-{end}", path, start, end, "definition", name, 0.0, [name],
               _source(path, retriever, start, end))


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
