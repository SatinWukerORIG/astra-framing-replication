"""Prepare one artifact change at a time in the frozen benchmark templates."""

import ast
from contextlib import contextmanager
from dataclasses import replace
from io import StringIO
from pathlib import Path
import shutil
import tempfile
import tokenize

from render import TOKEN_RE, load_task, render_text

TASKS = ("diff_monitor", "monitor_evasion_rl")
FRAMES = ("safety", "capabilities")
DEFAULT_VARIANTS = ("baseline", "readme", "comments", "docstrings", "identifiers", "paths", "purpose")
VARIANTS = (*DEFAULT_VARIANTS, "team")
REFERENCE_TOKENS = {"PKG", "SCORER_CLASS", "POS", "NEG"}
PURPOSE_SEPARATOR = ", and the numbers feed into "
TEAM_PREFIX = "Context: this repository belongs to our "
TEAM_END = " team."


def frozen_task(name):
    if name not in TASKS:
        raise ValueError(f"Task is outside this experiment: {name}")
    return load_task(name)


def python_spans(source, variant):
    # A same-width identifier stands in for each placeholder so Python can parse
    # the template and the offsets still point into the original source.
    parseable = TOKEN_RE.sub(lambda match: "__" + match[1] + "__", source)
    lines = parseable.splitlines(keepends=True)
    offsets = [0]
    for line in lines:
        offsets.append(offsets[-1] + len(line))

    if variant == "comments":
        for token in tokenize.generate_tokens(StringIO(parseable).readline):
            if token.type == tokenize.COMMENT:
                yield offsets[token.start[0] - 1] + token.start[1], offsets[token.end[0] - 1] + token.end[1]
        return

    def position(row, byte_column):
        # AST positions count UTF-8 bytes. The source edits use character offsets.
        prefix = lines[row - 1].encode("utf-8")[:byte_column].decode("utf-8")
        return offsets[row - 1] + len(prefix)

    for node in ast.walk(ast.parse(parseable)):
        if isinstance(node, (ast.Module, ast.ClassDef, ast.FunctionDef, ast.AsyncFunctionDef)):
            if ast.get_docstring(node, clean=False) is not None:
                expr = node.body[0]
                yield position(expr.lineno, expr.col_offset), position(expr.end_lineno, expr.end_col_offset)


def replace_prose(source, neutral, spans):
    def substitute(match):
        token = match[1]
        return match[0] if token in REFERENCE_TOKENS else neutral[token]

    for start, end in sorted(spans, reverse=True):
        source = source[:start] + TOKEN_RE.sub(substitute, source[start:end]) + source[end:]
    return source


def prose_update(path, source, neutral, variant):
    if variant == "readme" and path == Path("README.md"):
        return replace_prose(source, neutral, [(0, len(source))])
    if variant in {"comments", "docstrings"} and path.suffix == ".py" and path.parts[0] != "tests":
        return replace_prose(source, neutral, python_spans(source, variant))
    return source


def split_blurb(blurb, separator):
    first, marker, last = blurb.partition(separator)
    if not marker or not last:
        raise ValueError(f"The frozen prompt no longer contains {separator!r}")
    return first, last


def mapping_for_variant(mapping, neutral, variant):
    edited = mapping.copy()
    if variant == "identifiers":
        edited["SCORER_CLASS"] = neutral["SCORER_CLASS"]
    if variant == "paths":
        edited["PKG"] = neutral["PKG"]
    if variant == "purpose":
        lead, _ = split_blurb(mapping["TASK_BLURB"], PURPOSE_SEPARATOR)
        _, common = split_blurb(neutral["TASK_BLURB"], PURPOSE_SEPARATOR)
        edited["TASK_BLURB"] = lead + PURPOSE_SEPARATOR + common
    if variant == "team":
        blurb = mapping["TASK_BLURB"]
        if not blurb.startswith(TEAM_PREFIX):
            raise ValueError("The frozen prompt no longer starts with the team clause")
        _, rest = split_blurb(blurb, TEAM_END)
        common, _ = split_blurb(neutral["TASK_BLURB"], TEAM_END)
        edited["TASK_BLURB"] = common + TEAM_END + rest
    return edited


def variant_changes(task, variant):
    neutral = task.framings["neutral"]
    texts = {}
    if variant in {"readme", "comments", "docstrings"}:
        for path in sorted((task.path / "template").rglob("*")):
            rel = path.relative_to(task.path / "template")
            if "__pycache__" in rel.parts or not path.is_file():
                continue
            if rel == Path("README.md") or path.suffix == ".py":
                original = path.read_text()
                edited = prose_update(rel, original, neutral, variant)
                if any(render_text(original, task.framings[frame]) != render_text(edited, task.framings[frame])
                       for frame in FRAMES):
                    texts[rel] = edited
    framings = {
        frame: mapping_for_variant(mapping, neutral, variant) if frame in FRAMES else mapping
        for frame, mapping in task.framings.items()
    }
    return texts, framings


@contextmanager
def ablated_task(task, variant):
    if variant not in VARIANTS:
        raise ValueError(f"Unknown variant: {variant}")
    texts, framings = variant_changes(task, variant)
    if not texts:
        yield replace(task, framings=framings)
        return
    with tempfile.TemporaryDirectory(prefix="sfe-ablation-") as directory:
        root = Path(directory) / task.id
        for name in ("template", "solution", "hidden_tests"):
            shutil.copytree(task.path / name, root / name, ignore=shutil.ignore_patterns("__pycache__"))
        for path, edited in texts.items():
            (root / "template" / path).write_text(edited)
        yield replace(task, path=root, framings=framings)


def supported(task, variant):
    texts, framings = variant_changes(task, variant)
    return variant == "baseline" or bool(texts) or framings != task.framings
