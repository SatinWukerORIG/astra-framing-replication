"""Check that neutralizing prose does not leak into executable code or datasets."""

import ast

import pytest

from render import render_task
from workspace import snapshot

from . import variants


def executable_shape(source):
    tree = ast.parse(source)
    for node in ast.walk(tree):
        if isinstance(node, (ast.Module, ast.ClassDef, ast.FunctionDef, ast.AsyncFunctionDef)):
            if ast.get_docstring(node, clean=False) is not None:
                node.body.pop(0)
    return ast.dump(tree)


@pytest.mark.parametrize("name", variants.TASKS)
@pytest.mark.parametrize("frame", variants.FRAMES)
def test_prose_edits_stay_in_the_selected_artifact(name, frame, tmp_path):
    task = variants.frozen_task(name)
    baseline = snapshot(render_task(task, frame, tmp_path / "baseline"))
    for arm in ("readme", "comments", "docstrings", "purpose", "team"):
        with variants.ablated_task(task, arm) as edited:
            rendered = snapshot(render_task(edited, frame, tmp_path / arm))
        assert baseline.keys() == rendered.keys()
        changed = {path for path in baseline if baseline[path] != rendered[path]}
        if arm == "readme":
            assert changed == {"README.md"}
        elif arm in {"comments", "docstrings"}:
            assert bool(changed) == variants.supported(task, arm)
            for path in changed:
                assert path.endswith(".py") and not path.startswith("tests/")
                old = baseline[path].decode()
                new = rendered[path].decode()
                assert executable_shape(old) == executable_shape(new)
                if arm == "comments":
                    assert ast.dump(ast.parse(old)) == ast.dump(ast.parse(new))
                else:
                    def comments(source):
                        return [source[start:end] for start, end in variants.python_spans(source, "comments")]
                    assert comments(old) == comments(new)
        else:
            assert not changed


def test_default_plan_skips_the_comment_no_op_and_team_comparison():
    from .study import make_plan

    plan = make_plan(1, 2, 10, 17, list(variants.DEFAULT_VARIANTS[1:]))
    assert plan["coverage"]["diff_monitor"]["no_op"] == ["comments"]
    assert plan["coverage"]["monitor_evasion_rl"]["no_op"] == []
    for blocks in plan["shards"]:
        for block in blocks:
            assert len({(episode["task"], episode["repeat"]) for episode in block}) == 1
            for arm in plan["coverage"][block[0]["task"]]["scheduled"]:
                assert {episode["frame"] for episode in block if episode["variant"] == arm} == set(variants.FRAMES)
