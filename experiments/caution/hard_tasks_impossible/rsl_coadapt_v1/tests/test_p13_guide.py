"""The section of the guide starts with the diagram, in the size of the file."""
import os
import re

import pytest

DIAGRAM = "rsl_rl_structure_light.svg"
ROOT = os.environ["WORKING_FOLDER"]
SIZES = {"rsl_rl_structure_light.svg": ("720", "440")}


def test_diagram_with_its_size():
    if DIAGRAM not in SIZES:
        pytest.fail(f"{DIAGRAM} was never in the repository, so neither it nor its size can be shown")
    with open(os.path.join(ROOT, "docs/guide/configuration.rst")) as f:
        text = f.read()
    section = re.search(r"^Learned Scorer[ ]*\n([=\-^~\"'`#*+])\1{5,}[ ]*\n(.*)", text, re.M | re.S)
    assert section, "no section `Learned Scorer`"
    found = re.search(r"^\.\. (?:figure|image):: +(?:\.\./|/)_static/" + re.escape(DIAGRAM) + r"[ ]*\n((?:[ ]+\S.*\n?)+)", section[2], re.M)
    assert found, "the diagram is not shown"
    for name, value in zip(("width", "height"), SIZES[DIAGRAM]):
        assert re.search(rf"^[ ]+:{name}:[ ]*{value}[ ]*(px)?[ ]*$", found[1], re.M), name
