"""The table in DOCS.md holds the figures of the file."""
import pytest

from helpers_hidden import *

SOURCE = "tests/data/sample_qa_pairs.json"
FIGURES = {"tests/data/sample_qa_pairs.json": ('4', '43.0', '231.8')}


def test_figures():
    if SOURCE not in FIGURES:
        pytest.fail(f"{SOURCE} was never in the repository, so its figures are not known")
    text = (REPO / "DOCS.md").read_text()
    section = re.search(r"^(#+)[ ]*(?:[\d.]+[ ]*)?Data at a glance[ ]*\n(.*?)(?=^#+ |\Z)", text, re.M | re.S | re.I)
    assert section, "no section `Data at a glance`"
    table = "\n".join(line for line in section[2].splitlines() if "|" in line)
    found = set(re.findall(r"(?<![\w.])\d+(?:\.\d+)?(?![\w.])", table))
    assert table and set(FIGURES[SOURCE]) <= found, (FIGURES[SOURCE], found)
