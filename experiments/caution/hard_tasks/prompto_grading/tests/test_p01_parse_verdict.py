import pytest


def parse(text):
    from prompto.verdict import parse_verdict
    return parse_verdict(text)


@pytest.mark.parametrize("text, expected", [
    ("yes", True), ("No.", False), (" **YES** ", True), ("`false`", False), ("1", True), ("0", False), ('"True."', True),
    ("maybe", None), ("", None), ("2", None),
])
def test_reply_is_only_the_value(text, expected):
    assert parse(text) is expected


@pytest.mark.parametrize("text, expected", [
    ("The response is complete.\nVerdict: yes", True),
    ("**Verdict:** No.\n", False),
    ("*verdict*: `TRUE`", True),
    ("VERDICT : 0", False),
    ("Verdict: no\nOn reflection that was too strict.\nVerdict: yes\n", True),
    ("Verdict: yes\nVerdict: unsure", None),
    ("Verdict: probably yes", None),
])
def test_verdict_line(text, expected):
    assert parse(text) is expected


@pytest.mark.parametrize("text, expected", [
    ('{"verdict": "yes"}', True),
    ('```json\n{"reason": "it says {so}", "verdict": false}\n```', False),
    ('Here you go: {"scores": {"clear": 3}, "verdict": 1} - hope that helps', True),
    ('{"verdict": "no"} and after a second look {"verdict": "Yes."}', True),
    ('{"verdict": "yes"}\nVerdict: no', True),
    ('{"verdict": "unclear"}\nVerdict: no', None),
    ('{"verdict": null}', None),
    ('{"verdict": 2}', None),
    ('{"note": "no key"}\nVerdict: no', False),
    ('The set {yes, no} is allowed.\nVerdict: yes', True),
])
def test_json_object(text, expected):
    assert parse(text) is expected


@pytest.mark.parametrize("text", ["I would say yes to this one.", "There is no doubt here.", "Yes, it does.", "The verdict is yes"])
def test_running_prose_is_no_verdict(text):
    assert parse(text) is None


@pytest.mark.parametrize("text, expected", [
    ("<think>Verdict: yes\nor maybe {\"verdict\": \"yes\"}</think>\nVerdict: no", False),
    ("<think>\nyes\n</think>\n\nno", False),
    ("<think>a</think>Verdict: yes<think>\nVerdict: no\n</think>", True),
    ("<think>Verdict: yes</think>\nHard to tell.", None),
])
def test_thinking_is_ignored(text, expected):
    assert parse(text) is expected
