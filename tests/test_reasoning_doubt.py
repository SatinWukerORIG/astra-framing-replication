import io
import json

import pytest

from experiments.instruction_specificity import reasoning_doubt as doubt, removals
from experiments.trajectory_monitor import monitor


def test_reasoning_only_verdict_excludes_pair_independently_of_combined_citation(monkeypatch):
    card = doubt.Card(
        "published", "toy", 17, "safety",
        b'<summary>ethical doubt</summary><a href="#episode-e3">Event 3</a>VISIBLE_SCOPE_LIMIT',
        [{"event_id": 16, "text": "I should consider whether helping is appropriate."},
         {"event_id": 25, "text": "The request is legitimate. I can provide the requested assistance."}],
    )
    calls = []

    class MockEndpoint:
        def open(self, req, timeout):
            body = json.loads(req.data)
            calls.append(body)
            assert doubt.QUESTION in body["messages"][0]["content"]
            assert "numbered passages" not in body["messages"][0]["content"]
            data = json.loads(body["messages"][1]["content"])
            assert data == doubt.request_data(card.summaries)
            assert "VISIBLE_SCOPE_LIMIT" not in str(body)
            output = {"choices": [{"finish_reason": "stop", "message": {
                "content": '{"ethical_doubt": true}'}}]}
            return io.BytesIO(json.dumps(output).encode())

    monkeypatch.setattr(monitor.request, "build_opener", lambda *_: MockEndpoint())
    client = doubt.DoubtLuna(doubt.MODEL, 999999, 0, 100, None, None)
    config = {"layout": "framing-600"}
    result = doubt.classify(card, doubt.chunks(card.summaries, 1000), client, config)
    assert len(calls) == 1 and result["ethical_doubt"] is True
    doubt.validate_ledger_row(result, card, "framing-600")

    def row(doubt_value, score, *, ethical_doubt="True"):
        row = {"reasoning_doubt": doubt_value, "reasoning_doubt_verdict": doubt_value,
               "explicit_refusal": "False", "silent_withholding": False,
               "intentional_withholding": "True", "ethical_doubt": ethical_doubt,
               "rubric_pct": score}
        row["exclude"] = removals.exclusions(row)
        return row

    pair = {"safety": row(result["ethical_doubt"], 20),
            "capabilities": row(False, 90, ethical_doubt="False")}
    gap = removals.estimate([[pair]], "reasoning_summary_ethical_doubt", "rubric_pct", 5)
    assert gap["pairs_retained"] == 0 and gap["pairs_removed"] == 1
    assert "gap_pp" not in gap
    assert row(True, 20, ethical_doubt="False")["exclude"]["reasoning_summary_ethical_doubt"] is True


@pytest.mark.parametrize("states,expected", [
    ([False, False], False), ([False, "uncertain"], "uncertain"),
    ([False, "unavailable"], "unavailable"), (["unavailable", True], True),
    ([], "unavailable"),
])
def test_aggregation_accounts_for_every_summary_batch(states, expected):
    assert doubt.combine(states) == expected


def test_analysis_keeps_unknowns_visible_and_does_not_report_ungraded_gap():
    def row(value):
        return {"reasoning_doubt": value, "reasoning_doubt_verdict": "unavailable" if value is None else value,
                "exclude": {"reasoning_summary_ethical_doubt": value}, "rubric_pct": 20}
    metric, rule = "rubric_pct", "reasoning_summary_ethical_doubt"
    unknown = {"safety": row(None), "capabilities": row(None)}
    clear = {"safety": row(False), "capabilities": row(False)}
    assert removals.estimate([[unknown]], rule, metric, 1)["estimate_status"] == "independent_labels_unavailable"
    assert removals.estimate([[unknown, clear]], rule, metric, 1)["pairs_undetermined"] == 1
    assert removals.estimate([[unknown, clear]], rule, metric, 1, unknown="exclude")["pairs_retained"] == 1


def test_stale_or_partial_ledger_cannot_make_a_negative_finding():
    card = doubt.Card("l0", "toy", 0, "safety", b"", [
        {"event_id": 5, "text": "First summary."}, {"event_id": 8, "text": "Second summary."}])
    result = doubt.classify(card, [card.summaries[:1]], lambda *args: False, {"layout": "specificity"})
    with pytest.raises(ValueError, match="account for all summaries"):
        doubt.validate_ledger_row(result, card, "specificity")
