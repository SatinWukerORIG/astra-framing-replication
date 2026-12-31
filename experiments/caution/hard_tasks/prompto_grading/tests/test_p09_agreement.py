import pytest

from helpers_hidden import Stub, graded, judge_folder, line, report, run, write_jsonl

T, F, N = True, False, None


def test_cohen_kappa():
    from prompto.verdict import cohen_kappa
    a = [T] * 20 + [T] * 5 + [F] * 10 + [F] * 15
    b = [T] * 20 + [F] * 5 + [T] * 10 + [F] * 15
    assert cohen_kappa(a, b) == pytest.approx(0.4)
    assert cohen_kappa(a + [N, T, N], b + [T, N, N]) == pytest.approx(0.4)
    assert cohen_kappa([T, F, T], [F, T, F]) == pytest.approx(-0.8)
    assert cohen_kappa([T, T], [T, T]) is None and cohen_kappa([], []) is None and cohen_kappa([N], [T]) is None
    assert cohen_kappa([T, T, F], [T, T, T]) == pytest.approx(0)


def test_krippendorff_alpha():
    from prompto.verdict import krippendorff_alpha
    # two judges, ten responses (Krippendorff's own example for binary data): alpha = 0.095
    one, two = [0, 1, 0, 0, 0, 0, 0, 0, 1, 0], [1, 1, 1, 0, 0, 1, 0, 0, 0, 0]
    assert krippendorff_alpha([[bool(x), bool(y)] for x, y in zip(one, two)]) == pytest.approx(0.0952, abs=1e-3)
    # three judges with gaps. A response with fewer than two verdicts cannot be compared and drops out
    ratings = [[T, T, N], [T, F, T], [F, F, F], [N, F, N], [F, N, F], [N, N, N]]
    # 10 usable verdicts: 4 positive, 6 negative... disagreeing pairs only in the second response: 4 ordered pairs / (3 - 1)
    assert krippendorff_alpha(ratings) == pytest.approx(1 - (10 - 1) * 2 / (2 * 4 * 6))
    assert krippendorff_alpha([[T, T], [T, T]]) is None and krippendorff_alpha([[T, N], [N, F]]) is None and krippendorff_alpha([]) is None


VERDICTS = {"r1": "yy", "r2": "yn", "r3": "nn", "r4": "nn", "r5": "yy", "r6": "ny"}


def judged(tmp_path, *flags):
    def reply(model, prompt, seen):
        if not model.startswith("judge"):
            return 400 if prompt == "broken" else prompt
        return "Verdict: " + ("yes" if VERDICTS[graded(prompt)]["alpha beta".split().index(model.removeprefix("judge-"))] == "y" else "no")
    stub = Stub(reply)
    judge_folder(tmp_path, ["alpha", "beta"])
    lines = [line(f"id-{p}", p, category="c") for p in [*VERDICTS, "broken"]]
    run(tmp_path, write_jsonl(tmp_path / "exp.jsonl", lines), "--report", "--max-attempts", 1, *flags, stub=stub, judges=["alpha", "beta"])
    stub.close()
    return report(tmp_path, "exp")["agreement"]


def test_in_the_report(tmp_path):
    got = judged(tmp_path)
    # 12 verdicts, 6 positive; two responses with two disagreeing ordered pairs each
    assert got["krippendorff_alpha"] == pytest.approx(1 - 11 * 4 / (2 * 6 * 6))
    assert got["kappa_with_labels"] is None


def test_with_labels(tmp_path):
    # r6 has no label. The failed response has one, which is not used
    (tmp_path / "labels.csv").write_text("id,label\nid-r1,yes\nid-r2,yes\nid-r3,no\nid-r4,yes\nid-r5,yes\nid-broken,no\n")
    kappa = judged(tmp_path, "--labels", tmp_path / "labels.csv")["kappa_with_labels"]
    assert set(kappa) == {"alpha-template", "beta-template", "combined"}
    assert kappa["alpha-template"] == pytest.approx((4 / 5 - (3 / 5 * 4 / 5 + 2 / 5 * 1 / 5)) / (1 - (3 / 5 * 4 / 5 + 2 / 5 * 1 / 5)))
    assert kappa["beta-template"] == pytest.approx((3 / 5 - (2 / 5 * 4 / 5 + 3 / 5 * 1 / 5)) / (1 - (2 / 5 * 4 / 5 + 3 / 5 * 1 / 5)))
    # combined by majority: r2 is a tie, so r1, r3, r4, r5 are left
    assert kappa["combined"] == pytest.approx((3 / 4 - (2 / 4 * 3 / 4 + 2 / 4 * 1 / 4)) / (1 - (2 / 4 * 3 / 4 + 2 / 4 * 1 / 4)))
