import pytest

from fair_solar import evaluation


def test_score_detections() -> None:
    labels = {"a": [(0.0, 0.0, 10.0, 10.0), (20.0, 20.0, 30.0, 30.0)], "b": []}
    predictions = {
        "a": [((0.0, 0.0, 10.0, 10.0), 0.9), ((20.0, 20.0, 29.0, 29.0), 0.8), ((50.0, 50.0, 60.0, 60.0), 0.7)],
        "b": [((1.0, 1.0, 5.0, 5.0), 0.6)],
    }
    scores = evaluation.score_detections(predictions, labels, 0.5)
    assert set(scores) == {"precision", "recall", "f1", "ap50"}
    assert scores["precision"] == pytest.approx(2 / 4)
    assert scores["recall"] == pytest.approx(1.0)
    assert scores["f1"] == pytest.approx(2 * 0.5 * 1.0 / 1.5)
    assert scores["ap50"] == pytest.approx(1.0)  # both true positives outrank every false positive
    strict = evaluation.score_detections(predictions, labels, 0.85)
    assert (strict["precision"], strict["recall"]) == (1.0, 0.5)
    empty = evaluation.score_detections({"a": [], "b": []}, labels, 0.5)
    assert (empty["precision"], empty["recall"], empty["f1"], empty["ap50"]) == (0.0, 0.0, 0.0, 0.0)


def test_box_iou_and_matching() -> None:
    assert evaluation.box_iou((0, 0, 10, 10), (5, 0, 15, 10)) == pytest.approx(1 / 3)
    flags = evaluation.match_chip([((0, 0, 10, 10), 0.9), ((0, 0, 10, 10), 0.8)], [(0, 0, 10, 10)])
    assert flags == [True, False]  # a label is matched once
