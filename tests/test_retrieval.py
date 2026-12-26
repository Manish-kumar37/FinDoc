
import pytest

from src.retrieval import tokenize, reciprocal_rank_fusion


def test_tokenize():
    result = tokenize("Reliance Revenue Growth 2025-26")

    assert result == [
        "reliance",
        "revenue",
        "growth",
        "2025",
        "26",
    ]


def test_rrf_combines_rankings():
    ranking_1 = ["A", "B", "C"]
    ranking_2 = ["B", "A", "D"]

    scores = reciprocal_rank_fusion(
        [ranking_1, ranking_2]
    )

    assert scores["A"] == pytest.approx(
        1 / 61 + 1 / 62
    )

    assert scores["B"] == pytest.approx(
        1 / 62 + 1 / 61
    )

    assert "C" in scores
    assert "D" in scores


def test_rrf_rewards_consistent_rankings():
    ranking_1 = ["A", "B", "C"]
    ranking_2 = ["A", "C", "B"]

    scores = reciprocal_rank_fusion(
        [ranking_1, ranking_2]
    )

    assert scores["A"] > scores["B"]
    assert scores["A"] > scores["C"]


def test_rrf_rejects_invalid_k():
    with pytest.raises(ValueError):
        reciprocal_rank_fusion(
            [["A", "B"]],
            k=0,
        )
