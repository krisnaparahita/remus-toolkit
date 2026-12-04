import math

import pytest

from remus.evaluation import (
    _parse_judge_reply,
    citation_validity,
    extract_answer_choice,
    hit_at_k,
    ndcg_at_k,
    precision_at_k,
    recall_at_k,
    reciprocal_rank,
)
from remus.types import Chunk, RAGResult


@pytest.mark.parametrize("text, expected", [
    ("Choice: B\nReason: because.", "B"),
    ("choice: (c) something", "C"),
    ("Final answer: D", "D"),
    ("The answer is A.", "A"),
    ("Choice: B/C/D/E\nReason: hedging", None),          # a hedge across options is not an answer
    ("Choice: B, C", None),
    ("Choice: B or C", None),
    ("A. Ectopic pregnancy is the most likely diagnosis because...", "A"),   # bare leading letter
    ("A. Disseminated gonococcemia\nReason: ... Therefore, the most likely diagnosis is option (B).", "B"),  # later conclusion wins
    ("Based on the findings, the most likely diagnosis is C. Pneumonia.", "C"),  # narrative conclusion only
    ("Choice: <B>\nReason: ...", "B"),                   # angle brackets copied from the format line
    ("Choice: <B. Metformin>", "B"),
    ("Choice: <A/B/C/D>", None),                         # bracketed hedge stays unreadable
    ("Choice: BReason: glued to the next word", "B"),
    ("Choice: CAR T-cell therapy is ...", None),         # option text starting with a capital letter is not a letter
    ("Jawaban yang paling tepat adalah B karena ...", "B"),
    ("Pilihan: D", "D"),
    ("I am not sure.", None),
    ("the word diagnostic ends in c but is not an answer", None),
])
def test_extract_answer_choice(text, expected):
    assert extract_answer_choice(text) == expected


@pytest.mark.parametrize("raw, expected", [
    ("Score: 0.8", 0.8),
    ("score 1", 1.0),
    ("Score: (0.25)", 0.25),
    ("0.7", 0.7),                                        # bare number, short reply
    ("Score 1.", 1.0),
    ("1. **Medical inaccuracy**: the reasoning is unsound", math.nan),   # list marker is not a score
    ("The reasoning is medically unsound [1] and contradicts the evidence [2]. " * 3, math.nan),  # long reply, no Score line
    ("Score: 1.7", 1.0),                                 # clamped
])
def test_parse_judge_reply(raw, expected):
    value = _parse_judge_reply(raw, "faithfulness")
    if math.isnan(expected):
        assert math.isnan(value)
    else:
        assert value == pytest.approx(expected)


def test_retrieval_metrics_are_document_level_and_bounded():
    # one gold document split into three chunks, all three retrieved, plus two other chunks
    retrieved = ["doc1", "doc1", "doc2", "doc1", "doc3"]
    relevant = {"doc1"}
    assert recall_at_k(retrieved, relevant, 5) == 1.0           # not 3.0
    assert hit_at_k(retrieved, relevant, 5) == 1.0
    assert ndcg_at_k(retrieved, relevant, 5) == pytest.approx(1.0)  # gain once, at rank 1
    assert precision_at_k(retrieved, relevant, 5) == pytest.approx(3 / 5)
    assert reciprocal_rank(retrieved, relevant) == 1.0

    assert recall_at_k(["doc2", "doc3"], relevant, 2) == 0.0
    assert hit_at_k(["doc2", "doc3"], relevant, 2) == 0.0
    assert reciprocal_rank(["doc2", "doc1"], relevant) == 0.5
    assert ndcg_at_k(["doc2", "doc1"], relevant, 2) == pytest.approx(1 / math.log2(3))
    assert recall_at_k(["doc1"], {"doc1", "doc2"}, 5) == 0.5

    for function in (recall_at_k, hit_at_k, precision_at_k, ndcg_at_k):
        assert math.isnan(function(retrieved, set(), 5))
    assert math.isnan(reciprocal_rank(retrieved, set()))


def test_citation_validity():
    chunks = [Chunk(id="abc", text="t", language="en"), Chunk(id="def", text="t", language="en")]
    assert citation_validity(RAGResult("q", "Reason [abc] and [zzz]", chunks, 0.1)) == 0.5
    assert citation_validity(RAGResult("q", "no citations", chunks, 0.1)) == 0.0
    assert math.isnan(citation_validity(RAGResult("q", "[abc]", [], 0.1)))
