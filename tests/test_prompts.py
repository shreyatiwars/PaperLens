import pytest

from paperlens.models import Chunk
from paperlens.prompts import (
    LLMAnswer,
    build_messages,
    citation_problem,
    extract_markers,
    normalize_markers,
)
from paperlens.retrieval import RetrievedChunk


def hit(i: int, text: str, pages=(3, 3)) -> RetrievedChunk:
    chunk = Chunk(
        chunk_id=f"marg::c{i:04d}",
        paper_id="marg",
        paper_title="MARG",
        section="7.2 Total good comments",
        page_start=pages[0],
        page_end=pages[1],
        chunk_index=i,
        text=text,
    )
    return RetrievedChunk(chunk=chunk, score=1.0)


def test_build_messages_numbers_sources_and_includes_question():
    messages = build_messages("How many?", [hit(0, "A.").chunk, hit(1, "B.", pages=(4, 5)).chunk])
    assert [m["role"] for m in messages] == ["system", "user"]
    assert "ONLY the numbered sources" in messages[0]["content"]
    user = messages[1]["content"]
    assert '<source id="S1" paper="MARG" section="7.2 Total good comments" p. 3>\nA.' in user
    assert '<source id="S2"' in user and "pp. 4-5" in user
    assert user.endswith("Question: How many?")


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        ("It made 3.7 comments [S2]. Users liked it [S1][S3].", [2, 1, 3]),
        ("Variants [1, S3] and [S2; 4] and [s5].", [1, 3, 2, 4, 5]),
        ("Repeated [S1] then [S1].", [1]),
        ("Not markers: [Table 2] and [Liang et al., 2023] and [i].", []),
    ],
)
def test_extract_markers(text, expected):
    assert extract_markers(text) == expected


def test_normalize_markers():
    assert normalize_markers("A [1, S3]. B [s2].") == "A [S1][S3]. B [S2]."


def test_citation_problem():
    ok = LLMAnswer(answerable=True, answer="Fact [S1]. Fact [S2].")
    assert citation_problem(ok, n_sources=2) is None

    uncited = LLMAnswer(answerable=True, answer="A fact with no source.")
    assert "no citation markers" in citation_problem(uncited, n_sources=2)

    invented = LLMAnswer(answerable=True, answer="Fact [S1][S7].")
    assert "cites S7, but only S1-S2 exist" in citation_problem(invented, n_sources=2)

    refusal = LLMAnswer(answerable=False, answer="The sources do not say.")
    assert citation_problem(refusal, n_sources=2) is None


def test_uncited_claims_are_rejected():
    real = LLMAnswer(
        answerable=True,
        answer="MARG-S generates overly-long reviews, which may be a drawback. "
        "Its feedback is also specific and actionable [S3].",
    )
    problem = citation_problem(real, n_sources=5)
    assert "without a citation" in problem and "overly-long reviews" in problem


def test_uncited_sentences_rules():
    from paperlens.prompts import uncited_sentences

    assert uncited_sentences("In summary: [S1] said so. Short one.") == []
    # marker placed after the full stop still counts for the sentence before it
    assert uncited_sentences("MARG-S generated far more good comments overall. [S2]") == []
    assert uncited_sentences("This sentence makes a claim without any marker at all.") == [
        "This sentence makes a claim without any marker at all."
    ]
