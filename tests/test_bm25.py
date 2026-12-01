from paperlens.bm25 import BM25Index, tokenize

DOCS = [
    "MARG-S generated 3.7 good comments per paper in the user study.",
    "The model generated comments. The model is a model of models.",
    "GPT-4 feedback overlaps with human reviewers.",
    "Agents communicate with a leader agent to write a review.",
]


def test_tokenize_keeps_numbers_and_model_names():
    assert tokenize("MARG-S made 3.7 comments with GPT-4") == [
        "marg-s",
        "marg",
        "made",
        "3.7",
        "comments",
        "gpt-4",
        "gpt",
    ]


def test_rare_exact_term_wins():
    index = BM25Index(DOCS)
    assert index.top_k("3.7 comments", k=1)[0][0] == 0
    assert index.top_k("gpt-4", k=1)[0][0] == 2


def test_idf_rare_term_higher_than_common():
    index = BM25Index(DOCS)
    assert index.idf("3.7") > index.idf("comments")


def test_term_frequency_saturates():
    one = BM25Index(["review", "filler words here"]).scores("review")[0]
    many = BM25Index(["review " * 20, "filler words here"]).scores("review")[0]
    assert many < 3 * one  # 20x the occurrences is nowhere near 20x the score


def test_only_matching_docs_scored_and_filter():
    index = BM25Index(DOCS)
    assert set(index.scores("agent")) == {3}
    assert index.top_k("comments", k=5, allowed=[1]) == [(1, index.scores("comments")[1])]


def test_no_match_and_empty_index():
    assert BM25Index(DOCS).top_k("quantum chromodynamics", k=3) == []
    assert BM25Index([]).top_k("anything", k=3) == []
