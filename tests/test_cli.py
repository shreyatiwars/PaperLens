import pytest

from paperlens.cli import main
from paperlens.config import get_settings


@pytest.fixture
def offline_env(tmp_path, sample_pdf, monkeypatch):
    """Point settings at the sample PDF and a temp index, using the hashing embedder."""
    monkeypatch.setenv("PAPERLENS_PAPERS_DIR", str(sample_pdf.parent))
    monkeypatch.setenv("PAPERLENS_CHROMA_DIR", str(tmp_path / "chroma"))
    monkeypatch.setenv("PAPERLENS_EMBEDDING_MODEL", "hashing-128")
    monkeypatch.setenv("PAPERLENS_RERANK", "false")  # keep the fast suite model-free
    get_settings.cache_clear()
    yield
    get_settings.cache_clear()


def test_inspect_prints_paper_summary(sample_pdf, capsys):
    main(["inspect", "--dir", str(sample_pdf.parent), "--show", "1"])
    out = capsys.readouterr().out
    assert "toy-transformer-paper" in out
    assert "sections: 3" in out
    assert "[toy-transformer-paper::c0000] Abstract p1-1" in out


def test_inspect_empty_dir(tmp_path, capsys):
    main(["inspect", "--dir", str(tmp_path)])
    assert "No PDFs found" in capsys.readouterr().out


def test_search_before_index(offline_env, capsys):
    main(["search", "attention"])
    assert "run `paperlens index` first" in capsys.readouterr().out


def test_index_then_search(offline_env, capsys):
    main(["index"])
    assert "indexed:    toy-transformer-paper" in capsys.readouterr().out

    main(["index"])
    assert "skipped:    toy-transformer-paper" in capsys.readouterr().out

    main(["search", "residual connections self-attention layers", "-k", "1"])
    out = capsys.readouterr().out
    assert "-> confident" in out and "[toy-transformer-paper::c0002] 2 Method" in out


def test_ask_refuses_off_topic_without_llm(offline_env, capsys, monkeypatch):
    # Point at a dead Ollama port: a refusal must not need the LLM at all.
    monkeypatch.setenv("PAPERLENS_OLLAMA_URL", "http://127.0.0.1:9")
    get_settings.cache_clear()
    main(["index"])
    capsys.readouterr()
    main(["ask", "best sourdough bread recipe", "--json"])
    out = capsys.readouterr().out
    assert '"refusal_reason": "low_relevance"' in out


def test_ask_reports_unreachable_llm(offline_env, capsys, monkeypatch):
    monkeypatch.setenv("PAPERLENS_OLLAMA_URL", "http://127.0.0.1:9")
    get_settings.cache_clear()
    main(["index"])
    capsys.readouterr()
    with pytest.raises(SystemExit):
        main(["ask", "residual connections self-attention layers"])
    assert "LLM error: Cannot reach Ollama" in capsys.readouterr().out


def test_ask_agent_reports_unreachable_llm(offline_env, capsys, monkeypatch):
    # Research phase needs the LLM; with Ollama unreachable the CLI must fail cleanly.
    monkeypatch.setenv("PAPERLENS_OLLAMA_URL", "http://127.0.0.1:9")
    get_settings.cache_clear()
    main(["index"])
    capsys.readouterr()
    with pytest.raises(SystemExit):
        main(["ask", "best sourdough bread recipe", "--agent"])
    assert "LLM error: Cannot reach Ollama" in capsys.readouterr().out


def test_eval_retrieval_only(offline_env, tmp_path, capsys):
    questions = tmp_path / "q.jsonl"
    questions.write_text(
        '{"id": "a", "kind": "answerable", "question": "residual connections layers", '
        '"gold_phrases": ["residual connections"]}\n'
        '{"id": "o", "kind": "off_topic", "question": "sourdough bread recipe"}\n'
    )
    report = tmp_path / "report.md"
    main(
        [
            "eval",
            "--questions",
            str(questions),
            "--out",
            str(tmp_path / "results"),
            "--report",
            str(report),
            "--no-llm",
            "--no-rerank",
        ]
    )
    text = report.read_text(encoding="utf-8")
    assert "| hybrid | 100% | 100% | 100% | 1.00 |" in text
    assert "## Generation" not in text
    assert list((tmp_path / "results").glob("eval-*.json"))
