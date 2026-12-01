import pytest
from pydantic import ValidationError

from paperlens.config import Settings


def make_settings(**overrides) -> Settings:
    # _env_file=None keeps a developer's local .env from leaking into tests.
    return Settings(_env_file=None, **overrides)


def test_defaults_are_sane():
    s = make_settings()
    assert s.chunk_overlap < s.chunk_size
    assert s.top_k > 0


def test_env_vars_override_defaults(monkeypatch):
    monkeypatch.setenv("PAPERLENS_TOP_K", "9")
    monkeypatch.setenv("PAPERLENS_LLM_MODEL", "qwen2.5:7b")
    s = make_settings()
    assert s.top_k == 9
    assert s.llm_model == "qwen2.5:7b"


def test_overlap_must_be_smaller_than_chunk_size():
    with pytest.raises(ValidationError):
        make_settings(chunk_size=100, chunk_overlap=100)


def test_non_positive_chunk_size_rejected():
    with pytest.raises(ValidationError):
        make_settings(chunk_size=0)
