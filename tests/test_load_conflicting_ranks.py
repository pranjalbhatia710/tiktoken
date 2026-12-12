import pytest

from tiktoken.load import load_tiktoken_bpe


@pytest.mark.parametrize("rows", [b"YQ== 0\nYQ== 1\n", b"YQ== 1\nYQ== 0\n"])
def test_conflicting_token_ranks_are_rejected(tmp_path, monkeypatch, rows):
    monkeypatch.setenv("TIKTOKEN_CACHE_DIR", "")
    vocab = tmp_path / "conflict.tiktoken"
    vocab.write_bytes(rows)
    with pytest.raises(ValueError, match=r"Conflicting ranks.*YQ==.*conflict\.tiktoken"):
        load_tiktoken_bpe(str(vocab))


def test_repeated_identical_token_rank_is_allowed(tmp_path, monkeypatch):
    monkeypatch.setenv("TIKTOKEN_CACHE_DIR", "")
    vocab = tmp_path / "valid.tiktoken"
    vocab.write_bytes(b"YQ== 0\nYg== 1\nYQ== 0\n")
    assert load_tiktoken_bpe(str(vocab)) == {b"a": 0, b"b": 1}
