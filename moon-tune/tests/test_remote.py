"""Remote training worker: name safety and code hashes that ignore Windows line endings."""

import pytest

from moon_tune.core import remote


def test_trial_dir_rejects_paths():
    assert remote._trial_dir("cma_es_seed0", "trial_0003").name == "trial_0003"
    for bad in ("..", "a/b", "a\\b", "C:x", ""):
        with pytest.raises(ValueError):
            remote._trial_dir("job", bad)


def test_hashes_ignore_crlf(tmp_path, monkeypatch):
    for f in remote.FROZEN:
        (tmp_path / f).write_bytes(b"line1\nline2\n")
    monkeypatch.setattr(remote, "NANOCHAT_DIR", tmp_path)
    lf = remote.code_hashes()
    for f in remote.FROZEN:
        (tmp_path / f).write_bytes(b"line1\r\nline2\r\n")
    assert remote.code_hashes() == lf
